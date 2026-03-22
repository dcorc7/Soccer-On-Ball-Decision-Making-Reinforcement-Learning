
import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import random
import numpy as np


from tqdm import tqdm

from torch.utils.data import DataLoader
from modeling.encoders.pytorch_data_management import EncoderDataset, EncoderDataLoader
from modeling.encoders.encoder_config import EncoderConfig
from datasets.data_cleaner_config import DataCleanerConfig



# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BehaviorCloningEncoder(nn.Module, EncoderConfig):
    def __init__(self,
                 input_dim: int = 106,
                 hidden_dim: int = 256,
                 num_possible_actions: int = 3,
                 coord_grid_length: int = 30,
                 **kwargs
                ):
        
        nn.Module.__init__(self)
        EncoderConfig.__init__(self, **kwargs)

        self.coord_grid_length = coord_grid_length
        # number of action classes
        self.num_possible_actions = num_possible_actions

        # Define the input + hidden layer
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()

        # For this problem we have 3 separate outputs -->
            # The Pass/Drible/Shoot decision
            # The 0-29 X coord decision
            # the 0-29 Y coord decision
        # Define the output layers
        self.action_output = nn.Linear(hidden_dim, num_possible_actions)
        self.x_coord_output = nn.Linear(hidden_dim, 1) # treat as regression
        self.y_coord_output = nn.Linear(hidden_dim, 1) # treat as regression

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)

        action_logits = self.action_output(x)
        # Keep raw regression outputs for X/Y (differentiable). During inference
        # we will round and clamp to the discrete pitch grid.
        x_coord_raw = self.x_coord_output(x)
        y_coord_raw = self.y_coord_output(x)

        return action_logits, x_coord_raw, y_coord_raw
    

class SimpleANNExecutor(EncoderConfig, DataCleanerConfig):
    def __init__(self,
                 model,
                 train_loader: EncoderDataLoader,
                 val_loader: EncoderDataLoader | None = None,
                 test_loader: EncoderDataLoader | None = None,
                 lr: float = 0.001,
                 coord_loss_ratio: float = 0.05,
                 epochs: int = 50,
                 patience: int = 5,
                 min_delta: float = 0.0,
                 min_epoch_no_improvement: int | None = None,
                 save_best_model_path: str | None = None,
                 device: str = None):
        # Initialize both config bases explicitly (use defaults)
        EncoderConfig.__init__(self)
        DataCleanerConfig.__init__(self)
        self.epochs = epochs
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.coord_loss_ratio = coord_loss_ratio
        # Early stopping configuration
        self.patience = patience
        self.min_delta = min_delta
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        # how many epochs with no improvement to wait before restoring best weights & stopping
        self.min_epoch_no_improvement = min_epoch_no_improvement if min_epoch_no_improvement is not None else patience
        # storage for best weights (kept on CPU)
        self.best_model_state = None
        # Device selection: use CUDA if available, else CPU
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # Move model to device
        self.model = model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.action_loss_criterion = nn.CrossEntropyLoss()
        # Use Huber / Smooth L1 for coordinate regression (more robust than MSE)
        self.coord_loss_criterion = nn.SmoothL1Loss()
        # For visualization
        self.train_history = {
            'action_loss': [],
            'x_coord_loss': [],
            'y_coord_loss': [],
            'total_loss': [],
            'action_accuracy': [],
            # validation metrics
            'val_action_loss': [],
            'val_x_coord_loss': [],
            'val_y_coord_loss': [],
            'val_total_loss': [],
            'val_action_accuracy': []
        }
        # optional path to save best model state when validation improves
        self.save_best_model_path = save_best_model_path
        # optional class names (from inherited DataCleanerConfig.action_map)
        self.class_names: list[str] | None = None
        amap = getattr(self, 'action_map', None)
        if amap:
            try:
                max_idx = max(amap.values())
                names = [None] * (max_idx + 1)
                for name, idx in amap.items():
                    names[idx] = name
                # replace any None with string label
                self.class_names = [n if n is not None else str(i) for i, n in enumerate(names)]
            except Exception:
                logger.exception('Failed to build class_names from action_map')


    def train(self):
        for epoch in range(self.epochs):
            logger.info(f"Starting epoch {epoch + 1}/{self.epochs}")
            batch_action_losses = []
            batch_x_coord_losses = []
            batch_y_coord_losses = []
            batch_total_losses = []
            correct_actions = 0
            total_actions = 0
            for batch in tqdm(self.train_loader, desc="Training Batches"):
                # Move batch tensors to device
                features = batch['state'].to(self.device).squeeze(1)
                actions = batch['action'][:, 0].to(self.device).long()
                # coords are integer grid indices; use floats for regression loss
                x_coords = batch['action'][:, 1].to(self.device).unsqueeze(1).float()
                y_coords = batch['action'][:, 2].to(self.device).unsqueeze(1).float()

                self.optimizer.zero_grad()

                action_logits, x_coord_raw, y_coord_raw = self.model(features)

                action_loss = self.action_loss_criterion(action_logits, actions)
                x_coord_loss = self.coord_loss_criterion(x_coord_raw, x_coords) * self.coord_loss_ratio / 2
                y_coord_loss = self.coord_loss_criterion(y_coord_raw, y_coords) * self.coord_loss_ratio / 2
                total_loss = action_loss + x_coord_loss + y_coord_loss

                total_loss.backward()
                self.optimizer.step()

                # Store average losses per batch
                batch_action_losses.append(action_loss.item())
                batch_x_coord_losses.append(x_coord_loss.item())
                batch_y_coord_losses.append(y_coord_loss.item())
                batch_total_losses.append(total_loss.item())

                # Calculate accuracy for action prediction
                predicted_actions = torch.argmax(action_logits, dim=-1)
                correct_actions += (predicted_actions == actions).sum().item()
                total_actions += features.size(0)

            # Append average values for the epoch
            self.train_history['action_loss'].append(sum(batch_action_losses) / len(batch_action_losses))
            self.train_history['x_coord_loss'].append(sum(batch_x_coord_losses) / len(batch_x_coord_losses))
            self.train_history['y_coord_loss'].append(sum(batch_y_coord_losses) / len(batch_y_coord_losses))
            self.train_history['total_loss'].append(sum(batch_total_losses) / len(batch_total_losses))
            self.train_history['action_accuracy'].append((correct_actions, total_actions))

            # Plot training progress
            self.plot_training_progress(epoch)

            # --- Validation pass & early stopping ---
            if self.val_loader is not None:
                self.model.eval()
                val_action_losses = []
                val_x_losses = []
                val_y_losses = []
                val_total_losses = []
                with torch.no_grad():
                    val_correct = 0
                    val_total = 0
                    for vb in tqdm(self.val_loader, desc="Validation Batches"):
                        v_features = vb['state'].to(self.device).squeeze(1)
                        v_actions = vb['action'][:, 0].to(self.device).long()
                        v_x = vb['action'][:, 1].to(self.device).unsqueeze(1).float()
                        v_y = vb['action'][:, 2].to(self.device).unsqueeze(1).float()

                        v_action_logits, v_x_out, v_y_out = self.model(v_features)

                        v_action_loss = self.action_loss_criterion(v_action_logits, v_actions)
                        # accuracy counting
                        v_predicted = torch.argmax(v_action_logits, dim=-1)
                        val_correct += (v_predicted == v_actions).sum().item()
                        val_total += v_actions.size(0)
                        # compute coord losses directly (assume validation targets are valid scalars)
                        v_x_loss = self.coord_loss_criterion(v_x_out, v_x) * self.coord_loss_ratio / 2
                        v_y_loss = self.coord_loss_criterion(v_y_out, v_y) * self.coord_loss_ratio / 2

                        v_total = v_action_loss + v_x_loss + v_y_loss

                        val_action_losses.append(v_action_loss.item())
                        val_x_losses.append(v_x_loss.item())
                        val_y_losses.append(v_y_loss.item())
                        val_total_losses.append(v_total.item())

                # aggregate validation metrics
                avg_val_action = sum(val_action_losses) / len(val_action_losses) if val_action_losses else 0.0
                avg_val_x = sum(val_x_losses) / len(val_x_losses) if val_x_losses else 0.0
                avg_val_y = sum(val_y_losses) / len(val_y_losses) if val_y_losses else 0.0
                avg_val_total = sum(val_total_losses) / len(val_total_losses) if val_total_losses else 0.0

                self.train_history['val_action_loss'].append(avg_val_action)
                self.train_history['val_x_coord_loss'].append(avg_val_x)
                self.train_history['val_y_coord_loss'].append(avg_val_y)
                self.train_history['val_total_loss'].append(avg_val_total)
                # store validation accuracy as (correct, total)
                self.train_history['val_action_accuracy'].append((val_correct, val_total))

                logger.info(f"Epoch {epoch+1}: val_total_loss={avg_val_total:.4f} (best={self.best_val_loss:.4f})")

                # early stopping check (improvement if decrease by at least min_delta)
                if avg_val_total + self.min_delta < self.best_val_loss:
                    # improvement: save best loss and snapshot model weights
                    self.best_val_loss = avg_val_total
                    self.epochs_no_improve = 0
                    # save best model state on CPU to avoid GPU/device issues
                    self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    logger.info("Validation improved — saved best model state in-memory.")
                else:
                    self.epochs_no_improve += 1
                    logger.info(f"No improvement for {self.epochs_no_improve}/{self.min_epoch_no_improvement} epochs")

                # restore best weights and stop only after min_epoch_no_improvement epochs without improvement
                if self.epochs_no_improve >= self.min_epoch_no_improvement:
                    if self.best_model_state is not None:
                        logger.info("Restoring best model weights (val loss=%0.4f) before stopping.", self.best_val_loss)
                        # move weights back to device
                        self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_model_state.items()})
                    logger.info("Early stopping triggered. Stopping training.")
                    break

        # End of epoch loop: save model once (either training completed or early stopped)
        try:
            # prefer saving best snapshot if available
            self.save_model(save_best=True)
            # also save confusion matrix next to the saved model (use PNG)
            if self.save_best_model_path:
                cm_path = os.path.splitext(self.save_best_model_path)[0] + '_confusion_matrix_val.png'
            else:
                cm_path = None
            self.save_confusion_matrix(loader=self.val_loader, out_path=cm_path)
        except Exception:
            logger.exception("Error while saving model at training end")

    def save_model(self, path: str | None = None, save_best: bool = True):
        """Save a CPU state_dict to disk.

        - If `save_best` is True and an in-memory `best_model_state` exists, that snapshot is saved.
        - Otherwise the current model.state_dict() is saved.
        - If `path` is None the configured `self.save_best_model_path` is used; if that's None the function is a no-op.
        """
        out_path = path or self.save_best_model_path
        if out_path is None:
            logger.debug("No save path provided, skipping model save")
            return

        if save_best and self.best_model_state is not None:
            state_to_save = {k: v.cpu() for k, v in self.best_model_state.items()}
        else:
            state_to_save = {k: v.cpu() for k, v in self.model.state_dict().items()}

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.save(state_to_save, out_path)
        logger.info("Model state saved to %s", out_path)

    def save_confusion_matrix(self, loader: EncoderDataLoader | None = None, out_path: str | None = None):
        """Compute and save confusion matrix (actions) for the given loader.

        Saves a PNG image and a numpy .npy file next to it with the raw counts.
        """
        loader = loader or self.val_loader
        if loader is None:
            logger.info("No loader provided to save_confusion_matrix(); skipping")
            return

        # ensure model is in eval and on device
        self.model.eval()
        num_classes = getattr(self.model, 'num_possible_actions', None) or getattr(self.model, 'action_output').out_features
        confmat = torch.zeros((num_classes, num_classes), dtype=torch.long)

        with torch.no_grad():
            for b in loader:
                features = b['state'].to(self.device).squeeze(1)
                labels = b['action'][:, 0].to(self.device).long()
                logits, _, _ = self.model(features)
                preds = torch.argmax(logits, dim=-1)
                for t, p in zip(labels.view(-1), preds.view(-1)):
                    if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
                        confmat[int(t), int(p)] += 1

        # convert to numpy
        cm_np = confmat.cpu().numpy()

        # determine out paths
        if out_path is None:
            out_dir = os.path.join('data', 'training_pics')
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, 'confusion_matrix_val.png')

        npy_path = os.path.splitext(out_path)[0] + '.npy'
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        # save raw numpy
        np.save(npy_path, cm_np)
        logger.info('Saved confusion matrix counts to %s', npy_path)

        # plot and save image
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm_np, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Validation Confusion Matrix')

        # set class labels on ticks if provided
        labels = self.class_names if getattr(self, 'class_names', None) is not None else [str(i) for i in range(cm_np.shape[0])]
        if len(labels) == cm_np.shape[0]:
            ax.set_xticks(np.arange(len(labels)))
            ax.set_yticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_yticklabels(labels)

        # annotate
        thresh = cm_np.max() / 2.0 if cm_np.max() > 0 else 0
        for i in range(cm_np.shape[0]):
            for j in range(cm_np.shape[1]):
                ax.text(j, i, format(cm_np[i, j], 'd'), ha='center', va='center',
                        color='white' if cm_np[i, j] > thresh else 'black')

        plt.tight_layout()
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path)
        plt.close(fig)
        logger.info('Saved confusion matrix image to %s', out_path)

    # Visualization: plot and update every epoch
    def plot_training_progress(self, epoch):
        avg_action_losses = self.train_history['action_loss']
        avg_x_coord_losses = self.train_history['x_coord_loss']
        avg_y_coord_losses = self.train_history['y_coord_loss']
        avg_total_losses = self.train_history['total_loss']
        accuracies = [correct / total if total > 0 else 0.0 for correct, total in self.train_history['action_accuracy']]
        # validation metrics (may be empty)
        val_action_losses = self.train_history.get('val_action_loss', [])
        val_x_losses = self.train_history.get('val_x_coord_loss', [])
        val_y_losses = self.train_history.get('val_y_coord_loss', [])
        val_total_losses = self.train_history.get('val_total_loss', [])
        val_accuracies = [correct / total if total > 0 else 0.0 for correct, total in self.train_history.get('val_action_accuracy', [])]

        fig, axs = plt.subplots(2, 2, figsize=(12, 8))

        # Top left: Action Loss
        axs[0, 0].plot(avg_action_losses, label='Action Loss', color='blue')
        if val_action_losses:
            axs[0, 0].plot(val_action_losses, label='Val Action Loss', color='blue', linestyle='--')
        axs[0, 0].set_xlabel('Epoch')
        axs[0, 0].set_ylabel('Loss')
        axs[0, 0].set_title('Action Loss')
        axs[0, 0].legend()

        # Top right: X and Y Coord Loss
        axs[0, 1].plot(avg_x_coord_losses, label='X Coord Loss', color='orange')
        axs[0, 1].plot(avg_y_coord_losses, label='Y Coord Loss', color='green')
        if val_x_losses:
            axs[0, 1].plot(val_x_losses, label='Val X Coord Loss', color='orange', linestyle='--')
        if val_y_losses:
            axs[0, 1].plot(val_y_losses, label='Val Y Coord Loss', color='green', linestyle='--')
        axs[0, 1].set_xlabel('Epoch')
        axs[0, 1].set_ylabel('Loss')
        axs[0, 1].set_title('X/Y Coord Loss')
        axs[0, 1].legend()

        # Bottom left: Total Loss
        axs[1, 0].plot(avg_total_losses, label='Total Loss', color='red')
        if val_total_losses:
            axs[1, 0].plot(val_total_losses, label='Val Total Loss', color='red', linestyle='--')
        axs[1, 0].set_xlabel('Epoch')
        axs[1, 0].set_ylabel('Loss')
        axs[1, 0].set_title('Total Loss')
        axs[1, 0].legend()

        # Bottom right: Action Accuracy
        axs[1, 1].plot(accuracies, label='Action Accuracy', color='purple')
        if val_accuracies:
            axs[1, 1].plot(val_accuracies, label='Val Action Accuracy', color='purple', linestyle='--')
        axs[1, 1].set_xlabel('Epoch')
        axs[1, 1].set_ylabel('Accuracy')
        axs[1, 1].set_title('Action Prediction Accuracy')
        axs[1, 1].legend()

        plt.suptitle(f'Training Progress (Epoch {epoch+1})', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        pic_path = os.path.join('data', 'training_pics', 'ANN_training_update.png')
        os.makedirs(os.path.dirname(pic_path), exist_ok=True)
        plt.savefig(pic_path)
        plt.close(fig)

    def predict(self, state):
        self.model.eval()
        with torch.no_grad():
            state = state.to(self.device)
            action_logits, x_raw, y_raw = self.model(state)
            predicted_action = torch.argmax(action_logits, dim=-1)
            # Round and clamp raw regression outputs to discrete pitch grid at inference
            x_pred = torch.clamp(torch.round(x_raw), 0, self.model.coord_grid_length - 1).long().squeeze(1)
            y_pred = torch.clamp(torch.round(y_raw), 0, self.model.coord_grid_length - 1).long().squeeze(1)
        return predicted_action, x_pred.unsqueeze(1), y_pred.unsqueeze(1)
    

if __name__ == "__main__":
    # Example usage
    model = BehaviorCloningEncoder(input_dim=106,
                      hidden_dim=256,
                      num_possible_actions=3,
                      coord_grid_length=30,
                      batch_size=128)

    dataset = EncoderDataset(reward_type='wp', context_length=1, cache_size=22)

    train_loader, validation_loader, test_loader = model.train_val_test_split(dataset=dataset)

    executor = SimpleANNExecutor(model=model,
                                 train_loader=train_loader,
                                 val_loader=validation_loader,
                                 test_loader=test_loader,
                                 lr=0.001,
                                 epochs=10,
                                 min_epoch_no_improvement=1,
                                 save_best_model_path='data/models/encoders/BC/best_BC_model.pt')

    executor.train()




    
    
        
        