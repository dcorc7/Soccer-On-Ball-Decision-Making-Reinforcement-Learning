import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Tuple, Dict

class SimplePolicyNetwork(torch.nn.Module):
    """Network that adapts to either 256 or 512 hidden size."""
    def __init__(self, hidden_size):
        super().__init__()

        self.hidden_size = hidden_size

        self.pi_encoder = torch.nn.Sequential(
            torch.nn.Linear(130, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
        )

        # Output is always 63 (3 type logits + 30 x + 30 y)
        self.logits_head = torch.nn.Linear(hidden_size, 63)

    def forward(self, state):
        features = self.pi_encoder(state)
        logits = self.logits_head(features)

        action_type_logits = logits[:, :3]
        coord_x_logits = logits[:, 3:33]
        coord_y_logits = logits[:, 33:63]

        return action_type_logits, coord_x_logits, coord_y_logits


class PolicyInvestigator:
    def __init__(self, policy_path: str):
        self.policy_path = policy_path
        self.model = None
        self.load_policy()
        
    def load_policy(self):
        print(f"Loading policy from: {self.policy_path}")

        with open(self.policy_path, "rb") as f:
            policy_state = pickle.load(f)

        weights = policy_state["weights"]
        print("Policy state loaded")

        # ------------------------------
        # Detect hidden size automatically
        # ------------------------------
        first_layer = weights["_hidden_layers.0._model.0.weight"]
        hidden_size = first_layer.shape[0]   # 256 or 512

        print(f"Detected hidden size = {hidden_size}")

        # Create correct model
        self.model = SimplePolicyNetwork(hidden_size)

        # Build state_dict to load
        state_dict = {
            "pi_encoder.0.weight": torch.from_numpy(weights["_hidden_layers.0._model.0.weight"]).float(),
            "pi_encoder.0.bias":   torch.from_numpy(weights["_hidden_layers.0._model.0.bias"]).float(),
            "pi_encoder.2.weight": torch.from_numpy(weights["_hidden_layers.1._model.0.weight"]).float(),
            "pi_encoder.2.bias":   torch.from_numpy(weights["_hidden_layers.1._model.0.bias"]).float(),
            "logits_head.weight":  torch.from_numpy(weights["_logits._model.0.weight"]).float(),
            "logits_head.bias":    torch.from_numpy(weights["_logits._model.0.bias"]).float(),
        }

        self.model.load_state_dict(state_dict)
        self.model.eval()

        print("Model loaded successfully")

        
    def get_action(self, state: np.ndarray, deterministic: bool = True):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            action_type_logits, coord_x_logits, coord_y_logits = self.model(state_tensor)
            
            if deterministic:
                action_type = action_type_logits.argmax(dim=-1).item()
                coord_x = coord_x_logits.argmax(dim=-1).item()
                coord_y = coord_y_logits.argmax(dim=-1).item()
            else:
                action_type_dist = torch.distributions.Categorical(logits=action_type_logits)
                coord_x_dist = torch.distributions.Categorical(logits=coord_x_logits)
                coord_y_dist = torch.distributions.Categorical(logits=coord_y_logits)
                
                action_type = action_type_dist.sample().item()
                coord_x = coord_x_dist.sample().item()
                coord_y = coord_y_dist.sample().item()
            
            action_type_probs = torch.softmax(action_type_logits, dim=-1).squeeze().cpu().numpy()
            coord_x_probs = torch.softmax(coord_x_logits, dim=-1).squeeze().cpu().numpy()
            coord_y_probs = torch.softmax(coord_y_logits, dim=-1).squeeze().cpu().numpy()
            
            info = {
                'action_type_probs': action_type_probs,
                'coord_x_probs': coord_x_probs,
                'coord_y_probs': coord_y_probs,
            }

        return (action_type, coord_x, coord_y), info
    
    def analyze_state(self, state: np.ndarray):
        action, info = self.get_action(state)
        action_names = ['PASS', 'SHOT', 'DRIBBLE']
        
        print("=" * 60)
        print("STATE ANALYSIS")
        print("=" * 60)
        print(f"Position: ({state[128]:.1f}, {state[129]:.1f})")
        print(f"Pressure: {state[35]:.1f}")
        if state[47] != 0:
            print(f"Player Rating: {state[47]:.1f}")
        
        print("\nPOLICY OUTPUT:")
        print(f"Chosen Action: {action_names[action[0]]}")
        print(f"Target Grid: ({action[1]}, {action[2]})")
        
        print("\nAction Type Probabilities:")
        for idx, prob in enumerate(info['action_type_probs']):
            print(f"  {action_names[idx]}: {prob:.3f}")
        
        print("=" * 60)
        return action, info
    
    def visualize_field_policy(self, base_state: np.ndarray, condition_name: str = "Base", grid_resolution: int = 30):
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        action_types = np.zeros((grid_resolution, grid_resolution))
        action_targets_x = np.zeros((grid_resolution, grid_resolution))
        action_targets_y = np.zeros((grid_resolution, grid_resolution))
        
        print(f"\nEvaluating policy at {grid_resolution}x{grid_resolution} positions...")
        
        for i in range(grid_resolution):
            if i % 5 == 0:
                print(f"  Progress: {i}/{grid_resolution}")
            for j in range(grid_resolution):
                state = base_state.copy()
                state[128] = i
                state[129] = j
                
                action, _ = self.get_action(state, deterministic=True)
                
                action_types[j, i] = action[0]
                action_targets_x[j, i] = action[1]
                action_targets_y[j, i] = action[2]
        
        print("Evaluation complete!")
        
        # Plot 1: Action type heatmap
        ax1 = axes[0]
        self._draw_field(ax1)
        im1 = ax1.imshow(action_types, extent=[0, 105, 0, 68], origin='lower', alpha=0.6, cmap='Set3', aspect='auto')
        ax1.set_title(f'Action Types: {condition_name}', fontsize=14, fontweight='bold', color='white')
        cbar1 = plt.colorbar(im1, ax=ax1, ticks=[0, 1, 2])
        cbar1.set_ticklabels(['PASS', 'SHOT', 'DRIBBLE'])
        cbar1.ax.tick_params(colors='white')
        
        # Plot 2: Action arrows
        ax2 = axes[1]
        self._draw_field(ax2)
        
        arrow_skip = max(1, grid_resolution // 10)
        colors = ['blue', 'red', 'green']
        
        for i in range(0, grid_resolution, arrow_skip):
            for j in range(0, grid_resolution, arrow_skip):
                start_x = (i / grid_resolution) * 105
                start_y = (j / grid_resolution) * 68
                target_x = (action_targets_x[j, i] / grid_resolution) * 105
                target_y = (action_targets_y[j, i] / grid_resolution) * 68
                
                dx = target_x - start_x
                dy = target_y - start_y
                color = colors[int(action_types[j, i])]
                
                if abs(dx) > 1 or abs(dy) > 1:
                    ax2.arrow(start_x, start_y, dx, dy, head_width=2.5, head_length=2,
                            fc=color, ec=color, alpha=0.5, length_includes_head=True, linewidth=0.8)
        
        ax2.set_title(f'Action Directions: {condition_name}', fontsize=14, fontweight='bold', color='white')
        plt.tight_layout()
        return fig
    
    def compare_conditions(self, base_state: np.ndarray, conditions: Dict[str, Dict[int, float]]):
        n_conditions = len(conditions)
        fig, axes = plt.subplots(1, n_conditions, figsize=(18, 6))
        if n_conditions == 1:
            axes = [axes]
        
        for idx, (condition_name, state_mods) in enumerate(conditions.items()):
            modified_state = base_state.copy()
            for state_idx, value in state_mods.items():
                modified_state[state_idx] = value
            modified_state[128] = 15
            modified_state[129] = 15
            
            action, info = self.get_action(modified_state)
            
            ax = axes[idx]
            self._draw_field(ax)
            
            action_names = ['PASS', 'SHOT', 'DRIBBLE']
            colors_bars = ['blue', 'red', 'green']
            y_pos = 60
            
            for i, (name, prob) in enumerate(zip(action_names, info['action_type_probs'])):
                ax.text(10, y_pos - i*8, f"{name}: {prob:.2f}", color=colors_bars[i], fontsize=12,
                       fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
            
            ax.set_title(f'{condition_name}', fontsize=12, fontweight='bold', color='white')
        
        plt.tight_layout()
        return fig
    
    def _draw_field(self, ax):
        length, width = 105, 68
        ax.add_patch(patches.Rectangle((0, 0), length, width, fill=False, edgecolor='white', linewidth=2))
        ax.plot([length/2, length/2], [0, width], 'w-', linewidth=2)
        circle = patches.Circle((length/2, width/2), 9.15, fill=False, edgecolor='white', linewidth=2)
        ax.add_patch(circle)
        ax.add_patch(patches.Rectangle((0, width/2 - 20.16), 16.5, 40.32, fill=False, edgecolor='white', linewidth=2))
        ax.add_patch(patches.Rectangle((length - 16.5, width/2 - 20.16), 16.5, 40.32, fill=False, edgecolor='white', linewidth=2))
        ax.set_xlim(0, length)
        ax.set_ylim(0, width)
        ax.set_facecolor('#2d5016')
        ax.set_aspect('equal')
        ax.set_xlabel('Length (m)', color='white', fontsize=10)
        ax.set_ylabel('Width (m)', color='white', fontsize=10)
        ax.tick_params(colors='white')

    def visualize_single_action(self, state: np.ndarray, title: str = "Policy Action"):
        action, info = self.get_action(state, deterministic = True)

        action_idx, tx_idx, ty_idx = action
        action_names = ["PASS", "SHOT", "DRIBBLE"]
        colors = ["blue", "red", "green"]
        color = colors[action_idx]

        # Convert discrete grid (0–29) to field coordinates
        grid_size = 30
        start_x = (state[128] / grid_size) * 105
        start_y = (state[129] / grid_size) * 68
        target_x = (tx_idx / grid_size) * 105
        target_y = (ty_idx / grid_size) * 68

        dx = target_x - start_x
        dy = target_y - start_y

        # Create figure with reserved right-side space
        fig = plt.figure(figsize = (10, 6))

        # Soccer field left side
        ax = fig.add_axes([0.05, 0.05, 0.65, 0.90])
        self._draw_field(ax)

        # ---- DRAW ARROW ----
        ax.arrow(
            start_x, start_y,
            dx, dy,
            head_width = 2.5,
            head_length = 2,
            fc = color,
            ec = color,
            alpha = 0.9,
            length_includes_head = True,
            linewidth = 2
        )

        # ---- ANNOTATIONS ----
        ax.scatter([start_x], [start_y], color = "white", s = 50, zorder = 5)
        ax.text(start_x + 1, start_y + 1, "Player", color = "white")

        ax.scatter([target_x], [target_y], color = color, s = 30, zorder = 5)
        ax.text(target_x + 1, target_y + 1, f"{action_names[action_idx]} target", color = color)

        ax.set_title(f"{title}: {action_names[action_idx]}", fontsize = 16, color = "white")

        # Sidebar chart on the right
        ax_inset = fig.add_axes([0.78, 0.25, 0.20, 0.30])
        ax_inset.bar(action_names, info["action_type_probs"], color = colors, alpha = 0.8)
        ax_inset.set_ylim(0, 1)
        ax_inset.set_title("Action Probabilities")
        ax_inset.tick_params(axis = "x", rotation = 30)
        
        return fig
    
    def debug_logits(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action_type_logits, coord_x_logits, coord_y_logits = self.model(state_tensor)

        print("\n=== LOGIT SUMMARY ===")

        print("\nAction type logits:")
        print(action_type_logits.numpy().round(3))

        print("\nCoord X logits (max index):", coord_x_logits.argmax().item())
        print(coord_x_logits.numpy().round(2))

        print("\nCoord Y logits (max index):", coord_y_logits.argmax().item())
        print(coord_y_logits.numpy().round(2))
