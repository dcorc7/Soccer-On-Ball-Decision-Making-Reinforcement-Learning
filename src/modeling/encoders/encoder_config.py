import torch
import random

import numpy as np

from modeling.encoders.pytorch_data_management import EncoderDataset, EncoderDataLoader


class EncoderConfig:
    """
    Configuration class for the Encoder Executors.
    """
    def __init__(self,
                seed: int = 6650,
                batch_size: int = 128,
                reward_type: str = 'wp',
                validation_ratio: float = 0.1,
                test_ratio: float = 0.1):
        
        # Set global random seed for reproducibility
        self.seed = seed
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Attribute definitions
        self.batch_size = batch_size
        self.reward_type = reward_type
        self.validation_ratio = validation_ratio
        self.test_ratio = test_ratio

    def train_val_test_split(self, dataset: EncoderDataset) -> tuple[EncoderDataLoader, EncoderDataLoader, EncoderDataLoader]:
        # train/validation/test split with reproducible seed
        validation_size = int(self.validation_ratio * len(dataset))
        test_size = int(self.test_ratio * len(dataset))
        train_size = len(dataset) - validation_size - test_size

        generator = torch.Generator().manual_seed(self.seed)
        train_dataset, validation_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, validation_size, test_size], generator=generator)

        # Make the DataLoaders
        train_loader = EncoderDataLoader(train_dataset, batch_size=128, shuffle=True, pin_memory=False).get_data_loader()
        val_loader = EncoderDataLoader(validation_dataset, batch_size=128, shuffle=False, pin_memory=False).get_data_loader()
        test_loader = EncoderDataLoader(test_dataset, batch_size=128, shuffle=False, pin_memory=False).get_data_loader()

        return train_loader, val_loader, test_loader

