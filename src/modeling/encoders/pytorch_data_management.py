import torch
import os 

from torch.utils.data import Dataset, DataLoader
from functools import lru_cache
from typing import Literal

class EncoderDataset(Dataset):
    """Pytorch Dataloader for our RLLib Encoders - whether 1 or >1 cxt length"""

    def __init__(self,
                reward_type: Literal['wp', 'pxt'] = 'pxt',
                context_length: int = 1,
                cache_size: int = 6
                ):
  
        if not os.path.exists(f'data/cleaned_data/encoder_sequenced_datasets/{reward_type}'):
            raise FileNotFoundError(f"Data directory for reward_type={reward_type} does not exist.")
        if not os.path.exists(f'data/cleaned_data/encoder_sequenced_datasets/{reward_type}/{context_length}cxt'):
            raise FileNotFoundError(f"Data directory for context_length={context_length} does not exist.")
        
        self.cache_size = cache_size

        # Define the caching decorators
        self.load_state = lru_cache(maxsize=self.cache_size)(self._load_state)
        self.load_action = lru_cache(maxsize=self.cache_size)(self._load_action)
        self.load_reward = lru_cache(maxsize=self.cache_size)(self._load_reward)

        # Build the tensor_dir
        self.tensor_dir = os.path.join(
            'data',
            'cleaned_data',
            'encoder_sequenced_datasets',
            f'{reward_type}',
            f'{context_length}cxt',
            'tensors'
        )

        # Define the locations of all the S, A, R tensor files
        self.state_file_paths = sorted([
            os.path.join(self.tensor_dir, 'state', f) 
            for f in os.listdir(os.path.join(self.tensor_dir, 'state')) if f.endswith('.pt')
        ])
        self.action_file_paths = sorted([
            os.path.join(self.tensor_dir, 'action', f) 
            for f in os.listdir(os.path.join(self.tensor_dir, 'action')) if f.endswith('.pt')
        ])
        self.reward_file_paths = sorted([
            os.path.join(self.tensor_dir, 'reward', f) 
            for f in os.listdir(os.path.join(self.tensor_dir, 'reward')) if f.endswith('.pt')
        ])

        # Because each file has multiple samples in it, we need to calculate the total number of samples
        self.sizes = []
        for f in self.reward_file_paths:
            t = torch.load(f, map_location="cpu")
            self.sizes.append(t.shape[0])
        # Cumsum the individual file sample sizes
        self.cumsum = torch.cumsum(torch.tensor(self.sizes), dim=0)

    def __len__(self):
        return self.cumsum[-1].item()
    
    # Load the S, A, R tensors with caching (as created in the __init__) #
    def _load_state(self, file_idx):
        return torch.load(self.state_file_paths[file_idx], map_location="cpu")

    def _load_action(self, file_idx):
        return torch.load(self.action_file_paths[file_idx], map_location="cpu")

    def _load_reward(self, file_idx):
        return torch.load(self.reward_file_paths[file_idx], map_location="cpu")

    def __getitem__(self, idx):
        # Get the idx for the file in the list of files
        file_idx = torch.searchsorted(self.cumsum, torch.tensor(idx), right=True).item()
        
        # Get the idx of the sample within its file
        local_idx = idx if file_idx == 0 else idx - self.cumsum[file_idx - 1]
        
        # Grab the state, action, and reward, while checking the cache first 
        state = self.load_state(file_idx)[local_idx]
        action = self.load_action(file_idx)[local_idx]
        reward = self.load_reward(file_idx)[local_idx]
        return {'state': state, 'action': action, 'reward': reward}
    
class EncoderDataLoader():
    """Very simple wrapper around PyTorch DataLoader for EncoderDataLoader Dataset"""
    def __init__(self,
                 dataset: EncoderDataset,
                 batch_size: int = 64,
                 shuffle: bool = True, 
                 num_workers: int = 0,
                 pin_memory: bool = True,
                 persistent_workers: bool = False):
        
        self.data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers
        )
    
    def get_data_loader(self):
        return self.data_loader

