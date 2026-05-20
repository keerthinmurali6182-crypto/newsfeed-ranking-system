import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class NewsfeedRankingDataset(Dataset):
    def __init__(self, num_samples=1000):
        """
        Custom Dataset mimicking sparse features (User ID, Post ID, Device Category)
        and continuous dense features (Time Spent, Scroll Speed) + User Age.
        """
        np.random.seed(42)
        
        # Enforce all categorical IDs to stay strictly under index 100 [0 to 99]
        self.sparse_data = np.random.randint(0, 100, size=(num_samples, 3)).astype(np.int64)
        
        # Continuous normalized numerical dense features
        self.dense_data = np.random.randn(num_samples, 2).astype(np.float32)
        
        # Continuous numerical Age feature (un-normalized representation)
        self.age_data = np.random.randint(18, 70, size=(num_samples, 1)).astype(np.float32)
        
        # Binary target flags (1 = Clicked/Engaged, 0 = Skipped)
        self.labels = np.random.randint(0, 2, size=(num_samples, 1)).astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sparse_data[idx], dtype=torch.long),
            torch.tensor(self.dense_data[idx], dtype=torch.float32),
            torch.tensor(self.age_data[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )

def get_feed_loaders(batch_size=32):
    dataset = NewsfeedRankingDataset()
    
    # Calculate dataset splits cleanly
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    # FIXED: Replaced 'val_set' typo with 'val_size'
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    
    # Structural layout metadata returned to guide model layer construction
    sparse_dims = [100, 100, 100] # Specifies vocab size constraint for each feature column
    dense_dim = 2
    
    return train_loader, val_loader, sparse_dims, dense_dim