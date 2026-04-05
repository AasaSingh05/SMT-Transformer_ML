import torch
from torch.utils.data import Dataset
import numpy as np

class MultiTemporalSatelliteDataset(Dataset):
    """
    Simulated dataset for Self-Supervised Multi-Temporal Spectral Transformer.
    Generates random multi-temporal satellite imagery data for training/testing.
    """
    def __init__(self, num_samples=100, seq_len=4, img_size=256, channels=15, num_classes=5, transform=None):
        """
        Args:
            num_samples (int): Number of total mock samples to generate.
            seq_len (int): T - number of timestamps per sequence.
            img_size (int): H and W dimensions (resolution).
            channels (int): C - number of spectral channels.
            num_classes (int): K - number of landcover classes for segmentation.
            transform: Optional transforms to be applied on a sample.
        """
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.img_size = img_size
        self.channels = channels
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate raw random image sequence: [T, C, H, W]
        # In actual implementation, you'd load TIFF/GeoTIFF files here.
        images = torch.rand(self.seq_len, self.channels, self.img_size, self.img_size)
        
        # Generate random segmentation map for the full target
        # Shape: [H, W] with integer class labels [0, num_classes-1]
        label = torch.randint(0, self.num_classes, (self.img_size, self.img_size), dtype=torch.long)

        # Basic spatial/spectral augmentations simulate real-world noise Let's add simple dropout
        if self.transform:
            images = self.transform(images)
            
        # Example of temporal/spectral dropout logic mock
        if torch.rand(1).item() < 0.2: # 20% chance to drop a random timestamp 
             drop_t = torch.randint(0, self.seq_len, (1,)).item()
             images[drop_t] = 0.0 # simulate missing data
             
        # Generate optional change mask: 1 where change occurs, 0 otherwise
        change_mask = torch.randint(0, 2, (self.img_size, self.img_size), dtype=torch.float32)

        return {
            "image": images,         # [T, C, H, W]
            "label": label,          # [H, W]
            "change_mask": change_mask # [H, W]
        }
