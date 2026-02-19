"""Super-resolution dataset."""

import torch
from torch.utils.data import Dataset
import numpy as np


class SRDataset(Dataset):
    def __init__(self, n=200, hr_size=128, scale=2):
        self.n = n
        self.hr_size = hr_size
        self.lr_size = hr_size // scale
        self.scale = scale

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        np.random.seed(idx)
        hr = np.random.rand(1, self.hr_size, self.hr_size).astype(np.float32)
        lr = hr[:, ::self.scale, ::self.scale]
        return torch.tensor(lr), torch.tensor(hr)
