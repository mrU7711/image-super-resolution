"""SRCNN model for image super-resolution."""

import torch.nn as nn


class SRCNN(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, 9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, channels, 5, padding=2),
        )

    def forward(self, x):
        return self.net(x)
