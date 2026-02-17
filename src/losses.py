"""Loss functions for super-resolution."""

import torch.nn as nn


class PixelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.MSELoss()

    def forward(self, pred, target):
        return self.loss(pred, target)
