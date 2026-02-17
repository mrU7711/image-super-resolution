"""ESRGAN generator for super-resolution."""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels),
            nn.PReLU(), nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class ESRGANGenerator(nn.Module):
    def __init__(self, in_channels=1, num_residual=8, upscale=2):
        super().__init__()
        self.initial = nn.Sequential(nn.Conv2d(in_channels, 64, 9, padding=4), nn.PReLU())
        self.residuals = nn.Sequential(*[ResidualBlock() for _ in range(num_residual)])
        self.post_res = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64))
        upsample = []
        for _ in range(upscale // 2):
            upsample += [nn.Conv2d(64, 256, 3, padding=1), nn.PixelShuffle(2), nn.PReLU()]
        self.upsample = nn.Sequential(*upsample)
        self.output = nn.Conv2d(64, in_channels, 9, padding=4)

    def forward(self, x):
        init = self.initial(x)
        res = self.post_res(self.residuals(init)) + init
        up = self.upsample(res)
        return self.output(up)
