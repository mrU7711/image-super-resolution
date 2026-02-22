"""Tests for SRCNN."""

import pytest
import torch
from src.srcnn import SRCNN

class TestSRCNN:
    def test_output_shape(self):
        model = SRCNN(channels=1)
        x = torch.randn(2, 1, 64, 64)
        out = model(x)
        assert out.shape == (2, 1, 64, 64)

    def test_gradient(self):
        model = SRCNN()
        x = torch.randn(1, 1, 32, 32)
        out = model(x)
        out.sum().backward()
        for p in model.parameters():
            assert p.grad is not None
