"""Tests for metrics."""

import pytest
import torch
from src.evaluate import psnr, ssim_simple

class TestMetrics:
    def test_psnr_perfect(self):
        t = torch.ones(1, 1, 8, 8)
        assert psnr(t, t) == float("inf")

    def test_psnr_different(self):
        a = torch.zeros(1, 1, 8, 8)
        b = torch.ones(1, 1, 8, 8)
        assert psnr(a, b) < 1

    def test_ssim_perfect(self):
        t = torch.rand(1, 1, 16, 16)
        assert ssim_simple(t, t) > 0.99
