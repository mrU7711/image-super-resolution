"""SR evaluation metrics."""

import torch
import numpy as np


def psnr(pred, target, max_val=1.0):
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float("inf")
    return 10 * np.log10(max_val ** 2 / mse)


def ssim_simple(pred, target):
    pred_np = pred.squeeze().detach().numpy()
    target_np = target.squeeze().detach().numpy()
    mu_p, mu_t = pred_np.mean(), target_np.mean()
    var_p, var_t = pred_np.var(), target_np.var()
    cov = np.mean((pred_np - mu_p) * (target_np - mu_t))
    c1, c2 = 0.01**2, 0.03**2
    return ((2*mu_p*mu_t+c1)*(2*cov+c2)) / ((mu_p**2+mu_t**2+c1)*(var_p+var_t+c2))
