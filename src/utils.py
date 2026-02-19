"""Image utilities."""

import numpy as np

def numpy_to_tensor(img):
    if img.ndim == 2:
        img = img[np.newaxis, :, :]
    import torch
    return torch.from_numpy(img.astype(np.float32))
