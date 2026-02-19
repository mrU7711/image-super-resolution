"""Training pipeline."""

import yaml
import torch
from src.srcnn import SRCNN
from src.dataset import SRDataset
from src.losses import PixelLoss
from torch.utils.data import DataLoader

def train(config_path="config/config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    model = SRCNN(config["model"]["channels"])
    dataset = SRDataset(n=100, scale=config["model"]["upscale_factor"])
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"])
    criterion = PixelLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    for epoch in range(min(config["training"]["epochs"], 5)):
        total_loss = 0
        for lr, hr in loader:
            import torch.nn.functional as F
            lr_up = F.interpolate(lr, size=hr.shape[2:], mode="bicubic", align_corners=False)
            pred = model(lr_up)
            loss = criterion(pred, hr)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} loss: {total_loss/len(loader):.6f}")

if __name__ == "__main__":
    train()
