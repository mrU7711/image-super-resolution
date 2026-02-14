# Image Super Resolution

Deep learning image super-resolution using SRCNN and ESRGAN architectures for upscaling low-resolution images.

## Project Structure

```
image-super-resolution/
├── src/
│   ├── srcnn.py             # SRCNN model
│   ├── esrgan.py            # ESRGAN generator
│   ├── dataset.py           # SR dataset loader
│   ├── losses.py            # Perceptual and pixel losses
│   ├── train.py             # Training pipeline
│   ├── evaluate.py          # PSNR and SSIM metrics
│   └── utils.py             # Image utilities
├── tests/
│   ├── test_srcnn.py
│   └── test_metrics.py
├── config/config.yaml
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/image-super-resolution.git
cd image-super-resolution
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train --config config/config.yaml
```

## Metrics

| Model | PSNR | SSIM |
|-------|------|------|
| SRCNN | 32.75 | 0.9090 |
| ESRGAN | 28.40 | 0.8150 |

## License

MIT License
