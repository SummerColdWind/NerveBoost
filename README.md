# NerveBoost

**NerveBoost** is a deep learning framework for denoising and contrast enhancement of corneal confocal microscopy (CCM) nerve images. It uses anatomical nerve masks as weak supervision and a composite loss that encodes region-specific weighting, gradient consistency, background smoothness, and nerve–stroma contrast.

| Original | Enhanced |
|:--------:|:--------:|
| ![Input](examples/images/sample_04.jpg) | ![Output](examples/outputs/sample_04.jpg) |

*Example: `examples/images/sample_04.jpg` → model output. More pairs in `examples/outputs/`.*

## Features

- U-Net backbone with instance-normalized residual blocks
- Weakly supervised training from noisy CCM images + binary nerve masks
- Single-image and batch inference at 384×384 (optional resize back to original resolution)
- Pre-trained weights for immediate use on example images

## Requirements

- Python 3.10+
- PyTorch 2.x + PyTorch Lightning 2.x
- CUDA GPU recommended (CPU inference is supported)

Clone and install from the repository root (`NerveBoost/`):

```bash
git clone https://github.com/SummerColdWind/NerveBoost.git
cd NerveBoost
pip install -e .
# or: pip install -r requirements.txt
```

> The release checkpoint `weights/nerveboost.ckpt` is about **24 MB**. It is stored in the repo directly (no Git LFS required).

## Quick start (inference)

Pre-trained weights are in `weights/nerveboost.ckpt`. Example inputs are in `examples/images/`; corresponding enhanced results are in `examples/outputs/`.

```bash
# Single image
python predict.py -i examples/images/sample_01.png -o examples/outputs/sample_01.png

# All example images
python predict.py -i examples/images -o examples/outputs
```

Options:

| Flag | Description |
|------|-------------|
| `-i`, `--input` | Input file or folder |
| `-o`, `--output` | Output file or folder |
| `-c`, `--checkpoint` | Checkpoint path (default: `weights/nerveboost.ckpt`) |
| `--size` | Network input size (default: 384) |
| `--no-restore-size` | Do not resize output to original image size |

## Training

Prepare data in this layout (paired filenames):

```
data/
  train/
    images/   # grayscale CCM patches
    masks/    # binary nerve masks (0 / 255)
  val/
    images/
    masks/
```

Default hyperparameters match the released full model (`l1=1.0`, `edge=1.2`, `smooth=1.0`, `contract=0.5`, `diff_scale=5.0`).

```bash
python train.py --train-dir data/train --val-dir data/val --output-dir runs/exp1
```

Checkpoints are written to `runs/exp1/checkpoints/` (including `last.ckpt`).

## Project layout

```
NerveBoost/
├── nerveboost/          # Core library
│   ├── net.py           # Network architecture
│   ├── model.py         # Lightning training module
│   ├── loss.py          # Composite loss
│   ├── data.py          # Dataset and I/O helpers
│   └── inference.py     # Inference utilities
├── train.py             # Training entry point
├── predict.py           # Inference entry point
├── weights/
│   └── nerveboost.ckpt  # Pre-trained weights
├── examples/
│   ├── images/          # Sample CCM images
│   └── outputs/         # Inference outputs (generated)
├── requirements.txt
└── README.md
```

## Verify installation

```bash
python predict.py -i examples/images/sample_01.png -o examples/outputs/sample_01.png
```

## Example data

Images under `examples/images/` are de-identified CCM samples for demonstration only. Do not use them to infer patient identity or for clinical decisions.

## Citation

> Qincheng Qiao and Xinguo Hou, "Anatomy-guided weakly supervised learning framework for corneal nerve image denoising and enhancement," Biomed. Opt. Express 17, 3747-3762 (2026)

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE) (GPL-3.0).
