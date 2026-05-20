from pathlib import Path

import cv2
import numpy as np
import torch

from nerveboost.data import imread, imwrite
from nerveboost.model import ModelInterface

DEFAULT_SIZE = (384, 384)


def load_model(checkpoint: str | Path, device: torch.device | None = None) -> ModelInterface:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelInterface.load_from_checkpoint(str(checkpoint), map_location=device)
    model.to(device)
    model.eval()
    return model


def preprocess_image(img: np.ndarray, size=DEFAULT_SIZE) -> tuple[torch.Tensor, tuple[int, int]]:
    original_size = (img.shape[1], img.shape[0])
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(img, size)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    return tensor, original_size


@torch.inference_mode()
def enhance_image(
    model: ModelInterface,
    image_path: str | Path,
    output_path: str | Path | None = None,
    *,
    size=DEFAULT_SIZE,
    restore_size: bool = True,
    device: torch.device | None = None,
) -> np.ndarray:
    if device is None:
        device = next(model.parameters()).device

    img = imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    tensor, original_size = preprocess_image(img, size=size)
    tensor = tensor.to(device)
    pred = torch.clamp(model(tensor), 0, 1)
    pred_np = pred.squeeze().cpu().numpy()

    if restore_size and original_size != size:
        pred_np = cv2.resize(pred_np, original_size)

    pred_uint8 = (pred_np * 255).astype(np.uint8)
    if output_path is not None:
        imwrite(str(output_path), pred_uint8)
    return pred_uint8


def collect_images(path: str | Path) -> list[Path]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if path.is_file():
        return [path]
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in exts)
