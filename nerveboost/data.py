import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}


def imread(path, flag=cv2.IMREAD_GRAYSCALE):
    """Read image with Unicode path support on Windows."""
    img_array = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(img_array, flag)


def imwrite(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    buf.tofile(path)


def apply_gamma_on_mask(img, mask, gamma=0.5):
    img_normalized = img.astype(np.float32) / 255.0
    gamma_img = np.power(img_normalized, gamma)
    mask_weight = mask.astype(np.float32) / 255.0
    if len(img.shape) == 3 and len(mask_weight.shape) == 2:
        mask_weight = cv2.cvtColor(mask_weight, cv2.COLOR_GRAY2BGR)
    result = gamma_img * mask_weight + img_normalized * (1.0 - mask_weight)
    return (result * 255.0).clip(0, 255).astype(np.uint8)


def random_rotate_flip(img, mask):
    k = random.randint(0, 3)
    if k > 0:
        img = np.rot90(img, k)
        mask = np.rot90(mask, k)
    if random.random() < 0.5:
        img = np.fliplr(img)
        mask = np.fliplr(mask)
    if random.random() < 0.5:
        img = np.flipud(img)
        mask = np.flipud(mask)
    return img.copy(), mask.copy()


class NerveDataset(torch.utils.data.Dataset):
    """
    Weakly supervised CCM dataset.

    Expected layout per split directory::
        <root>/images/<name>.png
        <root>/masks/<name>.png   # binary nerve mask (0 / 255)
    """

    def __init__(
        self,
        root_path,
        img_dirname="images",
        mask_dirname="masks",
        *,
        img_shape=(384, 384),
        gamma=0.4,
        augment=False,
    ):
        self.root = root_path
        self.img_shape = img_shape
        self.gamma = gamma
        self.img_dir = os.path.join(self.root, img_dirname)
        self.mask_dir = os.path.join(self.root, mask_dirname)
        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        self.filenames = sorted(
            f.name
            for f in Path(self.img_dir).iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.filenames:
            raise ValueError(f"No images found in {self.img_dir}")
        self.augment = augment

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img_path = os.path.join(self.img_dir, filename)
        mask_path = os.path.join(self.mask_dir, filename)

        img = imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        if not os.path.isfile(mask_path):
            raise FileNotFoundError(f"Missing mask for {filename}: {mask_path}")
        mask = imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read mask: {mask_path}")
        if img.shape[:2] != self.img_shape[::-1]:
            img = cv2.resize(img, self.img_shape)
            mask = cv2.resize(mask, self.img_shape)

        if self.augment:
            img, mask = random_rotate_flip(img, mask)

        img_gamma = apply_gamma_on_mask(img, mask, gamma=self.gamma)
        img = img.astype(np.float32) / 255.0
        img_gamma = img_gamma.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.float32)

        img = torch.from_numpy(img).unsqueeze(0)
        img_gamma = torch.from_numpy(img_gamma).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)
        return img, mask, img_gamma
