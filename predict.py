#!/usr/bin/env python3
"""Run NerveBoost inference on one image or a directory."""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from nerveboost.inference import collect_images, enhance_image, load_model

ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "weights" / "nerveboost.ckpt"


def parse_args():
    p = argparse.ArgumentParser(description="NerveBoost inference")
    p.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Input image file or directory",
    )
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=ROOT / "examples" / "outputs",
        help="Output file or directory",
    )
    p.add_argument(
        "--checkpoint",
        "-c",
        type=Path,
        default=DEFAULT_CKPT,
        help="Path to Lightning checkpoint (.ckpt)",
    )
    p.add_argument("--size", type=int, default=384, help="Network input side length")
    p.add_argument(
        "--no-restore-size",
        action="store_true",
        help="Keep network output at --size instead of original resolution",
    )
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Place the trained weights at weights/nerveboost.ckpt or pass --checkpoint."
        )

    model = load_model(args.checkpoint, device=device)
    images = collect_images(args.input)
    if not images:
        raise FileNotFoundError(f"No images found under: {args.input}")

    size = (args.size, args.size)
    restore_size = not args.no_restore_size

    if args.input.is_file():
        if not args.output.suffix:
            args.output = args.output / images[0].name
        args.output.parent.mkdir(parents=True, exist_ok=True)
        enhance_image(
            model,
            images[0],
            args.output,
            size=size,
            restore_size=restore_size,
            device=device,
        )
        print(f"Saved: {args.output}")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    for img_path in tqdm(images, desc="Enhancing"):
        out_path = args.output / img_path.name
        enhance_image(
            model,
            img_path,
            out_path,
            size=size,
            restore_size=restore_size,
            device=device,
        )
    print(f"Saved {len(images)} images to {args.output}")


if __name__ == "__main__":
    main()
