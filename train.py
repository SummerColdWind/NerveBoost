#!/usr/bin/env python3
"""Train NerveBoost on a custom CCM dataset with image/mask pairs."""

import argparse
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from nerveboost.data import NerveDataset
from nerveboost.model import ModelInterface

ROOT = Path(__file__).resolve().parent


def validate_data_root(path: Path, name: str) -> None:
    images = path / "images"
    masks = path / "masks"
    if not images.is_dir() or not masks.is_dir():
        raise FileNotFoundError(
            f"{name} directory must contain 'images/' and 'masks/' subfolders: {path}"
        )


def parse_args():
    p = argparse.ArgumentParser(description="Train NerveBoost")
    p.add_argument("--train-dir", type=Path, required=True, help="Training split root (images/ + masks/)")
    p.add_argument("--val-dir", type=Path, required=True, help="Validation split root")
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs", help="Lightning log and checkpoint directory")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--l1-weight", type=float, default=1.0)
    p.add_argument("--edge-weight", type=float, default=1.2)
    p.add_argument("--smooth-weight", type=float, default=1.0)
    p.add_argument("--contract-weight", type=float, default=0.5)
    p.add_argument("--diff-scale", type=float, default=5.0)
    p.add_argument("--checkpoint-every", type=int, default=10, help="Save checkpoint every N epochs")
    return p.parse_args()


def main():
    args = parse_args()
    validate_data_root(args.train_dir, "train")
    validate_data_root(args.val_dir, "val")
    torch.set_float32_matmul_precision("high")

    train_set = NerveDataset(args.train_dir, augment=True)
    val_set = NerveDataset(args.val_dir, augment=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ModelInterface(
        lr=args.lr,
        l1_weight=args.l1_weight,
        edge_weight=args.edge_weight,
        smooth_weight=args.smooth_weight,
        contract_weight=args.contract_weight,
        diff_scale=args.diff_scale,
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        save_top_k=-1,
        every_n_epochs=args.checkpoint_every,
        save_last=True,
        filename="epoch-{epoch:03d}",
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices="auto",
        default_root_dir=str(args.output_dir),
        log_every_n_steps=5,
        callbacks=[checkpoint_cb],
    )
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
