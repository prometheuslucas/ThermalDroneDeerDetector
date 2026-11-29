"""
main.py
-------
Entry point. Wires all components together using the config file.

Run from the project root:
    python main.py
    python main.py --config config/config.yaml

Dependency graph (all dependencies flow inward):
    main.py
     ├── config/config_loader.py
     ├── training/dataset_builder.py
     │    ├── data/dataset.py
     │    └── data/transforms.py
     ├── models/backbone.py
     ├── models/detector.py
     └── training/trainer.py
          ├── models/loss.py
          └── models/target_builder.py
"""

import argparse

import torch

from config.config_loader import load_config
from models.backbone import DeerBackbone
from models.detector import DeerDetector
from training.dataset_builder import build_dataloaders
from training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train deer detector")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML config file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(args.config)

    # ── Device ───────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Data ─────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    # ── Model ────────────────────────────────────────────────────────────
    model_cfg = cfg["model"]

    backbone = DeerBackbone(
        in_channels   = 3,
        base_channels = model_cfg["base_channels"],
        num_blocks    = model_cfg["backbone_blocks"],
    )

    model = DeerDetector(
        backbone    = backbone,
        num_anchors = model_cfg["num_anchors"],
    )

    # Quick sanity check: print model parameter count
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # ── Trainer ──────────────────────────────────────────────────────────
    # Grid size = image_size / 2^num_blocks
    # With image_size=416 and backbone_blocks=3: 416 / 8 = 52
    grid_size = cfg["data"]["image_size"] // (2 ** model_cfg["backbone_blocks"])
    print(f"Grid size: {grid_size}×{grid_size}")

    trainer = Trainer(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        cfg          = cfg["training"],
        device       = device,
        grid_size    = grid_size,
    )

    trainer.run()

    print("\nTo view training curves:")
    print(f"  tensorboard --logdir {cfg['training']['log_dir']}")


if __name__ == "__main__":
    main()
