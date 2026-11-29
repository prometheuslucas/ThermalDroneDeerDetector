"""
prepare_and_train.py
--------------------
Run this from the project root to split the dataset (if needed) and
start training.

Usage:
    python prepare_and_train.py
    python prepare_and_train.py --skip-split
    python prepare_and_train.py --no-filter-grayscale
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from config.config_loader import load_config
from data.class_policy import ClassPolicy
from data.pin_policy import PinPolicy
from data.splitter import split_dataset, read_split_manifest, policy_fingerprint
from models.anchors import compute_anchors_from_labels
from models.detector import build_detector
from models.target_builder import DEFAULT_ANCHORS
from training.dataset_builder import build_dataloaders
from training.trainer import Trainer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    """Read the command-line options (config, split control, grayscale filter)."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--skip-split", action="store_true",
                   help="Never re-split, even if the source dataset changed")
    p.add_argument("--split-only", action="store_true",
                   help="Build the split and exit without training. The "
                        "split is shipped to the GPU server and exported "
                        "for the YOLO comparison, so producing it is a "
                        "step in its own right.")
    p.add_argument("--filter-grayscale", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Drop non-thermal (RGB/composite) images before "
                        "splitting. Default: on. Use --no-filter-grayscale "
                        "to disable.")
    return p.parse_args()


def needs_resplit(base: str, images_dir: str, filter_grayscale: bool,
                  pin_policy, class_policy, split_settings: dict) -> bool:
    """
    Decide whether the existing split is stale and should be rebuilt.

    Checks, in order:
    1. Do the train/val/test folders even exist and have images?
    2. Is there a manifest from the last split? (older splits won't
       have one -- treat that as stale, to be safe.)
    3. Does the CURRENT source image listing match what was recorded
       in the manifest? This catches the case that bit us before:
       backgrounds added, RGB images filtered out, etc. -- the split
       folders still "exist", but no longer reflect the source data.
    4. Did the filter_grayscale setting change since the last split?
    5. Did the pin policy change? Its thresholds decide which groups
       are barred from val/test, so an edit invalidates the split.
       (The groups it selects also depend on the data, which check 3
       already covers.)
    6. Did the class policy change? The split now writes labels with
       the policy already applied, so an edited policy makes the
       existing split silently wrong -- it must trigger a rebuild.
    """
    for split in ("train", "val", "test"):
        folder = Path(base) / split / "images"
        if not folder.exists() or not any(folder.iterdir()):
            print(f"No existing '{split}' split found.")
            return True

    manifest = read_split_manifest(base)
    if manifest is None:
        print("No split manifest found (older split) -- re-splitting to be safe.")
        return True

    current_names = sorted(
        p.name for p in Path(images_dir).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    recorded_names = manifest.get("source_image_names", [])

    if current_names != recorded_names:
        print(f"Source dataset changed since last split "
              f"({len(current_names)} images now vs {len(recorded_names)} "
              f"at last split) -- re-splitting.")
        return True

    if manifest.get("filter_grayscale") != filter_grayscale:
        print("filter_grayscale setting changed since last split -- re-splitting.")
        return True

    recorded_pin = manifest.get("pin_policy") or {}
    if (recorded_pin.get("density_threshold") != pin_policy.density_threshold
            or recorded_pin.get("contrast_threshold") != pin_policy.contrast_threshold
            or recorded_pin.get("manual_exempt", []) != sorted(pin_policy.manual_exempt)):
        print("pin policy changed since last split (or the split predates "
              "rule-based pinning) -- re-splitting.")
        return True

    if manifest.get("class_policy") != policy_fingerprint(class_policy):
        print("class policy changed since last split (or the split predates "
              "policy-resolved labels) -- re-splitting.")
        return True

    recorded = manifest.get("split_settings")
    if recorded != split_settings:
        print(f"split settings changed since last split "
              f"({recorded} -> {split_settings}) -- re-splitting.")
        return True

    return False


def set_seed(seed: int, deterministic: bool = False) -> None:
    """
    Seed every RNG that affects a training run: Python (augmentation
    choices), NumPy (target building), and torch (weight init, data
    shuffling, dropout masks). Must run BEFORE model construction and
    dataloader creation, or the run is irreproducible -- unseeded runs
    with identical configs early-stopped anywhere between 42 and 67
    epochs with very different final AP.

    Seeding alone does NOT make two runs identical on GPU: cuDNN picks
    nondeterministic convolution kernels by default, and the per-batch
    float noise compounds until early stopping fires at different
    epochs. deterministic=True forces reproducible kernels at some
    speed cost -- use it when a run must be exactly repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main() -> None:
    """Split the dataset if needed, compute anchors, build the model and train it."""
    args = parse_args()
    cfg  = load_config(args.config)

    seed = cfg["training"].get("seed")
    if seed is not None:
        deterministic = bool(cfg["training"].get("deterministic", False))
        set_seed(int(seed), deterministic=deterministic)
        print(f"Seed: {seed}" + ("  (deterministic cuDNN)" if deterministic else ""))

    base = cfg["data"]["images_dir"].replace("/images", "").replace("\\images", "")
    # One of each policy object, shared by the splitter and the
    # staleness check, so they cannot disagree.
    class_policy = ClassPolicy.from_config(cfg)
    pin_policy = PinPolicy.from_config(cfg)
    # Every remaining knob that shapes the split, in one place so the
    # staleness check and the splitter cannot drift apart.
    split_settings = {
        "max_images_per_group": cfg["data"].get("max_images_per_group", 30),
        "val_split": cfg["data"]["val_split"],
        "test_split": cfg["data"]["test_split"],
    }

    if args.skip_split:
        print("Skipping split (--skip-split passed).")
    elif needs_resplit(base, cfg["data"]["images_dir"], args.filter_grayscale,
                       pin_policy, class_policy, split_settings):
        print("Splitting dataset into train / val / test ...")
        counts = split_dataset(
            images_dir=cfg["data"]["images_dir"],
            labels_dir=cfg["data"]["labels_dir"],
            output_dir=base,
            val_split=split_settings["val_split"],
            test_split=split_settings["test_split"],
            seed=42,
            filter_grayscale=args.filter_grayscale,
            # Was omitted until Aug 2026, so split_dataset silently used
            # its own default of 30 and the documented config knob did
            # nothing -- every split before that ignored the setting.
            max_images_per_group=split_settings["max_images_per_group"],
            pin_policy=pin_policy,
            class_policy=class_policy,
        )
        print(f"Split complete: {counts}\n")
    else:
        print("Existing split is up to date -- skipping.")

    if args.split_only:
        print("\n--split-only: stopping before training.")
        return

    train_loader, val_loader, _ = build_dataloaders(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_cfg = cfg["model"]
    model = build_detector(model_cfg)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    grid_size = cfg["data"]["image_size"] // (2 ** model_cfg["backbone_blocks"])
    print(f"Grid: {grid_size}x{grid_size}\n")

    # Anchors from the TRAIN split only (computing them on the whole
    # dataset would leak test-set box statistics into training). The
    # Trainer stores them in every checkpoint, so no manual pasting
    # into target_builder.py and no train/eval anchor mismatch.
    if model_cfg.get("auto_anchors", False):
        anchors = compute_anchors_from_labels(
            Path(base) / "train" / "labels",
            num_anchors=model_cfg["num_anchors"],
            seed=int(seed) if seed is not None else 42,
        )
    else:
        anchors = DEFAULT_ANCHORS

    trainer = Trainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        cfg=cfg["training"], device=device, grid_size=grid_size,
        anchors=anchors,
        neighbor_cells=model_cfg.get("neighbor_cells", False),
    )

    # Snapshot the exact config next to this run's history (written
    # AFTER Trainer archived the previous run, so each archive keeps
    # its own snapshot). Without it, comparing archived runs means
    # guessing which flags each one used -- see compare_runs.py.
    snapshot_path = Path(cfg["training"]["log_dir"]) / "config_snapshot.yaml"
    snapshot_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    trainer.run()

    print("\nDone. Monitor with:")
    print(f"  tensorboard --logdir {cfg['training']['log_dir']}")


if __name__ == "__main__":
    main()
