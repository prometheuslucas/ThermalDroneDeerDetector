"""
training/dataset_builder.py
---------------------------
Single Responsibility: create the three DataLoaders from config.
"""

from torch.utils.data import DataLoader

from data.class_policy import ClassPolicy
from data.dataset import DeerDataset, collate_fn
from data.mosaic import MosaicDataset
from data.transforms import TrainTransform, ValTransform, TransformConfig


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, and test DataLoaders from the config dict."""
    data_cfg = cfg["data"]
    aug_cfg  = cfg["augmentation"]
    size     = data_cfg["image_size"]

    transform_cfg = TransformConfig(
        image_size       = size,
        horizontal_flip  = aug_cfg["horizontal_flip"],
        vertical_flip    = aug_cfg["vertical_flip"],
        random_rotation  = aug_cfg["random_rotation"],
        brightness_delta = aug_cfg["brightness_delta"],
        contrast_delta   = aug_cfg["contrast_delta"],
    )

    train_transform = TrainTransform(transform_cfg)
    val_transform   = ValTransform(image_size=size)

    # One shared policy applied identically across train/val/test, so
    # "person" boxes are dropped and "roe-deer" boxes count as deer
    # the same way regardless of which split an image landed in.
    class_policy = ClassPolicy.from_config(cfg)

    base = data_cfg["images_dir"].replace("/images", "").replace("\\images", "")

    train_ds = DeerDataset(
        images_dir=f"{base}/train/images",
        labels_dir=f"{base}/train/labels",
        transform=train_transform,
        class_policy=class_policy,
    )
    val_ds = DeerDataset(
        images_dir=f"{base}/val/images",
        labels_dir=f"{base}/val/labels",
        transform=val_transform,
        class_policy=class_policy,
    )
    test_ds = DeerDataset(
        images_dir=f"{base}/test/images",
        labels_dir=f"{base}/test/labels",
        transform=val_transform,
        class_policy=class_policy,
    )

    # Mosaic wraps the TRAIN dataset only, after per-image augmentation
    # (each tile is already flipped/rotated/jittered independently).
    if aug_cfg.get("mosaic", False):
        train_ds = MosaicDataset(train_ds, prob=aug_cfg.get("mosaic_prob", 0.5))
        print(f"Mosaic augmentation: on (prob={aug_cfg.get('mosaic_prob', 0.5)})")

    batch_size  = cfg["training"]["batch_size"]
    num_workers = data_cfg["num_workers"]

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
    )

    print(f"Dataset sizes -- train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    return train_loader, val_loader, test_loader
