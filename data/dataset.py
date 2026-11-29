"""
data/dataset.py
---------------
Single Responsibility: knows how to find image files and their
matching YOLO label files, load them, and hand them to a transform.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from data.class_policy import ClassPolicy


class DeerDataset(Dataset):
    """
    PyTorch Dataset for binary deer detection from YOLO-format data.

    Which class IDs count as "deer" (and which are dropped entirely)
    is decided by a ClassPolicy, not hardcoded here -- see
    data/class_policy.py. This matters because merged datasets can mix
    real categories like "person" or "roe-deer" under arbitrary class
    IDs; blindly treating every box as deer silently contaminates
    training with non-deer boxes.

    Args:
        images_dir (str | Path): Folder containing image files (.jpg, .png, .jpeg).
        labels_dir (str | Path): Folder containing matching YOLO .txt label files.
        transform (callable, optional): Receives (PIL.Image, np.ndarray of boxes) and returns
            (torch.Tensor, np.ndarray).
        class_policy (ClassPolicy, optional): Decides which class IDs are deer vs. ignored. Defaults to
            treating only class 0 as deer if not given.
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        transform: Optional[Callable] = None,
        class_policy: Optional[ClassPolicy] = None,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transform = transform
        self.class_policy = class_policy or ClassPolicy()

        self.samples = self._collect_samples()

        if len(self.samples) == 0:
            raise ValueError(
                f"No images found in '{self.images_dir}'. "
                f"Accepted extensions: {self.IMAGE_EXTENSIONS}"
            )

    def _collect_samples(self) -> list[tuple[Path, Path]]:
        samples = []
        for img_path in sorted(self.images_dir.iterdir()):
            if img_path.suffix.lower() not in self.IMAGE_EXTENSIONS:
                continue
            label_path = self.labels_dir / (img_path.stem + ".txt")
            samples.append((img_path, label_path))
        return samples

    def _load_boxes(self, label_path: Path) -> np.ndarray:
        if not label_path.exists():
            return np.zeros((0, 4), dtype=np.float32)

        boxes = []
        with label_path.open("r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                if not self.class_policy.is_deer(class_id):
                    continue
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append([cx, cy, w, h])

        if not boxes:
            return np.zeros((0, 4), dtype=np.float32)
        return np.array(boxes, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        img_path, label_path = self.samples[index]
        image = Image.open(img_path).convert("RGB")
        boxes = self._load_boxes(label_path)

        if self.transform is not None:
            image, boxes = self.transform(image, boxes)
        else:
            image = TF.to_tensor(image)

        return {
            "image":    image,
            "boxes":    torch.as_tensor(boxes, dtype=torch.float32),
            "has_deer": torch.tensor(len(boxes) > 0, dtype=torch.bool),
            "path":     str(img_path),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Stack images, keep variable-length box lists as a Python list."""
    images   = torch.stack([s["image"] for s in batch])
    boxes    = [s["boxes"] for s in batch]
    has_deer = torch.stack([s["has_deer"] for s in batch])
    paths    = [s["path"] for s in batch]

    return {
        "images":   images,
        "boxes":    boxes,
        "has_deer": has_deer,
        "paths":    paths,
    }
