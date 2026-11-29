"""
tests/test_dataset.py
---------------------
Unit tests for DeerDataset and transforms. Run with: pytest tests/
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from data.class_policy import ClassPolicy
from data.dataset import DeerDataset, collate_fn
from data.transforms import ValTransform


@pytest.fixture
def fake_dataset_dir(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    for i in range(5):
        arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / f"frame_{i:03d}.jpg")
        if i < 3:
            (labels_dir / f"frame_{i:03d}.txt").write_text("0 0.5 0.5 0.1 0.1\n")

    return tmp_path


@pytest.fixture
def mixed_class_dataset_dir(tmp_path):
    """
    3 images: one deer-only, one person-only, one with both a deer
    box (class 0) and a roe-deer box (class 2) in the same image.
    Mirrors the real 0=deer, 1=Person, 2=roe-deer mapping.
    """
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    names_and_labels = {
        "deer_only":       "0 0.5 0.5 0.1 0.1\n",
        "person_only":     "1 0.5 0.5 0.1 0.1\n",
        "deer_and_roedeer": "0 0.3 0.3 0.1 0.1\n2 0.7 0.7 0.1 0.1\n",
    }
    for name, label_text in names_and_labels.items():
        arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / f"{name}.jpg")
        (labels_dir / f"{name}.txt").write_text(label_text)

    return tmp_path


class TestDeerDataset:

    def test_length(self, fake_dataset_dir):
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"))
        assert len(ds) == 5

    def test_item_keys(self, fake_dataset_dir):
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"))
        item = ds[0]
        assert "image" in item and "boxes" in item and "has_deer" in item and "path" in item

    def test_image_is_tensor(self, fake_dataset_dir):
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"))
        img = ds[0]["image"]
        assert isinstance(img, torch.Tensor)
        assert img.dtype == torch.float32
        assert img.min() >= 0.0 and img.max() <= 1.0

    def test_deer_frames_have_boxes(self, fake_dataset_dir):
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"))
        for i in range(3):
            item = ds[i]
            assert item["has_deer"].item() is True
            assert item["boxes"].shape == (1, 4)

    def test_background_frames_have_no_boxes(self, fake_dataset_dir):
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"))
        for i in [3, 4]:
            item = ds[i]
            assert item["has_deer"].item() is False
            assert item["boxes"].shape[0] == 0

    def test_transform_resize(self, fake_dataset_dir):
        transform = ValTransform(image_size=128)
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"), transform=transform)
        assert ds[0]["image"].shape == (3, 128, 128)

    def test_collate_fn(self, fake_dataset_dir):
        transform = ValTransform(image_size=64)
        ds = DeerDataset(images_dir=str(fake_dataset_dir/"images"), labels_dir=str(fake_dataset_dir/"labels"), transform=transform)
        batch = [ds[i] for i in range(3)]
        collated = collate_fn(batch)
        assert collated["images"].shape == (3, 3, 64, 64)
        assert isinstance(collated["boxes"], list) and len(collated["boxes"]) == 3

    def test_missing_images_raises(self, tmp_path):
        (tmp_path / "images").mkdir()
        (tmp_path / "labels").mkdir()
        with pytest.raises(ValueError):
            DeerDataset(images_dir=str(tmp_path/"images"), labels_dir=str(tmp_path/"labels"))


class TestDeerDatasetClassPolicy:
    """
    Confirms DeerDataset actually applies the ClassPolicy instead of
    blindly treating every box as deer -- the fix for the
    humans-labeled-as-deer bug.
    """

    def _ds(self, mixed_class_dataset_dir, policy):
        return DeerDataset(
            images_dir=str(mixed_class_dataset_dir / "images"),
            labels_dir=str(mixed_class_dataset_dir / "labels"),
            class_policy=policy,
        )

    def test_default_policy_only_keeps_class_zero(self, mixed_class_dataset_dir):
        """With the default policy (only class 0 = deer), the
        person-only image should end up with zero boxes, and the
        mixed image should keep only its class-0 box."""
        ds = self._ds(mixed_class_dataset_dir, ClassPolicy())
        by_path = {Path(item["path"]).name: item for item in (ds[i] for i in range(len(ds)))}

        assert by_path["deer_only.jpg"]["boxes"].shape[0] == 1
        assert by_path["person_only.jpg"]["boxes"].shape[0] == 0
        assert by_path["deer_and_roedeer.jpg"]["boxes"].shape[0] == 1

    def test_configured_policy_keeps_deer_and_roedeer_drops_person(self, mixed_class_dataset_dir):
        """With deer_class_ids={0,2} and ignore_class_ids={1}, person
        boxes are dropped and roe-deer boxes count as deer."""
        policy = ClassPolicy(deer_class_ids=[0, 2], ignore_class_ids=[1])
        ds = self._ds(mixed_class_dataset_dir, policy)
        by_path = {Path(item["path"]).name: item for item in (ds[i] for i in range(len(ds)))}

        assert by_path["deer_only.jpg"]["boxes"].shape[0] == 1
        assert by_path["person_only.jpg"]["boxes"].shape[0] == 0
        assert by_path["person_only.jpg"]["has_deer"].item() is False
        # Both boxes in the mixed image are now kept (class 0 and class 2)
        assert by_path["deer_and_roedeer.jpg"]["boxes"].shape[0] == 2

    def test_person_only_image_becomes_background(self, mixed_class_dataset_dir):
        """A person-only image with the person box dropped should be
        a valid background frame (zero boxes, not an error)."""
        policy = ClassPolicy(deer_class_ids=[0, 2], ignore_class_ids=[1])
        ds = self._ds(mixed_class_dataset_dir, policy)
        by_path = {Path(item["path"]).name: item for item in (ds[i] for i in range(len(ds)))}
        assert by_path["person_only.jpg"]["has_deer"].item() is False
