"""
tests/test_pin_policy.py
------------------------
Tests for the computed pin rules: herd density and target/background
thermal inversion. Both must be decidable from images and labels
alone -- a criterion derived from evaluation output would be
indistinguishable from curating the test set to flatter the score.
"""

import numpy as np
import pytest
from PIL import Image

from data.class_policy import ClassPolicy
from data.pin_policy import (
    GroupStats, PinPolicy, compute_group_stats, image_contrast,
    read_deer_boxes, select_pinned,
)


def _write_image(path, background: int, patches=(), value: int = 255):
    """Grayscale image with optional bright/dark patches at normalised
    (cx, cy, w, h) positions."""
    arr = np.full((64, 64), background, dtype=np.uint8)
    for cx, cy, bw, bh in patches:
        x0, x1 = int((cx - bw / 2) * 64), int((cx + bw / 2) * 64)
        y0, y1 = int((cy - bh / 2) * 64), int((cy + bh / 2) * 64)
        arr[y0:y1, x0:x1] = value
    Image.fromarray(arr).save(path)


class TestReadDeerBoxes:
    def test_applies_class_policy(self, tmp_path):
        label = tmp_path / "a.txt"
        label.write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n2 0.8 0.8 0.1 0.1\n",
                         encoding="utf-8")
        boxes, dropped = read_deer_boxes(label, ClassPolicy([0, 2], [1]))
        assert len(boxes) == 2 and dropped == 1

    def test_missing_file_is_background_not_an_error(self, tmp_path):
        boxes, dropped = read_deer_boxes(tmp_path / "nope.txt", ClassPolicy())
        assert boxes == [] and dropped == 0

    def test_ignores_malformed_rows(self, tmp_path):
        label = tmp_path / "a.txt"
        label.write_text("0 0.5 0.5 0.1 0.1\ngarbage\n0 0.5\n", encoding="utf-8")
        boxes, _ = read_deer_boxes(label, ClassPolicy())
        assert len(boxes) == 1


class TestImageContrast:
    def test_bright_target_on_dark_background_is_positive(self, tmp_path):
        p = tmp_path / "hot.png"
        box = (0.5, 0.5, 0.2, 0.2)
        _write_image(p, background=40, patches=[box], value=220)
        assert image_contrast(p, [box]) > 0

    def test_dark_target_on_bright_background_is_negative(self, tmp_path):
        """The inversion the rule exists to catch: a sun-heated canopy
        brighter than the animal."""
        p = tmp_path / "inverted.png"
        box = (0.5, 0.5, 0.2, 0.2)
        _write_image(p, background=220, patches=[box], value=40)
        assert image_contrast(p, [box]) < 0

    def test_undefined_without_boxes(self, tmp_path):
        p = tmp_path / "bg.png"
        _write_image(p, background=100)
        assert image_contrast(p, []) is None

    def test_undefined_when_boxes_cover_everything(self, tmp_path):
        p = tmp_path / "full.png"
        _write_image(p, background=100)
        assert image_contrast(p, [(0.5, 0.5, 1.0, 1.0)]) is None


class TestGroupStats:
    def test_density_is_boxes_per_image_not_total(self):
        """The defect in the old hand list: total count is density x
        group size, so a big ordinary group outranked a small herd."""
        big_ordinary = GroupStats(n_images=50, n_boxes=120)
        small_herd = GroupStats(n_images=12, n_boxes=96)
        assert big_ordinary.n_boxes > small_herd.n_boxes
        assert small_herd.density > big_ordinary.density
        assert small_herd.density == pytest.approx(8.0)
        assert big_ordinary.density == pytest.approx(2.4)

    def test_background_group_has_zero_density_and_no_contrast(self):
        stats = GroupStats(n_images=5, n_boxes=0)
        assert stats.density == 0.0
        assert stats.contrast is None


class TestSelectPinned:
    POLICY = PinPolicy(density_threshold=5.0, contrast_threshold=0.0)

    def test_pins_on_density(self):
        stats = {"herd": GroupStats(12, 96, [30.0])}
        assert "herd" in select_pinned(stats, self.POLICY)

    def test_pins_on_negative_contrast(self):
        stats = {"canopy": GroupStats(10, 10, [-22.8])}
        pinned = select_pinned(stats, self.POLICY)
        assert "canopy" in pinned and "contrast" in pinned["canopy"]

    def test_leaves_ordinary_groups_alone(self):
        stats = {"field": GroupStats(50, 120, [35.0])}
        assert select_pinned(stats, self.POLICY) == {}

    def test_never_pins_background_only_groups(self):
        """Zero density and undefined contrast must not trip either rule."""
        stats = {"bg_flight9": GroupStats(n_images=8, n_boxes=0)}
        assert select_pinned(stats, self.POLICY) == {}

    def test_manual_exempt_survives_a_matching_rule(self):
        stats = {"keep_me": GroupStats(12, 96, [-5.0])}
        policy = PinPolicy(5.0, 0.0, manual_exempt=("keep_me",))
        assert select_pinned(stats, policy) == {}

    def test_threshold_is_inclusive_at_the_boundary(self):
        assert select_pinned({"g": GroupStats(10, 50, [9.0])}, self.POLICY)
        assert not select_pinned({"g": GroupStats(10, 49, [9.0])}, self.POLICY)


class TestComputeGroupStats:
    def test_measures_density_and_contrast_per_group(self, tmp_path):
        images, labels = tmp_path / "img", tmp_path / "lbl"
        images.mkdir(); labels.mkdir()
        box = (0.5, 0.5, 0.25, 0.25)

        groups = {"hot": [], "inverted": [], "bg": []}
        for i in range(3):
            p = images / f"hot-{i}.png"
            _write_image(p, background=30, patches=[box], value=240)
            (labels / f"hot-{i}.txt").write_text(
                "0 0.5 0.5 0.25 0.25\n0 0.2 0.2 0.05 0.05\n", encoding="utf-8")
            groups["hot"].append(p)

            q = images / f"inverted-{i}.png"
            _write_image(q, background=240, patches=[box], value=30)
            (labels / f"inverted-{i}.txt").write_text(
                "0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            groups["inverted"].append(q)

            r = images / f"bg-{i}.png"
            _write_image(r, background=120)
            groups["bg"].append(r)

        stats = compute_group_stats(groups, labels, ClassPolicy())
        assert stats["hot"].density == pytest.approx(2.0)
        assert stats["hot"].contrast > 0
        assert stats["inverted"].contrast < 0
        assert stats["bg"].density == 0.0 and stats["bg"].contrast is None

        pinned = select_pinned(stats, PinPolicy())
        assert set(pinned) == {"inverted"}


class TestPinPolicyFromConfig:
    def test_reads_thresholds_and_exemptions(self):
        cfg = {"data": {"pin_policy": {"density_threshold": 4.0,
                                       "contrast_threshold": -1.0,
                                       "manual_exempt": ["a", "b"]}}}
        policy = PinPolicy.from_config(cfg)
        assert policy.density_threshold == 4.0
        assert policy.contrast_threshold == -1.0
        assert policy.manual_exempt == ("a", "b")

    def test_defaults_when_absent(self):
        policy = PinPolicy.from_config({"data": {}})
        assert policy.density_threshold == 5.0
        assert policy.contrast_threshold == 0.0
        assert policy.manual_exempt == ()


class TestPostSplitAssertion:
    """The rules are only worth something if the split is VERIFIED
    against them afterwards. This is the check that would have caught a
    12-boxes/frame herd sitting in test."""

    @staticmethod
    def _dataset(tmp_path, dense_groups=1):
        images, labels = tmp_path / "images", tmp_path / "labels"
        images.mkdir(); labels.mkdir()
        for g in range(dense_groups):
            for i in range(4):
                _write_image(images / f"herd{g}-{i}.jpg", background=30,
                             patches=[(0.5, 0.5, 0.2, 0.2)])
                (labels / f"herd{g}-{i}.txt").write_text(
                    "\n".join("0 0.5 0.5 0.05 0.05" for _ in range(9)),
                    encoding="utf-8")
        for i in range(16):
            _write_image(images / f"plain{i:02d}-1.jpg", background=30,
                         patches=[(0.5, 0.5, 0.2, 0.2)])
            (labels / f"plain{i:02d}-1.txt").write_text(
                "0 0.5 0.5 0.05 0.05", encoding="utf-8")
        return images, labels

    def test_dense_group_is_pinned_so_the_assertion_passes(self, tmp_path):
        from data.splitter import split_dataset
        images, labels = self._dataset(tmp_path)
        split_dataset(str(images), str(labels), str(tmp_path),
                      val_split=0.25, test_split=0.25, seed=1)
        for split in ("val", "test"):
            names = {p.name for p in (tmp_path / split / "images").iterdir()}
            assert not any(n.startswith("herd") for n in names)

    def test_guard_raises_for_a_violating_group_in_test(self):
        """Drive the guard directly with a split that should never
        exist: a 12-boxes/frame herd sitting in test. If pinning and
        verification ever drift apart, this is what catches it."""
        from pathlib import Path
        from data.splitter import _assert_eval_splits_are_representative

        herd = [Path("herd-1.jpg")]
        groups = {"herd": herd, "plain": [Path("plain-1.jpg")]}
        stats = {"herd": GroupStats(1, 12, [20.0]),
                 "plain": GroupStats(1, 1, [20.0])}
        splits = {"train": groups["plain"], "val": [], "test": herd}

        with pytest.raises(AssertionError, match="herd in test"):
            _assert_eval_splits_are_representative(
                splits, groups, stats, PinPolicy())

    def test_guard_allows_an_exempt_group_in_test(self, capsys):
        """Exemption is a decision, so it passes -- but it must be
        announced, never silent."""
        from pathlib import Path
        from data.splitter import _assert_eval_splits_are_representative

        herd = [Path("herd-1.jpg")]
        groups = {"herd": herd}
        stats = {"herd": GroupStats(1, 12, [20.0])}
        splits = {"train": [], "val": [], "test": herd}

        _assert_eval_splits_are_representative(
            splits, groups, stats, PinPolicy(manual_exempt=("herd",)))
        assert "manually exempt" in capsys.readouterr().out.lower()
