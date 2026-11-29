"""
data/pin_policy.py
------------------
Single Responsibility: decide, from images and labels alone, which
source groups must be forced into the training split.

Why a computed rule instead of a list
-------------------------------------
Some flights are not representative of the deployment case (thermal
drone over agricultural fields, one or two fawns before mowing). They
are valuable training signal but distort evaluation, so they are pinned
to train. That decision used to be a hand-maintained list, which had
two defects:

1. It used TOTAL box count as a herd proxy. Total is density x group
   size, so a 50-image group with 120 boxes (2.4/frame, ordinary) got
   pinned while a 12-image group with 96 boxes (8.0/frame, a real
   herd) did not.
2. It only ever considered groups that happened to land in test, since
   that is where per-group evaluation output was visible. Groups
   sitting in train were never examined, and a re-split can move any
   of them into test.

Both rules here are computable BEFORE training, from pixels and labels,
with no model and no evaluation output involved. That is the point: if
the criterion were derived from results, excluding a flight would be
indistinguishable from curating the test set to flatter the score.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from data.class_policy import ClassPolicy

# Stats are computed on downscaled copies; full resolution changes
# nothing about a mean-intensity comparison and costs much more time.
_STATS_THUMBNAIL = (512, 512)


def read_deer_boxes(label_path: Path, policy: ClassPolicy):
    """
    Parse one YOLO label file through the class policy.

    Returns (deer_boxes, dropped_count) where deer_boxes is a list of
    (cx, cy, w, h) normalised tuples and dropped_count counts boxes
    removed by the policy. A missing file yields ([], 0) -- a
    background image, not an error.
    """
    boxes, dropped = [], 0
    if not label_path.exists():
        return boxes, dropped
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            continue  # header or malformed row
        if policy.is_deer(class_id):
            boxes.append((cx, cy, bw, bh))
        else:
            dropped += 1
    return boxes, dropped


def image_contrast(image_path: Path, boxes) -> float | None:
    """
    Mean pixel intensity inside the GT boxes minus mean intensity
    outside them, for one image.

    Negative means the labelled animals are NOT the brightest thing in
    frame -- typically a sun-heated canopy or field is -- which inverts
    the "find the hot blob" prior the detector relies on.

    Returns None when the measure is undefined: no boxes, or boxes
    covering the whole frame (no "outside" to compare against).
    """
    if not boxes:
        return None
    im = Image.open(image_path).convert("L")
    im.thumbnail(_STATS_THUMBNAIL)
    a = np.asarray(im, dtype=np.float32)
    height, width = a.shape

    mask = np.zeros((height, width), bool)
    for cx, cy, bw, bh in boxes:
        x0, x1 = int((cx - bw / 2) * width), int(np.ceil((cx + bw / 2) * width))
        y0, y1 = int((cy - bh / 2) * height), int(np.ceil((cy + bh / 2) * height))
        mask[max(y0, 0):min(y1, height), max(x0, 0):min(x1, width)] = True

    if not mask.any() or mask.all():
        return None
    return float(a[mask].mean() - a[~mask].mean())


@dataclass
class GroupStats:
    """Everything the pin rules need about one source group."""
    n_images: int = 0
    n_boxes: int = 0
    contrast_samples: list = field(default_factory=list)

    @property
    def density(self) -> float:
        """GT boxes per image -- the herd measure. Deployment sees one
        or two animals per frame."""
        return self.n_boxes / self.n_images if self.n_images else 0.0

    @property
    def contrast(self) -> float | None:
        """Mean per-image contrast over images that have boxes; None
        for background-only groups, where it is undefined."""
        if not self.contrast_samples:
            return None
        return float(np.mean(self.contrast_samples))


@dataclass(frozen=True)
class PinPolicy:
    """
    Thresholds for the two rules, plus explicit exemptions.

    density_threshold : float
        Pin when boxes/image >= this. Deployment sees one or two fawns
        per frame; 5.0 is already well beyond that.
    contrast_threshold : float
        Pin when contrast < this (0.0 = the inversion point).
    manual_exempt : tuple of group keys
        Never pinned, even if a rule matches. For groups that are
        known-difficult but whose difficulty is a stated property of
        the footage: a poor test result there is explainable, which is
        more informative than hiding them.
    """
    density_threshold: float = 5.0
    contrast_threshold: float = 0.0
    manual_exempt: tuple = ()

    @classmethod
    def from_config(cls, cfg: dict) -> "PinPolicy":
        """Build the policy from the `data.pin_policy` section of a config.

        Args:
            cfg (dict): The loaded config.

        Returns:
            PinPolicy: The policy; missing keys fall back to the defaults.
        """
        pin_cfg = (cfg.get("data") or {}).get("pin_policy") or {}
        return cls(
            density_threshold=float(pin_cfg.get("density_threshold", 5.0)),
            contrast_threshold=float(pin_cfg.get("contrast_threshold", 0.0)),
            manual_exempt=tuple(pin_cfg.get("manual_exempt") or ()),
        )

    def violates(self, stats: GroupStats) -> list[str]:
        """Reasons this group is unfit for val/test, ignoring exemption."""
        reasons = []
        if stats.n_boxes and stats.density >= self.density_threshold:
            reasons.append(f"density {stats.density:.2f}/frame")
        contrast = stats.contrast
        if contrast is not None and contrast < self.contrast_threshold:
            reasons.append(f"contrast {contrast:.1f}")
        return reasons


def compute_group_stats(groups: dict, labels_dir: Path,
                        policy: ClassPolicy) -> dict:
    """Measure density and contrast for every group. Only images that
    actually carry boxes are opened, since contrast is undefined
    without them and background frames are the majority of the rest."""
    stats = {}
    for key, image_paths in groups.items():
        entry = GroupStats(n_images=len(image_paths))
        for image_path in image_paths:
            boxes, _ = read_deer_boxes(labels_dir / (image_path.stem + ".txt"), policy)
            entry.n_boxes += len(boxes)
            if boxes:
                value = image_contrast(image_path, boxes)
                if value is not None:
                    entry.contrast_samples.append(value)
        stats[key] = entry
    return stats


def select_pinned(stats: dict, policy: PinPolicy) -> dict:
    """
    Return {group_key: reason} for every group the rules pin.

    Background-only groups have zero density and undefined contrast, so
    neither rule can ever match them.
    """
    pinned = {}
    for key, entry in stats.items():
        if key in policy.manual_exempt:
            continue
        reasons = policy.violates(entry)
        if reasons:
            pinned[key] = ", ".join(reasons)
    return pinned
