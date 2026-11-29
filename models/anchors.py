"""
models/anchors.py
-----------------
Single Responsibility: derive anchor box sizes from training labels.

IoU-based k-means (Redmon & Farhadi 2017, YOLO9000), computed from the
TRAIN split only -- fitting anchors on the whole dataset (as the old
notebook workflow did) leaks test-set box statistics into a training
hyperparameter. The computed anchors are stored inside every
checkpoint by the Trainer, so evaluation always decodes with the
anchors the model was actually trained against.
"""

from pathlib import Path

import numpy as np
import torch

from models.target_builder import DEFAULT_ANCHORS


def _iou_distance(box: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    inter_w = np.minimum(box[0], clusters[:, 0])
    inter_h = np.minimum(box[1], clusters[:, 1])
    inter = inter_w * inter_h
    union = box[0] * box[1] + clusters[:, 0] * clusters[:, 1] - inter
    return 1.0 - inter / (union + 1e-6)


def load_label_sizes(labels_dir: str | Path) -> np.ndarray:
    """Collect (w, h) of every box in a YOLO-format labels folder."""
    sizes = []
    for txt in sorted(Path(labels_dir).glob("*.txt")):
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                try:
                    sizes.append((float(parts[3]), float(parts[4])))
                except ValueError:
                    continue
    return np.array(sizes, dtype=np.float64)


def compute_anchors_from_labels(
    labels_dir: str | Path,
    num_anchors: int = 3,
    seed: int = 42,
    max_iterations: int = 300,
) -> torch.Tensor:
    """
    K-means (IoU distance, median update) over the box sizes found in
    labels_dir. Returns (num_anchors, 2) float32, sorted by area.

    Falls back to DEFAULT_ANCHORS with a warning when there are too few
    boxes to cluster -- a broken labels path should not abort training,
    but it must be visible in the console.
    """
    wh = load_label_sizes(labels_dir)
    if len(wh) < num_anchors * 10:
        print(f"WARNING: only {len(wh)} boxes found in {labels_dir} -- "
              f"too few for stable k-means, falling back to DEFAULT_ANCHORS.")
        return DEFAULT_ANCHORS.clone()

    # k-means++-style init: spread the initial clusters out in IoU
    # space instead of sampling all k at random. Random init can drop
    # two seeds inside one size cluster and converge to a local optimum
    # that merges two true clusters into one anchor.
    rng = np.random.RandomState(seed)
    chosen = [wh[rng.randint(len(wh))]]
    while len(chosen) < num_anchors:
        min_dist = np.min(np.stack([_iou_distance(c, wh) for c in chosen]), axis=0)
        chosen.append(wh[int(np.argmax(min_dist))])
    clusters = np.array(chosen)
    prev_labels = np.zeros(len(wh), dtype=int)

    for _ in range(max_iterations):
        dists = np.stack([_iou_distance(box, clusters) for box in wh])
        labels = dists.argmin(axis=1)
        if (labels == prev_labels).all():
            break
        prev_labels = labels
        for c in range(num_anchors):
            assigned = wh[labels == c]
            if len(assigned) > 0:
                clusters[c] = np.median(assigned, axis=0)

    clusters = clusters[np.argsort(clusters[:, 0] * clusters[:, 1])]
    avg_iou = float(np.mean([1 - _iou_distance(b, clusters).min() for b in wh]))
    print(f"Auto-anchors from {len(wh)} train boxes "
          f"(avg IoU with best anchor: {avg_iou:.3f}):")
    for w, h in clusters:
        print(f"  [{w:.4f}, {h:.4f}]")
    return torch.tensor(clusters, dtype=torch.float32)
