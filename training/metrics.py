"""
training/metrics.py
-------------------
Single Responsibility: compute detection quality metrics.
Pure functions, easy to unit-test.
"""

from __future__ import annotations

import torch
import numpy as np


def compute_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """IoU between boxes in [x1, y1, x2, y2] corner format."""
    if box1.dim() == 1:
        box1 = box1.unsqueeze(0)
    if box2.dim() == 1:
        box2 = box2.unsqueeze(0)

    x1 = torch.max(box1[:, 0], box2[:, 0])
    y1 = torch.max(box1[:, 1], box2[:, 1])
    x2 = torch.min(box1[:, 2], box2[:, 2])
    y2 = torch.min(box1[:, 3], box2[:, 3])

    intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)

    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    union = area1 + area2 - intersection + 1e-6
    return intersection / union


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert YOLO [cx, cy, w, h] to corner format [x1, y1, x2, y2]."""
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    return torch.stack([x1, y1, x2, y2], dim=1)


def non_maximum_suppression(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.30,
    center_dist_threshold: float = 0.05,
) -> torch.Tensor:
    """
    Remove redundant detections of the same object.

    Two suppression criteria, either one triggers removal:
      1. IoU > iou_threshold  (standard NMS -- works for large objects)
      2. Center distance < center_dist_threshold  (handles sub-cell objects)

    Why criterion 2 is necessary
    -----------------------------
    Your deer are ~0.017 wide (normalised). Your 52x52 grid has cells
    0.019 wide. A deer that sits near a cell boundary will be detected
    by 2-4 adjacent cells simultaneously. The resulting boxes are
    slightly offset from each other and have IoU ≈ 0 because the boxes
    are smaller than the offset between cell centres. Standard NMS
    cannot merge them at any IoU threshold, so every duplicate
    detection counts as a false positive in evaluation.

    center_dist_threshold=0.05 covers ~2.6 grid cells at 52x52,
    merging all detections of the same deer regardless of how many
    adjacent cells fired on it.
    """
    if boxes.shape[0] == 0:
        return torch.tensor([], dtype=torch.long)

    order = scores.argsort(descending=True)
    keep  = []

    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)

        if order.numel() == 1:
            break

        rest = order[1:]

        iou  = compute_iou(boxes[i].unsqueeze(0), boxes[rest]).squeeze(0)
        dist = torch.sqrt((cx[rest] - cx[i]) ** 2 + (cy[rest] - cy[i]) ** 2)

        # Keep a box only if it is BOTH far enough AND non-overlapping
        mask  = (iou < iou_threshold) & (dist >= center_dist_threshold)
        order = rest[mask]

    return torch.tensor(keep, dtype=torch.long)


def compute_average_precision(
    pred_boxes:   list[torch.Tensor],
    pred_scores:  list[torch.Tensor],
    gt_boxes:     list[torch.Tensor],
    iou_threshold: float = 0.5,
) -> float:
    """Average Precision (AP) at a given IoU threshold."""
    all_scores = []
    all_tp     = []
    total_gt   = 0

    for preds, scores, gts in zip(pred_boxes, pred_scores, gt_boxes):
        total_gt += len(gts)
        if len(preds) == 0:
            continue

        matched_gt = set()
        order = scores.argsort(descending=True)

        for p_idx in order:
            p_box = preds[p_idx]
            best_iou, best_gt = 0.0, -1

            for g_idx, g_box in enumerate(gts):
                if g_idx in matched_gt:
                    continue
                iou = compute_iou(p_box, g_box).item()
                if iou > best_iou:
                    best_iou, best_gt = iou, g_idx

            is_tp = (best_iou >= iou_threshold) and (best_gt >= 0)
            if is_tp:
                matched_gt.add(best_gt)

            all_scores.append(scores[p_idx].item())
            all_tp.append(int(is_tp))

    if total_gt == 0 or len(all_tp) == 0:
        return 0.0

    order     = np.argsort(all_scores)[::-1]
    tp_sorted = np.array(all_tp)[order]

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(1 - tp_sorted)

    precision = tp_cum / (tp_cum + fp_cum + 1e-6)
    recall    = tp_cum / (total_gt + 1e-6)

    # np.trapz was renamed to np.trapezoid in NumPy 2.0 and removed in
    # later versions. Support both so this doesn't break depending on
    # which NumPy version is installed.
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid_fn(precision, recall))
