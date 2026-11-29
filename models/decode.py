"""
models/decode.py
-----------------
Single Responsibility: convert raw grid predictions into boxes/scores.

Fully vectorised — no Python loops over grid cells. Previously this
used three nested Python loops (anchor × gy × gx), which was fine
when few cells exceeded the confidence threshold but became the
dominant slowdown once the loss fix caused the model to fire on many
cells simultaneously (observed as val-metrics taking 5+ minutes per
evaluation pass). The vectorised version runs in milliseconds
regardless of how many cells are active.
"""

import numpy as np
import torch


def decode_predictions(
    raw: torch.Tensor,
    grid_size: int,
    anchors: torch.Tensor,
    conf_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert raw model output for ONE image into boxes and scores.

    Args:
        raw (torch.Tensor): Model output of shape (A, G, G, 5) with the
            sigmoid already applied to channels 0:2 (centre offsets) and 4
            (confidence). Call DeerDetector.forward(x, apply_sigmoid=True)
            upstream.
        grid_size (int): G — spatial grid size (must match raw.shape[1]).
        anchors (torch.Tensor): Shape (A, 2). Anchor (width, height) priors, normalised [0, 1].
        conf_threshold (float): Cells with confidence below this are discarded before any
            further computation, keeping NMS fast.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: boxes of shape (K, 4), float32,
            [x1, y1, x2, y2] normalised, and scores of shape (K,), float32.
    """
    G = grid_size
    A = anchors.shape[0]

    # ── All maths happen on numpy for speed (no GPU round-trips) ─────
    raw_np = raw.cpu().numpy()               # (A, G, G, 5)
    anc_np = anchors.cpu().numpy()           # (A, 2)

    # Build cell-index grids once — shape (G, G)
    gx_grid, gy_grid = np.meshgrid(np.arange(G), np.arange(G))   # (G, G)

    all_boxes  = []
    all_scores = []

    for a in range(A):
        conf = raw_np[a, :, :, 4]                      # (G, G)
        mask = conf >= conf_threshold                   # (G, G) bool

        if not mask.any():
            continue

        tx = raw_np[a, :, :, 0][mask]                  # (K,)
        ty = raw_np[a, :, :, 1][mask]
        tw = raw_np[a, :, :, 2][mask]
        th = raw_np[a, :, :, 3][mask]
        scores = conf[mask]

        gx = gx_grid[mask].astype(np.float32)
        gy = gy_grid[mask].astype(np.float32)

        cx = (gx + tx) / G
        cy = (gy + ty) / G
        bw = np.exp(np.clip(tw, -4.0, 4.0)) * anc_np[a, 0]
        bh = np.exp(np.clip(th, -4.0, 4.0)) * anc_np[a, 1]

        x1 = np.clip(cx - bw / 2, 0.0, 1.0)
        y1 = np.clip(cy - bh / 2, 0.0, 1.0)
        x2 = np.clip(cx + bw / 2, 0.0, 1.0)
        y2 = np.clip(cy + bh / 2, 0.0, 1.0)

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))   # (K, 4)
        all_scores.append(scores)

    if not all_boxes:
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros(0, dtype=torch.float32)

    boxes  = torch.from_numpy(np.concatenate(all_boxes,  axis=0).astype(np.float32))
    scores = torch.from_numpy(np.concatenate(all_scores, axis=0).astype(np.float32))

    return boxes, scores
