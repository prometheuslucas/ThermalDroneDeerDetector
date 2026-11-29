"""
models/target_builder.py
------------------------
Single Responsibility: convert a batch of raw YOLO bounding boxes
into fixed-size tensors the loss function can use.
"""

import torch
import numpy as np


# Anchors derived from EDA (median box: 0.017 x 0.029).
# Redmon & Farhadi (2017) "YOLO9000" -- derive anchors via k-means on the
# training set rather than hand-picking them; see notebooks/02_anchor_kmeans.ipynb.
DEFAULT_ANCHORS = torch.tensor([
    [0.0094, 0.0172],
    [0.0332, 0.0361],
    [0.0469, 0.0547],
], dtype=torch.float32)

def build_targets(
    boxes_batch: list[torch.Tensor],
    grid_size: int,
    anchors: torch.Tensor = DEFAULT_ANCHORS,
    neighbor_cells: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build training targets for one batch.

    Args:
        boxes_batch (list[torch.Tensor]): One (N_i, 4) tensor of
            [cx, cy, w, h] per image.
        grid_size (int): Spatial grid size G.
        anchors (torch.Tensor): Anchor priors of shape (A, 2).
        neighbor_cells (bool): YOLOv4/v5-style assignment: besides the cell containing the box
            centre, also assign the horizontally- and vertically-nearest
            neighbour cells (up to 3 cells per box instead of 1). Triples
            the positive samples per deer -- significant here, where
            positives are ~0.05% of grid cells. Neighbour offsets land in
            (-0.5, 0) or (1, 1.5), so xy must be decoded with the extended
            2*sigmoid - 0.5 mapping (model.neighbor_cells in config wires
            this through detector, loss, and trainer together).

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: targets of shape
            (B, A, G, G, 5), obj_mask of shape (B, A, G, G) (bool) and
            noobj_mask of shape (B, A, G, G) (bool).
    """
    B = len(boxes_batch)
    A = anchors.shape[0]
    G = grid_size

    targets    = torch.zeros(B, A, G, G, 5)
    obj_mask   = torch.zeros(B, A, G, G, dtype=torch.bool)
    noobj_mask = torch.ones(B, A, G, G,  dtype=torch.bool)

    for b, boxes in enumerate(boxes_batch):
        if boxes.shape[0] == 0:
            continue

        for box in boxes:
            cx, cy, bw, bh = box.tolist()

            fx, fy = cx * G, cy * G
            gx = min(int(fx), G - 1)
            gy = min(int(fy), G - 1)

            iou_scores = _anchor_iou(bw, bh, anchors)
            best_anchor = int(torch.argmax(iou_scores).item())

            cells = [(gx, gy)]
            if neighbor_cells:
                # Nearest neighbour on each axis: the left/right cell
                # when the centre sits in the left/right half of its
                # own cell; same logic vertically.
                gx2 = gx - 1 if (fx - gx) < 0.5 else gx + 1
                gy2 = gy - 1 if (fy - gy) < 0.5 else gy + 1
                if 0 <= gx2 < G:
                    cells.append((gx2, gy))
                if 0 <= gy2 < G:
                    cells.append((gx, gy2))

            anchor_w, anchor_h = anchors[best_anchor].tolist()
            tw = np.log(max(bw, 1e-6) / anchor_w)
            th = np.log(max(bh, 1e-6) / anchor_h)

            for cell_gx, cell_gy in cells:
                # First box wins a contested cell/anchor slot -- a
                # neighbour assignment never overwrites a primary one.
                if obj_mask[b, best_anchor, cell_gy, cell_gx]:
                    continue

                targets[b, best_anchor, cell_gy, cell_gx, 0] = fx - cell_gx
                targets[b, best_anchor, cell_gy, cell_gx, 1] = fy - cell_gy
                targets[b, best_anchor, cell_gy, cell_gx, 2] = tw
                targets[b, best_anchor, cell_gy, cell_gx, 3] = th
                targets[b, best_anchor, cell_gy, cell_gx, 4] = 1.0

                obj_mask[b, best_anchor, cell_gy, cell_gx]   = True
                noobj_mask[b, best_anchor, cell_gy, cell_gx] = False

    return targets, obj_mask, noobj_mask


def _anchor_iou(box_w: float, box_h: float, anchors: torch.Tensor) -> torch.Tensor:
    anchor_w = anchors[:, 0]
    anchor_h = anchors[:, 1]

    inter_w = torch.minimum(torch.tensor(box_w), anchor_w)
    inter_h = torch.minimum(torch.tensor(box_h), anchor_h)
    inter   = inter_w * inter_h

    box_area    = box_w * box_h
    anchor_area = anchor_w * anchor_h
    union = box_area + anchor_area - inter

    return inter / (union + 1e-6)
