"""
tests/test_loss_scale_invariance.py
-------------------------------------
Regression tests for two loss/evaluation bugs:
  1. Loss scaling with grid resolution (the 416->624px recall collapse)
  2. NMS failure on sub-cell-size objects (the 4447 FP at conf=0.9 bug)
"""

import torch

from models.loss import DetectionLoss


def _make_inputs(grid_size: int, batch_size: int = 2, num_anchors: int = 3):
    """
    Synthetic predictions/targets with exactly ONE object cell per
    image, regardless of grid_size -- mirroring the real situation
    where object count depends on how many deer are in an image, not
    on the chosen grid resolution.
    """
    B, A, G = batch_size, num_anchors, grid_size
    torch.manual_seed(0)

    preds   = torch.randn(B, A, G, G, 5) * 0.1  # small, consistent magnitude
    targets = torch.zeros(B, A, G, G, 5)

    obj_mask   = torch.zeros(B, A, G, G, dtype=torch.bool)
    noobj_mask = torch.ones(B, A, G, G, dtype=torch.bool)

    for b in range(B):
        gy, gx = G // 2, G // 2
        obj_mask[b, 0, gy, gx]   = True
        noobj_mask[b, 0, gy, gx] = False
        targets[b, 0, gy, gx, 4] = 1.0

    return preds, targets, obj_mask, noobj_mask


class TestLossScaleInvariance:

    def test_noobj_loss_does_not_scale_with_grid_size(self):
        """
        The core regression check: noobj_loss should be approximately
        the same whether the grid is 13x13 or 52x52, since it's an
        AVERAGE over background cells, not a sum. Before the fix, the
        52x52 grid's noobj_loss would be roughly (52/13)^2 = 16x
        larger than the 13x13 grid's -- this test would fail loudly
        on the old implementation.
        """
        loss_fn = DetectionLoss()

        small_inputs = _make_inputs(grid_size=13)
        large_inputs = _make_inputs(grid_size=52)

        _, small_components = loss_fn(*small_inputs)
        _, large_components = loss_fn(*large_inputs)

        small_noobj = small_components["noobj_loss"]
        large_noobj = large_components["noobj_loss"]

        # Same random scale of predictions at both resolutions, so the
        # per-cell average BCE loss should land in a similar range --
        # allow generous tolerance since this isn't testing for an
        # exact match, just "doesn't blow up with resolution".
        ratio = large_noobj / small_noobj
        assert 0.3 < ratio < 3.0, (
            f"noobj_loss scaled by {ratio:.2f}x between a 13x13 and "
            f"52x52 grid -- this suggests the loss is summing over "
            f"cell count again instead of averaging. "
            f"(13x13: {small_noobj:.4f}, 52x52: {large_noobj:.4f})"
        )

    def test_total_loss_does_not_scale_with_grid_size(self):
        """Same check, but on the combined scalar loss actually used for backprop."""
        loss_fn = DetectionLoss()

        small_total, _ = loss_fn(*_make_inputs(grid_size=13))
        large_total, _ = loss_fn(*_make_inputs(grid_size=52))

        ratio = large_total.item() / small_total.item()
        assert 0.3 < ratio < 3.0, (
            f"Total loss scaled by {ratio:.2f}x between a 13x13 and "
            f"52x52 grid -- larger grids will silently get a harsher "
            f"effective loss than smaller ones, biasing training "
            f"toward suppressing all detections at higher resolution."
        )

    def test_single_background_only_batch_does_not_divide_by_zero(self):
        """
        Edge case the count-based normalisation must handle: a batch
        where every image is pure background (zero deer at all).
        n_obj would be 0 without the max(..., 1) guard.
        """
        B, A, G = 2, 3, 13
        preds   = torch.randn(B, A, G, G, 5)
        targets = torch.zeros(B, A, G, G, 5)
        obj_mask   = torch.zeros(B, A, G, G, dtype=torch.bool)
        noobj_mask = torch.ones(B, A, G, G, dtype=torch.bool)

        loss_fn = DetectionLoss()
        total, components = loss_fn(preds, targets, obj_mask, noobj_mask)

        assert torch.isfinite(total)
        assert components["coord_loss"] == 0.0
        assert components["obj_loss"] == 0.0


class TestCenterDistanceNMS:
    """
    Regression tests for the sub-cell-size object NMS bug.

    Root cause: deer are ~0.017 wide (normalised). The 52x52 grid has
    cells 0.019 wide. Two adjacent cells both fire on the same deer;
    their boxes have centre-to-centre distance 0.019 but IoU=0.000,
    so IoU-based NMS at any threshold cannot merge them. Every
    duplicate counts as a false positive in evaluation -- this is
    what produced 4447 FP at conf=0.3 and 748 FP at conf=0.9 even
    with lambda_noobj=5.
    """

    def test_iou_nms_fails_on_sub_cell_boxes(self):
        """Confirm the old behaviour: adjacent-cell boxes have IoU=0."""
        from training.metrics import compute_iou

        deer_w, deer_h = 0.017, 0.029
        cell_size = 1.0 / 52

        # Two boxes offset by exactly one grid cell
        box1 = torch.tensor([[0.0, 0.0, deer_w, deer_h]])
        box2 = torch.tensor([[cell_size, 0.0, cell_size + deer_w, deer_h]])

        iou = compute_iou(box1, box2).item()
        assert iou < 0.01, (
            f"Expected near-zero IoU between adjacent-cell boxes of "
            f"size {deer_w}x{deer_h}, got {iou:.4f}"
        )

    def test_center_distance_nms_merges_adjacent_cell_boxes(self):
        """After the fix, adjacent-cell boxes of the same deer are merged."""
        from training.metrics import non_maximum_suppression

        deer_w, deer_h = 0.017, 0.029
        cell_size = 1.0 / 52

        # Higher-confidence box in one cell, lower-confidence in adjacent cell
        boxes = torch.tensor([
            [0.0,       0.0, deer_w,            deer_h],
            [cell_size, 0.0, cell_size + deer_w, deer_h],
        ])
        scores = torch.tensor([0.95, 0.85])

        kept = non_maximum_suppression(
            boxes, scores, iou_threshold=0.30, center_dist_threshold=0.05
        )
        assert len(kept) == 1, (
            f"Expected 1 box after center-distance NMS on two adjacent-cell "
            f"boxes, got {len(kept)}"
        )
        assert kept[0].item() == 0, "Should keep the higher-confidence box (index 0)"

    def test_center_distance_nms_keeps_distinct_deer(self):
        """Two deer far apart should both survive NMS."""
        from training.metrics import non_maximum_suppression

        boxes = torch.tensor([
            [0.1, 0.1, 0.12, 0.13],   # deer 1
            [0.8, 0.8, 0.82, 0.83],   # deer 2, far away
        ])
        scores = torch.tensor([0.9, 0.9])

        kept = non_maximum_suppression(
            boxes, scores, iou_threshold=0.30, center_dist_threshold=0.05
        )
        assert len(kept) == 2, "Two well-separated deer should both be kept"
