"""
tests/test_neighbor_cells_and_mosaic.py
---------------------------------------
Tests for the step-5 training-signal upgrades: neighbour-cell target
assignment (with the extended xy decode it requires) and the
scale-preserving crop-mosaic augmentation.
"""

import torch
import pytest

from data.mosaic import MosaicDataset
from models.backbone import DeerBackbone
from models.detector import DeerDetector, build_detector
from models.loss import DetectionLoss
from models.target_builder import build_targets


class TestNeighborCellAssignment:
    def test_plain_mode_assigns_one_cell(self):
        boxes = [torch.tensor([[0.53, 0.47, 0.02, 0.03]])]
        _, obj_mask, _ = build_targets(boxes, grid_size=16, neighbor_cells=False)
        assert obj_mask.sum().item() == 1

    def test_neighbor_mode_assigns_three_cells(self):
        # Centre at grid (8.48, 7.52) in a 16-grid: cell (8,7) plus the
        # left neighbour (offset < 0.5) and lower neighbour (offset >= 0.5).
        boxes = [torch.tensor([[0.53, 0.47, 0.02, 0.03]])]
        targets, obj_mask, noobj_mask = build_targets(
            boxes, grid_size=16, neighbor_cells=True)
        assert obj_mask.sum().item() == 3
        assert (~noobj_mask).sum().item() == 3

    def test_neighbor_offsets_in_extended_range(self):
        boxes = [torch.tensor([[0.53, 0.47, 0.02, 0.03]])]
        targets, obj_mask, _ = build_targets(boxes, grid_size=16, neighbor_cells=True)
        tx = targets[..., 0][obj_mask]
        ty = targets[..., 1][obj_mask]
        assert torch.all(tx > -0.5) and torch.all(tx < 1.5)
        assert torch.all(ty > -0.5) and torch.all(ty < 1.5)
        # At least one offset must be OUTSIDE plain sigmoid range.
        assert ((tx < 0) | (tx > 1) | (ty < 0) | (ty > 1)).any()

    def test_edge_cell_does_not_index_out_of_grid(self):
        boxes = [torch.tensor([[0.01, 0.01, 0.02, 0.03],
                               [0.99, 0.99, 0.02, 0.03]])]
        _, obj_mask, _ = build_targets(boxes, grid_size=16, neighbor_cells=True)
        assert obj_mask.sum().item() >= 2  # no crash, edge boxes assigned

    def test_extended_offsets_detector_range(self):
        backbone = DeerBackbone(3, base_channels=8, num_blocks=2)
        model = DeerDetector(backbone, num_anchors=3, extended_offsets=True)
        out = model(torch.randn(1, 3, 64, 64) * 5, apply_sigmoid=True)
        xy = out[..., 0:2]
        assert xy.min() >= -0.5 and xy.max() <= 1.5

    def test_extended_loss_zero_for_perfect_neighbor_prediction(self):
        """A neighbour-cell target (tx=1.2) must be reachable: with the
        extended mapping, logit(0.85) predicts exactly 1.2."""
        B, A, G = 1, 3, 8
        preds = torch.zeros(B, A, G, G, 5)
        targets = torch.zeros(B, A, G, G, 5)
        obj_mask = torch.zeros(B, A, G, G, dtype=torch.bool)
        noobj_mask = torch.ones(B, A, G, G, dtype=torch.bool)

        obj_mask[0, 0, 4, 4] = True
        noobj_mask[0, 0, 4, 4] = False
        targets[0, 0, 4, 4] = torch.tensor([1.2, -0.3, 0.0, 0.0, 1.0])
        # 2*sigmoid(p)-0.5 = t  =>  p = logit((t+0.5)/2)
        p_x = torch.logit(torch.tensor((1.2 + 0.5) / 2)).item()
        p_y = torch.logit(torch.tensor((-0.3 + 0.5) / 2)).item()
        preds[0, 0, 4, 4] = torch.tensor([p_x, p_y, 0.0, 0.0, 0.0])

        _, comps = DetectionLoss(xy_extended=True)(preds, targets, obj_mask, noobj_mask)
        assert comps["coord_loss"] == pytest.approx(0.0, abs=1e-6)

    def test_build_detector_wires_flag(self):
        cfg = {"backbone_blocks": 2, "base_channels": 8, "num_anchors": 3,
               "neighbor_cells": True}
        assert build_detector(cfg).extended_offsets is True


class TestHeadChannels:
    def test_smaller_head_reduces_params(self):
        cfg = {"backbone_blocks": 2, "base_channels": 8, "num_anchors": 3}
        big = build_detector({**cfg, "head_channels": 256})
        small = build_detector({**cfg, "head_channels": 64})
        n = lambda m: sum(p.numel() for p in m.parameters())
        assert n(small) < n(big)
        out = small(torch.randn(1, 3, 64, 64))
        assert out.shape == (1, 3, 16, 16, 5)


class _FakeDataset:
    """Deterministic base dataset: grey image with one centred box."""
    def __init__(self, n=8, size=64):
        self.n, self.size = n, size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = torch.full((3, self.size, self.size), 0.5)
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
        return {"image": img, "boxes": boxes, "path": f"fake_{idx}.jpg"}


class TestMosaicDataset:
    def test_prob_zero_returns_original(self):
        base = _FakeDataset()
        ds = MosaicDataset(base, prob=0.0)
        sample = ds[0]
        assert torch.equal(sample["image"], base[0]["image"])
        assert torch.equal(sample["boxes"], base[0]["boxes"])

    def test_mosaic_shapes_and_box_ranges(self):
        torch.manual_seed(0)
        import random as _random
        _random.seed(0)
        ds = MosaicDataset(_FakeDataset(size=64), prob=1.0)
        sample = ds[0]
        assert sample["image"].shape == (3, 64, 64)
        b = sample["boxes"]
        assert b.ndim == 2 and b.shape[1] == 4
        assert b.shape[0] >= 1, "deer-biased crops should retain some boxes"
        assert torch.all(b >= 0.0) and torch.all(b <= 1.0)
        # Crop-mosaic preserves scale: boxes are NOT halved. The source
        # box is 0.2 wide; any kept (possibly clipped) box stays well
        # above the 0.1 a resize-mosaic would produce at best.
        assert b[:, 2].max() > 0.1

    def test_len_passthrough(self):
        assert len(MosaicDataset(_FakeDataset(n=5), prob=1.0)) == 5
