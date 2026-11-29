"""
tests/test_model.py
-------------------
Verify model output shapes and that the loss runs without errors.
"""

import torch
import pytest

from models.backbone import DeerBackbone, ConvBlock
from models.detector import DeerDetector
from models.loss import DetectionLoss
from models.target_builder import build_targets, DEFAULT_ANCHORS


@pytest.fixture
def small_model():
    backbone = DeerBackbone(in_channels=3, base_channels=8, num_blocks=2)
    return DeerDetector(backbone, num_anchors=3)


@pytest.fixture
def batch():
    return torch.randn(2, 3, 64, 64)


class TestConvBlock:
    def test_output_shape(self):
        block = ConvBlock(in_channels=3, out_channels=16)
        out = block(torch.randn(1, 3, 64, 64))
        assert out.shape == (1, 16, 32, 32)

    def test_channels_double(self):
        b1, b2 = ConvBlock(3, 16), ConvBlock(16, 32)
        out = b2(b1(torch.randn(1, 3, 64, 64)))
        assert out.shape == (1, 32, 16, 16)


class TestDeerBackbone:
    def test_out_channels_property(self):
        backbone = DeerBackbone(in_channels=3, base_channels=16, num_blocks=3)
        assert backbone.out_channels == 16 * (2 ** 2)

    def test_spatial_downscale(self):
        backbone = DeerBackbone(in_channels=3, base_channels=8, num_blocks=3)
        out = backbone(torch.randn(1, 3, 416, 416))
        assert out.shape[2] == 416 // 8 and out.shape[3] == 416 // 8

    def test_batch_dimension_preserved(self):
        backbone = DeerBackbone(in_channels=3, base_channels=8, num_blocks=2)
        assert backbone(torch.randn(4, 3, 64, 64)).shape[0] == 4


class TestDeerDetector:
    def test_output_shape(self, small_model, batch):
        out = small_model(batch)
        G = 64 // (2 ** 2)
        assert out.shape == (batch.shape[0], 3, G, G, 5)

    def test_sigmoid_mode(self, small_model, batch):
        out = small_model(batch, apply_sigmoid=True)
        assert out[..., 0:2].min() >= 0.0 and out[..., 0:2].max() <= 1.0
        assert out[..., 4].min() >= 0.0 and out[..., 4].max() <= 1.0

    def test_no_nan_in_output(self, small_model, batch):
        assert not torch.isnan(small_model(batch)).any()

    def test_gradients_flow(self, small_model, batch):
        loss = small_model(batch).sum()
        loss.backward()
        for name, param in small_model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


class TestDetectionLoss:
    def _make_inputs(self, B=2, A=3, G=16):
        preds   = torch.randn(B, A, G, G, 5)
        targets = torch.randn(B, A, G, G, 5)
        obj_mask   = torch.zeros(B, A, G, G, dtype=torch.bool)
        noobj_mask = torch.ones(B, A, G, G, dtype=torch.bool)
        for b in range(B):
            obj_mask[b, 0, G//2, G//2] = True
            noobj_mask[b, 0, G//2, G//2] = False
        targets[..., 4] = 0.0
        # NOTE: targets[b, obj_mask[b], 4] = 1.0 mixes an integer index,
        # a multi-dim boolean mask, and another integer index in one
        # expression. That combined advanced+basic indexing pattern is
        # exactly what PyTorch's own docs flag as version-sensitive --
        # it worked on some installs and raised IndexError on others.
        # targets[..., 4] is basic indexing (a VIEW, not a copy, since
        # it's a plain int index on a trailing dim), so masking that
        # view with the full-shape boolean mask is unambiguous and
        # writes through to the original tensor correctly everywhere.
        targets[..., 4][obj_mask] = 1.0
        return preds, targets, obj_mask, noobj_mask

    def test_loss_is_scalar(self):
        loss_fn = DetectionLoss()
        total, _ = loss_fn(*self._make_inputs())
        assert total.shape == ()

    def test_loss_is_positive(self):
        loss_fn = DetectionLoss()
        total, _ = loss_fn(*self._make_inputs())
        assert total.item() > 0.0

    def test_loss_components_present(self):
        loss_fn = DetectionLoss()
        _, components = loss_fn(*self._make_inputs())
        assert "coord_loss" in components and "obj_loss" in components and "noobj_loss" in components

    def test_loss_is_differentiable(self):
        loss_fn = DetectionLoss()
        preds, targets, obj_mask, noobj_mask = self._make_inputs()
        preds = preds.requires_grad_(True)
        total, _ = loss_fn(preds, targets, obj_mask, noobj_mask)
        total.backward()
        assert preds.grad is not None


class TestBuildTargets:
    def test_obj_mask_set_for_box(self):
        boxes_batch = [torch.tensor([[0.5, 0.5, 0.02, 0.03]])]
        _, obj_mask, _ = build_targets(boxes_batch, grid_size=16)
        assert obj_mask.sum().item() == 1

    def test_background_batch(self):
        boxes_batch = [torch.zeros((0, 4))]
        _, obj_mask, noobj_mask = build_targets(boxes_batch, grid_size=16)
        assert obj_mask.sum().item() == 0
        assert noobj_mask.all()

    def test_output_shapes(self):
        B, A, G = 3, 3, 16
        boxes_batch = [torch.tensor([[0.3, 0.4, 0.02, 0.03]]) for _ in range(B)]
        targets, obj_mask, noobj_mask = build_targets(boxes_batch, grid_size=G, anchors=DEFAULT_ANCHORS)
        assert targets.shape == (B, A, G, G, 5)
        assert obj_mask.shape == (B, A, G, G)
        assert noobj_mask.shape == (B, A, G, G)
