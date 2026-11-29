"""
tests/test_architecture_improvements.py
---------------------------------------
Tests for the config-toggled architecture and loss improvements:
dilated convs, residual shortcuts, SE attention, Dropout2d in the
backbone; Focal Loss and GIoU loss in DetectionLoss; and the
build_detector factory that wires config flags into the model.
"""

import torch
import torch.nn as nn
import pytest

from models.backbone import DeerBackbone, ConvBlock, SqueezeExcitation
from models.detector import DeerDetector, build_detector
from models.loss import DetectionLoss
from models.target_builder import DEFAULT_ANCHORS


ALL_FLAGS = dict(use_dilation=True, use_residual=True,
                 use_se_blocks=True, dropout_p=0.1)


class TestSqueezeExcitation:
    def test_preserves_shape(self):
        se = SqueezeExcitation(channels=64)
        x = torch.randn(2, 64, 13, 13)
        assert se(x).shape == x.shape

    def test_output_is_gated_input(self):
        """SE only rescales channels: |out| <= |in| elementwise (gate in [0,1])."""
        se = SqueezeExcitation(channels=16)
        x = torch.randn(1, 16, 8, 8)
        assert (se(x).abs() <= x.abs() + 1e-6).all()


class TestConvBlockOptions:
    def test_default_matches_original_structure(self):
        """With no flags, the block is plain conv/bn/act/pool (no extras)."""
        block = ConvBlock(3, 16)
        assert block.shortcut is None
        assert block.se is None
        assert block.dropout is None

    def test_dilated_block_preserves_spatial_size(self):
        for dilation in (1, 2, 4):
            block = ConvBlock(16, 32, dilation=dilation)
            out = block(torch.randn(1, 16, 64, 64))
            assert out.shape == (1, 32, 32, 32), f"dilation={dilation}"

    def test_residual_projection_when_channels_change(self):
        block = ConvBlock(16, 32, use_residual=True)
        assert isinstance(block.shortcut, nn.Sequential)
        assert block(torch.randn(1, 16, 32, 32)).shape == (1, 32, 16, 16)

    def test_residual_identity_when_channels_match(self):
        block = ConvBlock(32, 32, use_residual=True)
        assert isinstance(block.shortcut, nn.Identity)

    def test_all_options_together(self):
        block = ConvBlock(16, 32, dilation=2, use_residual=True,
                          use_se=True, dropout_p=0.1)
        assert block(torch.randn(2, 16, 64, 64)).shape == (2, 32, 32, 32)


class TestEnhancedBackbone:
    def test_same_grid_as_plain_backbone(self):
        """Dilation must grow the receptive field WITHOUT changing the
        52x52 grid that target_builder/trainer/evaluate all rely on."""
        plain = DeerBackbone(3, base_channels=8, num_blocks=3)
        enhanced = DeerBackbone(3, base_channels=8, num_blocks=3, **ALL_FLAGS)
        x = torch.randn(1, 3, 416, 416)
        assert enhanced(x).shape == plain(x).shape == (1, 32, 52, 52)

    def test_dilation_schedule(self):
        """Block 1 stays dense; blocks 2 and 3 get dilation 2 and 4."""
        backbone = DeerBackbone(3, base_channels=8, num_blocks=3, use_dilation=True)
        dilations = [block.conv.dilation[0] for block in backbone.blocks]
        assert dilations == [1, 2, 4]

    def test_dropout_skips_first_block(self):
        backbone = DeerBackbone(3, base_channels=8, num_blocks=3, dropout_p=0.1)
        assert backbone.blocks[0].dropout is None
        assert backbone.blocks[1].dropout is not None
        assert backbone.blocks[2].dropout is not None

    def test_dropout_inactive_in_eval_mode(self):
        backbone = DeerBackbone(3, base_channels=8, num_blocks=3, dropout_p=0.5)
        backbone.eval()
        x = torch.randn(1, 3, 64, 64)
        assert torch.equal(backbone(x), backbone(x))

    def test_gradients_flow_through_all_options(self):
        backbone = DeerBackbone(3, base_channels=8, num_blocks=3, **ALL_FLAGS)
        model = DeerDetector(backbone, num_anchors=3)
        model(torch.randn(2, 3, 64, 64)).sum().backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"

    def test_param_budget_for_jetson(self):
        """Full production config must stay under 2M parameters."""
        backbone = DeerBackbone(3, base_channels=32, num_blocks=3, **ALL_FLAGS)
        model = DeerDetector(backbone, num_anchors=3)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 2_000_000, f"{n_params:,} params exceeds Jetson budget"


class TestBuildDetectorFactory:
    BASE_CFG = {"backbone_blocks": 3, "base_channels": 8, "num_anchors": 3}

    def test_flags_absent_gives_original_architecture(self):
        model = build_detector(self.BASE_CFG)
        block = model.backbone.blocks[0]
        assert block.shortcut is None and block.se is None and block.dropout is None

    def test_flags_present_are_applied(self):
        cfg = {**self.BASE_CFG, **ALL_FLAGS}
        model = build_detector(cfg)
        assert model.backbone.blocks[2].conv.dilation == (4, 4)
        assert model.backbone.blocks[2].se is not None
        assert model.backbone.blocks[2].shortcut is not None
        assert model.backbone.blocks[2].dropout is not None

    def test_factory_output_shape(self):
        model = build_detector({**self.BASE_CFG, **ALL_FLAGS})
        out = model(torch.randn(2, 3, 64, 64))
        assert out.shape == (2, 3, 8, 8, 5)


def _make_loss_inputs(B=2, A=3, G=13, seed=0):
    torch.manual_seed(seed)
    preds = torch.randn(B, A, G, G, 5) * 0.1
    targets = torch.zeros(B, A, G, G, 5)
    obj_mask = torch.zeros(B, A, G, G, dtype=torch.bool)
    noobj_mask = torch.ones(B, A, G, G, dtype=torch.bool)
    for b in range(B):
        obj_mask[b, 0, G // 2, G // 2] = True
        noobj_mask[b, 0, G // 2, G // 2] = False
        targets[b, 0, G // 2, G // 2] = torch.tensor([0.5, 0.5, 0.0, 0.0, 1.0])
    return preds, targets, obj_mask, noobj_mask


class TestFocalLoss:
    def test_downweights_easy_backgrounds(self):
        """Confidently-correct background cells (large negative logits)
        should cost far less under focal loss than under plain BCE."""
        preds, targets, obj_mask, noobj_mask = _make_loss_inputs()
        preds[..., 4] = -6.0  # easy negatives everywhere
        preds[obj_mask] = torch.tensor([0.0, 0.0, 0.0, 0.0, 6.0])  # easy positive

        bce_loss = DetectionLoss(use_focal_loss=False)
        focal_loss = DetectionLoss(use_focal_loss=True)

        _, bce_c = bce_loss(preds, targets, obj_mask, noobj_mask)
        _, focal_c = focal_loss(preds, targets, obj_mask, noobj_mask)
        assert focal_c["noobj_loss"] < 0.1 * bce_c["noobj_loss"]

    def test_gamma_zero_alpha_half_is_half_bce(self):
        """gamma=0 removes focusing; alpha=0.5 halves both classes."""
        inputs = _make_loss_inputs()
        _, bce_c = DetectionLoss(use_focal_loss=False)(*inputs)
        _, focal_c = DetectionLoss(
            use_focal_loss=True, focal_alpha=0.5, focal_gamma=0.0
        )(*inputs)
        assert focal_c["noobj_loss"] == pytest.approx(0.5 * bce_c["noobj_loss"], rel=1e-5)
        assert focal_c["obj_loss"] == pytest.approx(0.5 * bce_c["obj_loss"], rel=1e-5)

    def test_scale_invariance_preserved_with_focal(self):
        """The per-cell normalisation must survive the focal swap."""
        loss_fn = DetectionLoss(use_focal_loss=True)
        small, _ = loss_fn(*_make_loss_inputs(G=13))
        large, _ = loss_fn(*_make_loss_inputs(G=52))
        assert 0.3 < large.item() / small.item() < 3.0

    def test_differentiable(self):
        preds, targets, obj_mask, noobj_mask = _make_loss_inputs()
        preds.requires_grad_(True)
        total, _ = DetectionLoss(use_focal_loss=True)(preds, targets, obj_mask, noobj_mask)
        total.backward()
        assert preds.grad is not None


class TestGIoULoss:
    def _giou_loss(self):
        return DetectionLoss(use_giou_loss=True, anchors=DEFAULT_ANCHORS)

    def test_requires_anchors(self):
        with pytest.raises(ValueError):
            DetectionLoss(use_giou_loss=True, anchors=None)

    def test_perfect_prediction_gives_zero_coord_loss(self):
        preds, targets, obj_mask, noobj_mask = _make_loss_inputs()
        # logit(0.5) = 0 reproduces the 0.5 cell-centre target; tw=th=0
        # matches the target's log-ratio of 0 (box exactly anchor-sized).
        preds[obj_mask] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0])
        _, components = self._giou_loss()(preds, targets, obj_mask, noobj_mask)
        assert components["coord_loss"] == pytest.approx(0.0, abs=1e-5)

    def test_worse_boxes_cost_more(self):
        preds, targets, obj_mask, noobj_mask = _make_loss_inputs()
        near = preds.clone()
        near[obj_mask] = torch.tensor([0.2, 0.2, 0.0, 0.0, 0.0])
        far = preds.clone()
        far[obj_mask] = torch.tensor([4.0, 4.0, 0.0, 0.0, 0.0])
        loss_fn = self._giou_loss()
        _, near_c = loss_fn(near, targets, obj_mask, noobj_mask)
        _, far_c = loss_fn(far, targets, obj_mask, noobj_mask)
        assert far_c["coord_loss"] > near_c["coord_loss"]

    def test_background_only_batch(self):
        B, A, G = 2, 3, 13
        preds = torch.randn(B, A, G, G, 5)
        targets = torch.zeros(B, A, G, G, 5)
        obj_mask = torch.zeros(B, A, G, G, dtype=torch.bool)
        noobj_mask = torch.ones(B, A, G, G, dtype=torch.bool)
        total, components = self._giou_loss()(preds, targets, obj_mask, noobj_mask)
        assert torch.isfinite(total)
        assert components["coord_loss"] == 0.0

    def test_differentiable(self):
        preds, targets, obj_mask, noobj_mask = _make_loss_inputs()
        preds.requires_grad_(True)
        total, _ = self._giou_loss()(preds, targets, obj_mask, noobj_mask)
        total.backward()
        assert preds.grad is not None
