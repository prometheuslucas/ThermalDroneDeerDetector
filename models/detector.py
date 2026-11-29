"""
models/detector.py
------------------
Single Responsibility: turn a feature map from the backbone into
bounding box predictions + confidence scores.
"""

import torch
import torch.nn as nn

from models.backbone import Backbone, DeerBackbone


class DetectionHead(nn.Module):
    """
    Single-scale detection head.

    Parameter order: backbone (data dependency), num_anchors (count).
    """

    def __init__(self, backbone: Backbone, num_anchors: int = 3,
                 head_channels: int = 256):
        super().__init__()
        self.num_anchors = num_anchors
        self.output_size = num_anchors * 5

        in_ch = backbone.out_channels
        ch = head_channels

        self.head = nn.Sequential(
            nn.Conv2d(in_ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, self.output_size, kernel_size=1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """Predict raw box values for every anchor in every grid cell.

        Args:
            feature_map (torch.Tensor): Backbone output of shape (B, C, G, G).

        Returns:
            torch.Tensor: Raw predictions of shape (B, A, G, G, 5) with
            (tx, ty, tw, th, confidence logit) per anchor and cell.
        """
        B, C, G_h, G_w = feature_map.shape
        out = self.head(feature_map)
        out = out.view(B, self.num_anchors, 5, G_h, G_w)
        out = out.permute(0, 1, 3, 4, 2).contiguous()
        return out


class DeerDetector(nn.Module):
    """
    Full model: backbone + detection head.

    extended_offsets : bool
        Decode xy cell offsets as 2*sigmoid - 0.5 (range -0.5..1.5)
        instead of plain sigmoid (0..1). Required when training with
        neighbour-cell assignment, whose targets fall outside [0, 1].
        Must match how the checkpoint was trained -- the Trainer stores
        the flag in every checkpoint for this reason.
    """

    def __init__(self, backbone: Backbone, num_anchors: int = 3,
                 head_channels: int = 256, extended_offsets: bool = False):
        super().__init__()
        self.backbone = backbone
        self.head = DetectionHead(backbone, num_anchors, head_channels)
        self.extended_offsets = extended_offsets

    def forward(self, x: torch.Tensor, apply_sigmoid: bool = False) -> torch.Tensor:
        """Run backbone and head.

        Args:
            x (torch.Tensor): Images of shape (B, 3, H, W).
            apply_sigmoid (bool): Map the xy offsets and the confidence to
                their decoded ranges (for inference); training uses the raw
                values because the loss applies its own sigmoid.

        Returns:
            torch.Tensor: Predictions of shape (B, A, G, G, 5).
        """
        features = self.backbone(x)
        predictions = self.head(features)

        if apply_sigmoid:
            xy = torch.sigmoid(predictions[..., 0:2])
            predictions[..., 0:2] = xy * 2.0 - 0.5 if self.extended_offsets else xy
            predictions[..., 4] = torch.sigmoid(predictions[..., 4])

        return predictions


def build_detector(model_cfg: dict) -> DeerDetector:
    """
    Construct the full model from the `model:` section of config.yaml.

    Single construction point shared by prepare_and_train.py and
    evaluate.py, so architecture toggles added to the config apply to
    both training and checkpoint loading without touching either
    script. Toggles absent from the config default to off, which
    reproduces the original architecture exactly.
    """
    backbone = DeerBackbone(
        in_channels=3,
        base_channels=model_cfg["base_channels"],
        num_blocks=model_cfg["backbone_blocks"],
        use_dilation=model_cfg.get("use_dilation", False),
        use_residual=model_cfg.get("use_residual", False),
        use_se_blocks=model_cfg.get("use_se_blocks", False),
        dropout_p=model_cfg.get("dropout_p", 0.0),
    )
    return DeerDetector(
        backbone,
        num_anchors=model_cfg["num_anchors"],
        head_channels=model_cfg.get("head_channels", 256),
        extended_offsets=model_cfg.get("neighbor_cells", False),
    )
