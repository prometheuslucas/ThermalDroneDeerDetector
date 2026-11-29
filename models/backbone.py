"""
models/backbone.py
------------------
Single Responsibility: extract spatial features from an image.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Backbone(ABC, nn.Module):
    """Abstract backbone interface."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Turn an image batch into a feature map.

        Args:
            x (torch.Tensor): Images of shape (B, C, H, W).

        Returns:
            torch.Tensor: Features of shape (B, out_channels, H', W').
        """
        ...

    @property
    @abstractmethod
    def out_channels(self) -> int:
        """int: Number of channels of the feature map, for sizing the head."""
        ...


class SqueezeExcitation(nn.Module):
    """
    Channel attention (squeeze-and-excitation).

    Global average pool -> 1x1 conv bottleneck -> ReLU -> 1x1 conv ->
    sigmoid gate, multiplied channel-wise onto the feature map. Lets the
    network emphasise channels that respond to warm thermal blobs over
    ones that respond to terrain texture, at negligible parameter cost
    (a few hundred weights per block at these channel widths).
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        squeezed = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, squeezed, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeezed, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale every channel of the feature map by its learned gate.

        Args:
            x (torch.Tensor): Feature map of shape (B, C, H, W).

        Returns:
            torch.Tensor: The gated feature map, same shape.
        """
        return x * self.gate(x)


class ConvBlock(nn.Module):
    """
    Conv2D -> BatchNorm -> (+ residual shortcut) -> LeakyReLU ->
    (SE gate) -> (Dropout2d) -> MaxPool, halving spatial size.

    All extras default to off, in which case this is exactly the
    original Conv -> BN -> LeakyReLU -> MaxPool block.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        dilation (int): Spacing between the 3x3 kernel taps. dilation=2 makes the kernel
            cover a 5x5 area, dilation=4 a 9x9 area, growing the receptive
            field without extra downsampling. Padding is matched to dilation
            so the spatial size is unchanged, and the dilated conv sits
            before the MaxPool (avoids pooling over padding artefacts).
        use_residual (bool): Adds the block input to the conv output before the activation
            (pre-activation add, as in ResNet). Since in/out channel counts
            differ between blocks, the shortcut is a 1x1 conv + BN
            projection when needed, identity otherwise.
        use_se (bool): Appends a SqueezeExcitation gate after the activation.
        dropout_p (float): If > 0, applies Dropout2d (whole-channel dropout) before the
            pool. Channel dropout suits conv features better than
            element-wise dropout, which BatchNorm largely undoes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int = 1,
        use_residual: bool = False,
        use_se: bool = False,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        if not use_residual:
            self.shortcut = None
        elif in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.se = SqueezeExcitation(out_channels) if use_se else None
        self.dropout = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else None
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x (torch.Tensor): Input of shape (B, in_channels, H, W).

        Returns:
            torch.Tensor: Output of shape (B, out_channels, H/2, W/2).
        """
        out = self.bn(self.conv(x))
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        out = self.act(out)
        if self.se is not None:
            out = self.se(out)
        if self.dropout is not None:
            out = self.dropout(out)
        return self.pool(out)


class DeerBackbone(Backbone):
    """
    Custom CNN backbone built from stacked ConvBlocks. No pretrained weights.

    Parameter order: in_channels, base_channels (size), num_blocks (count),
    then architecture toggles (all off by default = original architecture).

    Args:
        in_channels (int): Number of input channels. 3 for RGB/thermal-as-RGB, 1 for greyscale.
        base_channels (int): Number of channels in the first conv block. Doubles each block.
        num_blocks (int): How many ConvBlocks to stack.
        use_dilation (bool): Dilate the 3x3 convs in blocks after the first (dilation 2, 4, ...
            doubling per block). This attacks the main precision bottleneck:
            with 3 plain blocks the network's receptive field is 38px while
            grid cells are 8px apart, so adjacent cells see ~79% identical
            input and the model cannot tell which cell a deer centre is in.
            Dilation grows the receptive field to ~66px at the same grid
            resolution, cutting adjacent-cell input overlap to ~56%.
        use_residual (bool): Identity/projection shortcuts within each block (better gradient
            flow and feature reuse).
        use_se_blocks (bool): SqueezeExcitation channel attention after each block's activation.
        dropout_p (float): Dropout2d probability applied inside blocks AFTER the first one.
            The first block is left alone: with ~600 training images the
            low-level edge/blob filters are not the overfitting risk, and
            dropping input-adjacent channels costs disproportionate signal.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 3,
        use_dilation: bool = False,
        use_residual: bool = False,
        use_se_blocks: bool = False,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self._out_channels = base_channels * (2 ** (num_blocks - 1))

        layers = []
        ch_in, ch_out = in_channels, base_channels
        for block_idx in range(num_blocks):
            first = block_idx == 0
            layers.append(ConvBlock(
                ch_in, ch_out,
                dilation=2 ** block_idx if (use_dilation and not first) else 1,
                use_residual=use_residual,
                use_se=use_se_blocks,
                dropout_p=0.0 if first else dropout_p,
            ))
            ch_in = ch_out
            ch_out = ch_out * 2

        self.blocks = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run all blocks.

        Args:
            x (torch.Tensor): Images of shape (B, in_channels, H, W).

        Returns:
            torch.Tensor: Features of shape (B, out_channels, H / 2^num_blocks,
            W / 2^num_blocks).
        """
        return self.blocks(x)

    @property
    def out_channels(self) -> int:
        """int: Channels of the last block, base_channels * 2^(num_blocks - 1)."""
        return self._out_channels
