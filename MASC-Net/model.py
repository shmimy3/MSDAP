"""MASC-Net: attention-enhanced one-dimensional spectral preprocessing network.

This file implements the MASC-Net architecture described in the MSDAP
manuscript (Methods, "MSDAP Architecture" / Figure S5):

* symmetric one-dimensional encoder-decoder;
* **four** downsampling stages and **four** upsampling stages;
* each encoder stage consists of convolutional normalization layers, a
  residual block with CBAM channel + spatial attention, a multi-scale feature
  extraction module built from parallel 1x1, 3x3 and 5x5 convolutions, and
  max pooling;
* each decoder stage uses a transposed convolution to restore resolution and
  fuses the corresponding encoder feature map through an **additive** skip
  connection.  The first three stages use the pooled outputs of the matching
  encoder stages; the fourth adds the full-resolution, pre-pool feature map
  of the first encoder stage, so every upsampling stage has a skip;
* a final 1x1 convolution maps the decoder features to one output channel.

MASC-Net is trained end-to-end as a single preprocessing network:

    raw spectrum [B, 1, L]  ->  MASCNet  ->  denoised, baseline-corrected spectrum [B, 1, L]

The output is the directly predicted corrected spectrum; it is not a noise
residual and is not composed of two separately trained models.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


class ConvBNReLU1D(nn.Sequential):
    """Conv1d -> BatchNorm1d -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, padding: int) -> None:
        super().__init__(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )


class CBAM1D(nn.Module):
    """Convolutional Block Attention Module for one-dimensional feature maps.

    Channel attention:
        M_c(x) = sigmoid(MLP(AvgPool(x)) + MLP(MaxPool(x)))
    where the two pooled descriptors share the same two-layer MLP.

    Spatial attention:
        M_s(x) = sigmoid(Conv1d_7(cat[mean_c(x), max_c(x)]))

    Both attention maps are applied multiplicatively to the input features.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels and reduction must be positive")
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )
        self.channel_sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_descriptor = self.avg_pool(x)
        max_descriptor = self.max_pool(x)
        channel_attention = self.channel_sigmoid(
            self.shared_mlp(avg_descriptor) + self.shared_mlp(max_descriptor)
        )
        x = x * channel_attention

        avg_features = torch.mean(x, dim=1, keepdim=True)
        max_features, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attention = self.spatial(torch.cat([avg_features, max_features], dim=1))
        return x * spatial_attention


class ResidualBlock1D(nn.Module):
    """Conv-BN-ReLU-Conv-BN residual block with identity shortcut."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)


class CBAMResidualBlock1D(nn.Module):
    """Residual block followed by CBAM channel and spatial attention."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.residual = ResidualBlock1D(channels)
        self.attention = CBAM1D(channels, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.residual(x))


class MultiScaleFeatureExtractor1D(nn.Module):
    """Multi-scale 1D spectral feature extraction.

    Three parallel branches are evaluated on the same input:
      1. a single 1x1 convolution;
      2. a single 3x3 convolution;
      3. a single 5x5 convolution.

    Every branch contains Conv1d-BatchNorm-ReLU layers and produces
    ``out_channels`` feature maps.  The three outputs are summed element-wise,
    combining local detail from small kernels with wider context from large
    kernels while preserving peak morphology.  This is the parallel multi-
    scale module described in the manuscript.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.branch_1x1 = ConvBNReLU1D(in_channels, out_channels, kernel_size=1, padding=0)
        self.branch_3x3 = ConvBNReLU1D(in_channels, out_channels, kernel_size=3, padding=1)
        self.branch_5x5 = ConvBNReLU1D(in_channels, out_channels, kernel_size=5, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch_1x1(x) + self.branch_3x3(x) + self.branch_5x5(x)


class EncoderStage1D(nn.Module):
    """One MASC-Net encoder stage.

    Input convolution normalization -> CBAM residual block -> multi-scale
    extraction -> convolution normalization -> MaxPool1d(2).

    With ``return_features=True`` the pre-pool feature map is returned as well,
    so that the decoder can use it for its additive skip connection.
    """

    def __init__(self, in_channels: int, out_channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.input_conv = ConvBNReLU1D(in_channels, out_channels, kernel_size=3, padding=1)
        self.attention = CBAMResidualBlock1D(out_channels, reduction=reduction)
        self.multi_scale = MultiScaleFeatureExtractor1D(out_channels, out_channels)
        self.output_conv = ConvBNReLU1D(out_channels, out_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.input_conv(x)
        x = self.attention(x)
        x = self.multi_scale(x)
        features = self.output_conv(x)
        pooled = self.pool(features)
        if return_features:
            return pooled, features
        return pooled


class DecoderStage1D(nn.Module):
    """One MASC-Net decoder stage: transposed convolution + additive fusion.

    The 1x1 convolution first projects the deeper feature map to
    ``out_channels``.  A stride-2 transposed convolution then doubles the
    spectral resolution, and the matching encoder feature map is added.
    A 3x3 convolution normalization layer refines the fused representation.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = ConvBNReLU1D(in_channels, out_channels, kernel_size=1, padding=0)
        self.upsample = nn.ConvTranspose1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
        )
        self.refine = ConvBNReLU1D(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.upsample(self.project(x))
        if skip is not None:
            x = x + skip
        return self.refine(x)


class MASCNet(nn.Module):
    """End-to-end attention-enhanced spectral preprocessing network.

    Args:
        in_channels: input channels (1 for a single spectrum).
        out_channels: output channels (1 for the corrected spectrum).
        base_channels: channel width of the first encoder stage.  The encoder
            widths are base_channels, 2x, 4x and 8x; the decoder progressively
            returns through 4x, 2x and base_channels, keeping base_channels
            for the full-resolution refinement stage.
        reduction: reduction ratio of the shared channel-attention MLP.

    Shape:
        Input  [B, in_channels, L]
        Output [B, out_channels, L]
        L must be divisible by 2**4 = 16 (8192 satisfies this).
    """

    _POOL_FACTOR = 2 ** 4

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 8,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1 or base_channels < 1 or reduction < 1:
            raise ValueError("channel counts and reduction must be positive")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.reduction = int(reduction)

        c1, c2, c4, c8 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        # Encoder: four downsampling stages.
        self.enc1 = EncoderStage1D(in_channels, c1, reduction)
        self.enc2 = EncoderStage1D(c1, c2, reduction)
        self.enc3 = EncoderStage1D(c2, c4, reduction)
        self.enc4 = EncoderStage1D(c4, c8, reduction)

        # Decoder: four upsampling stages with additive skip connections.
        self.dec3 = DecoderStage1D(c8, c4)
        self.dec2 = DecoderStage1D(c4, c2)
        self.dec1 = DecoderStage1D(c2, c1)
        self.dec0 = DecoderStage1D(c1, c1)

        # Final 1x1 convolution outputs the corrected spectrum directly.
        self.out_conv = nn.Conv1d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input [B, {self.in_channels}, L], got shape {tuple(x.shape)}"
            )
        if x.shape[-1] % self._POOL_FACTOR != 0:
            raise ValueError(
                f"Spectral length must be divisible by {self._POOL_FACTOR}, got {x.shape[-1]}"
            )

        # Keep the full-resolution encoder feature of stage 1 for the fourth
        # additive skip; the pooled outputs e1..e3 serve the other three.
        e1, full_res_features = self.enc1(x, return_features=True)  # [B, c1, L/2], [B, c1, L]
        e2 = self.enc2(e1)     # [B, c2, L/4]
        e3 = self.enc3(e2)     # [B, c4, L/8]
        e4 = self.enc4(e3)     # [B, c8, L/16]

        d3 = self.dec3(e4, e3)  # [B, c4, L/8]
        d2 = self.dec2(d3, e2)  # [B, c2, L/4]
        d1 = self.dec1(d2, e1)  # [B, c1, L/2]
        d0 = self.dec0(d1, full_res_features)  # [B, c1, L]
        return self.out_conv(d0)


__all__ = [
    "ConvBNReLU1D",
    "CBAM1D",
    "ResidualBlock1D",
    "CBAMResidualBlock1D",
    "MultiScaleFeatureExtractor1D",
    "EncoderStage1D",
    "DecoderStage1D",
    "MASCNet",
]
