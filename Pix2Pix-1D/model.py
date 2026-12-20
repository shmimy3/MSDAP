"""Models for the Pix2Pix-1D spectral data-augmentation network.

This module implements the two trainable components described in the
manuscript:

* Pix2Pix1DGenerator: a dual-branch generator that combines
  - an ideal-spectrum U-Net branch (deterministic content condition), and
  - a Gaussian noise branch (stochastic degradation pattern),
  followed by element-wise fusion and three residual refinement blocks.
* PatchGANDiscriminator1D: a two-channel conditional PatchGAN that receives
  [ideal spectrum, candidate degraded spectrum] and returns a map of raw
  authenticity scores.

Important
---------
The discriminator deliberately has NO Sigmoid at its output.  The training
objective in ``losses.py`` is a least-squares GAN (LSGAN) loss, so its scores
should be unbounded real numbers.

All one-dimensional convolutions are applied along the spectral axis.
The default spectral length is 8192, for which the four-level UNet1D requires
the length to be divisible by 2**4 = 16 (8192 / 16 = 512 bottleneck positions).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU1D(nn.Sequential):
    """Conv1d(k=3) -> BatchNorm1d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )


class ResBlock1D(nn.Module):
    """One-dimensional residual block with BatchNorm.

    When the channel count changes, or when a non-unit stride is used,
    the shortcut is a 1x1 convolution followed by BatchNorm.

    Used by:
      * the noise branch and the generator fusion head;
      * the residual blocks of the PatchGAN discriminator.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        if stride < 1:
            raise ValueError("stride must be >= 1")

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class DoubleConv1D(nn.Module):
    """Two consecutive Conv1d(k=3,p=1) -> BatchNorm -> ReLU layers."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet1D(nn.Module):
    """Four-level one-dimensional U-Net (the ideal-spectrum branch).

    The manuscript specifies a symmetric encoder-decoder with four encoder
    dual-convolution modules (each followed by max pooling) and four decoder
    transposed-convolution stages with concatenative skip connections.

    Encoder channels:  input -> 4 -> 8 -> 16 -> 32
    Bottleneck:        32 -> 64
    Decoder channels:  64 -> 32 -> 16 -> 8 -> 4 -> out_channels

    Every encoder level is followed by MaxPool1d(2); every decoder level starts
    with a stride-2 transposed convolution and concatenates the matching
    encoder feature map before its double convolution.  Channel widths are
    implementation choices because the main text does not specify them.
    """

    _POOL_FACTOR = 2 ** 4  # four MaxPool1d(2) operations

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        super().__init__()
        # Encoder: four dual-convolution modules, each followed by max pooling.
        self.enc1 = DoubleConv1D(in_channels, 4)
        self.pool1 = nn.MaxPool1d(2)
        self.enc2 = DoubleConv1D(4, 8)
        self.pool2 = nn.MaxPool1d(2)
        self.enc3 = DoubleConv1D(8, 16)
        self.pool3 = nn.MaxPool1d(2)
        self.enc4 = DoubleConv1D(16, 32)
        self.pool4 = nn.MaxPool1d(2)

        # Bottleneck
        self.bottleneck = DoubleConv1D(32, 64)

        # Decoder: four transposed-convolution stages with U-Net skips.
        self.up1 = nn.ConvTranspose1d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv1D(64, 32)
        self.up2 = nn.ConvTranspose1d(32, 16, kernel_size=2, stride=2)
        self.dec2 = DoubleConv1D(32, 16)
        self.up3 = nn.ConvTranspose1d(16, 8, kernel_size=2, stride=2)
        self.dec3 = DoubleConv1D(16, 8)
        self.up4 = nn.ConvTranspose1d(8, 4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv1D(8, 4)

        self.out = nn.Conv1d(4, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input [B, C, L], got shape {tuple(x.shape)}")
        length = x.shape[-1]
        if length % self._POOL_FACTOR != 0:
            raise ValueError(
                f"Spectral length must be divisible by {self._POOL_FACTOR}, got {length}"
            )

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d1 = self.dec1(torch.cat([self.up1(b), e4], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), e2], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d3), e1], dim=1))
        return self.out(d4)


class NoiseBranch(nn.Module):
    """Map a random Gaussian vector z to a one-channel perturbation pattern.

    z [B, noise_dim]
      -> two fully connected layers (noise_dim -> fc_hidden -> hidden_channels * seq_len)
      -> reshape [B, hidden_channels, seq_len]
      -> three 1D residual blocks hidden_channels -> hidden_channels
      -> one 1D residual block hidden_channels -> 1
      -> [B, 1, seq_len]

    ``hidden_channels`` and ``fc_hidden`` are not specified by the manuscript.
    Their defaults (32 and 64) keep the model trainable at batch size 128 and
    spectral length 8192 on a 16 GB GPU.  The architecture is unchanged by
    changing these widths: it always contains fully connected layers followed
    by four residual blocks.
    """

    def __init__(
        self,
        noise_dim: int = 64,
        seq_len: int = 8192,
        hidden_channels: int = 32,
        fc_hidden: int = 64,
    ) -> None:
        super().__init__()
        if noise_dim < 1 or seq_len < 1 or hidden_channels < 1 or fc_hidden < 1:
            raise ValueError("noise_dim, seq_len, hidden_channels and fc_hidden must be positive")
        self.noise_dim = int(noise_dim)
        self.seq_len = int(seq_len)
        self.hidden_channels = int(hidden_channels)
        self.fc_hidden = int(fc_hidden)

        # Two fully connected layers, as specified in the manuscript.
        self.fc = nn.Sequential(
            nn.Linear(noise_dim, fc_hidden),
            nn.ReLU(),
            nn.Linear(fc_hidden, hidden_channels * seq_len),
            nn.ReLU(),
        )
        # Four one-dimensional residual blocks.
        self.res_blocks = nn.Sequential(
            ResBlock1D(hidden_channels, hidden_channels),
            ResBlock1D(hidden_channels, hidden_channels),
            ResBlock1D(hidden_channels, hidden_channels),
            ResBlock1D(hidden_channels, 1),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        if noise.ndim != 2 or noise.shape[1] != self.noise_dim:
            raise ValueError(
                f"Expected noise tensor [B, {self.noise_dim}], got {tuple(noise.shape)}"
            )
        batch = noise.shape[0]
        features = self.fc(noise).view(batch, self.hidden_channels, self.seq_len)
        return self.res_blocks(features)


class Pix2Pix1DGenerator(nn.Module):
    """Dual-branch generator G(x, z) for Pix2Pix-1D.

    Parameters
    ----------
    ideal_spectrum:
        Tensor x of shape [B, 1, L], the ideal spectrum (content condition).
    noise:
        Tensor z of shape [B, noise_dim], sampled from N(0, I).

    Returns
    -------
    Tensor of shape [B, 1, L], the simulated degraded spectrum.
    """

    def __init__(
        self,
        noise_dim: int = 64,
        seq_len: int = 8192,
        noise_channels: int = 32,
    ) -> None:
        super().__init__()
        self.noise_dim = int(noise_dim)
        self.seq_len = int(seq_len)
        self.noise_channels = int(noise_channels)

        self.noise_branch = NoiseBranch(noise_dim, seq_len, hidden_channels=noise_channels)
        self.ideal_branch = UNet1D(in_channels=1, out_channels=1)
        # Element-wise fusion followed by three residual refinement blocks.
        self.fusion = nn.Sequential(
            ResBlock1D(1, 64),
            ResBlock1D(64, 64),
            ResBlock1D(64, 1),
        )

    def forward(self, noise: torch.Tensor, ideal_spectrum: torch.Tensor) -> torch.Tensor:
        if ideal_spectrum.ndim != 3 or ideal_spectrum.shape[1] != 1:
            raise ValueError(
                f"Expected ideal spectrum [B, 1, L], got {tuple(ideal_spectrum.shape)}"
            )
        if ideal_spectrum.shape[-1] != self.seq_len:
            raise ValueError(
                f"This generator was built for length {self.seq_len}, "
                f"got {ideal_spectrum.shape[-1]}"
            )
        if ideal_spectrum.shape[0] != noise.shape[0]:
            raise ValueError("Batch size of noise and ideal spectrum must match")

        noise_features = self.noise_branch(noise)        # [B, 1, L]
        ideal_features = self.ideal_branch(ideal_spectrum)  # [B, 1, L]
        fused = noise_features + ideal_features
        return self.fusion(fused)                        # [B, 1, L]


class PatchGANDiscriminator1D(nn.Module):
    """Two-channel conditional PatchGAN discriminator D(x, y_candidate).

    Inputs
    ------
    ideal_spectrum : [B, 1, L]
    candidate      : [B, 1, L]
        Either a real experimentally degraded spectrum y or a generated
        spectrum G(x, z).

    Output
    ------
    [B, 1, L/16] map of raw authenticity scores (no Sigmoid).

    Architecture
    ------------
    Conv(k=7,s=2) -> LeakyReLU(0.2) -> ResBlock -> 32 channels
    Conv(k=5,s=2) -> BN -> LeakyReLU -> ResBlock -> 64 channels
    Conv(k=5,s=2) -> BN -> LeakyReLU -> ResBlock -> 128 channels
    Conv(k=3,s=2) -> BN -> LeakyReLU -> ResBlock -> 256 channels
    1x1 convolution -> one score channel

    Thus all four downsampling layers are followed by a residual block,
    as stated in the manuscript.
    """

    def __init__(self, in_channels: int = 2) -> None:
        super().__init__()
        if in_channels != 2:
            raise ValueError("Conditional Pix2Pix-1D discriminator expects two channels [x, y]")

        def down_block(cin: int, cout: int, kernel: int, stride: int, padding: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=kernel, stride=stride, padding=padding, bias=False),
                nn.BatchNorm1d(cout),
                nn.LeakyReLU(0.2),
            )

        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
        )
        self.res1 = ResBlock1D(32, 32)

        self.layer2 = down_block(32, 64, kernel=5, stride=2, padding=2)
        self.res2 = ResBlock1D(64, 64)

        self.layer3 = down_block(64, 128, kernel=5, stride=2, padding=2)
        self.res3 = ResBlock1D(128, 128)

        self.layer4 = down_block(128, 256, kernel=3, stride=2, padding=1)
        self.res4 = ResBlock1D(256, 256)

        self.out_conv = nn.Conv1d(256, 1, kernel_size=1)

    def forward(self, ideal_spectrum: torch.Tensor, candidate_spectrum: torch.Tensor) -> torch.Tensor:
        if ideal_spectrum.shape != candidate_spectrum.shape:
            raise ValueError(
                "ideal_spectrum and candidate_spectrum must have the same shape, got "
                f"{tuple(ideal_spectrum.shape)} and {tuple(candidate_spectrum.shape)}"
            )
        if ideal_spectrum.ndim != 3 or ideal_spectrum.shape[1] != 1:
            raise ValueError("Expected spectra of shape [B, 1, L]")
        if ideal_spectrum.shape[-1] % 16 != 0:
            raise ValueError("Discriminator input length must be divisible by 16")

        pair = torch.cat([ideal_spectrum, candidate_spectrum], dim=1)  # [B, 2, L]
        x = self.res1(self.layer1(pair))
        x = self.res2(self.layer2(x))
        x = self.res3(self.layer3(x))
        x = self.res4(self.layer4(x))
        return self.out_conv(x)  # raw scores, intentionally no Sigmoid

    @torch.no_grad()
    def score_map(self, ideal_spectrum: torch.Tensor, candidate_spectrum: torch.Tensor) -> torch.Tensor:
        """Convenience inference wrapper returning raw local scores."""
        return self.forward(ideal_spectrum, candidate_spectrum)


# Backwards-compatible aliases for scripts that used the original project names.
UNet_M = UNet1D
Generator1D = Pix2Pix1DGenerator

__all__ = [
    "ConvBNReLU1D",
    "ResBlock1D",
    "DoubleConv1D",
    "UNet1D",
    "NoiseBranch",
    "Pix2Pix1DGenerator",
    "PatchGANDiscriminator1D",
    "UNet_M",
    "Generator1D",
]
