"""Multi-constraint composite loss for end-to-end MASC-Net training.

The objective follows the manuscript (Methods, Eqs. 4-5 and supporting
Section 1.5).  MASC-Net directly predicts the denoised, baseline-corrected
spectrum ``y_hat = f_theta(raw)`` and is supervised against the paired GT
spectrum ``y``.

Total loss
----------
    L_total = alpha_1 * L_noise + alpha_2 * L_smooth + alpha_3 * L_peak

1. Noise / reconstruction fidelity
    L_noise = w_MSE * MSE(y_hat, y) + w_L1 * L1(y_hat, y)
    MSE balances convergence stability, while the L1 term improves
    robustness to localized spectral outliers.

2. Smoothness prior on the predicted corrected spectrum
    L_smooth = (1/N) * sum_{i=1}^{N-1} | y_hat[..., i+1] - y_hat[..., i] |
    The sum of absolute first-order differences is divided by the spectral
    length N.  It suppresses high-frequency noise while preserving baseline
    continuity of the predicted spectrum.

3. Peak-structure preservation
    L_peak = lambda_1 * L_max + lambda_2 * L_topk + lambda_3 * L_grad

    L_max  = MSE( max|y_hat|, max|y| )
        per-spectrum maximum-intensity deviation.
    L_topk = MSE( top-k magnitudes of y_hat, top-k magnitudes of y )
        with k = max(1, floor(topk_fraction * L)); the manuscript uses 5% of
        the spectral points.  Magnitudes are paired in descending order.
    L_grad = MSE( max|Delta y_hat|, max|Delta y| )
        maximum first-order gradient deviation, preserving peak steepness.
    Here max and Delta are taken along the spectral axis for each spectrum
    and channel.

Defaults
--------
The defaults implement Eqs. (S3)-(S7) and the G3 configuration in Table S2 of
the Supporting Information: 0.8/0.2 for MSE/L1 inside L_noise, 0.05 for
smoothness, 0.2 for the peak term, and 1.0/0.5/0.3 inside L_peak.  Their
effective coefficients are therefore 1, 0.05, 0.20, 0.10, and 0.06 for
L_noise, L_smooth, L_max, L_topk, and L_grad, respectively.  All weights are
configurable.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MASCLossTerms(NamedTuple):
    total: torch.Tensor
    noise: torch.Tensor
    mse: torch.Tensor
    l1: torch.Tensor
    smooth: torch.Tensor
    peak: torch.Tensor
    max_peak: torch.Tensor
    topk: torch.Tensor
    gradient: torch.Tensor


class MASCCompositeLoss(nn.Module):
    """Composite spectral-fidelity loss for MASC-Net.

    Args:
        alpha_noise: weight of L_noise in L_total (1.0).
        alpha_smooth: weight of L_smooth in L_total (0.05).
        alpha_peak: weight of L_peak in L_total (0.2).
        mse_weight: weight of MSE inside L_noise (0.8).
        l1_weight: weight of L1 inside L_noise (0.2).
        lambda_max: weight of maximum-amplitude term inside L_peak (1.0).
        lambda_topk: weight of top-k term inside L_peak (0.5).
        lambda_grad: weight of maximum-gradient term inside L_peak (0.3).
        topk_fraction: fraction of spectral points used by L_topk (0.05).

    Forward:
        forward(predicted_spectrum, gt_spectrum) -> MASCLossTerms
        both tensors have shape [B, C, L].
    """

    def __init__(
        self,
        alpha_noise: float = 1.0,
        alpha_smooth: float = 0.05,
        alpha_peak: float = 0.2,
        mse_weight: float = 0.8,
        l1_weight: float = 0.2,
        lambda_max: float = 1.0,
        lambda_topk: float = 0.5,
        lambda_grad: float = 0.3,
        topk_fraction: float = 0.05,
    ) -> None:
        super().__init__()
        weights = {
            "alpha_noise": alpha_noise,
            "alpha_smooth": alpha_smooth,
            "alpha_peak": alpha_peak,
            "mse_weight": mse_weight,
            "l1_weight": l1_weight,
            "lambda_max": lambda_max,
            "lambda_topk": lambda_topk,
            "lambda_grad": lambda_grad,
        }
        for name, value in weights.items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 < topk_fraction <= 1.0:
            raise ValueError("topk_fraction must be in (0, 1]")
        for name, value in weights.items():
            setattr(self, name, float(value))
        self.topk_fraction = float(topk_fraction)

    def forward(self, predicted_spectrum: torch.Tensor, gt_spectrum: torch.Tensor) -> MASCLossTerms:
        if predicted_spectrum.shape != gt_spectrum.shape:
            raise ValueError(
                "predicted_spectrum and gt_spectrum must have the same shape, got "
                f"{tuple(predicted_spectrum.shape)} and {tuple(gt_spectrum.shape)}"
            )
        if predicted_spectrum.ndim != 3:
            raise ValueError(
                f"Expected spectra [B, C, L], got shape {tuple(predicted_spectrum.shape)}"
            )
        length = predicted_spectrum.shape[-1]
        if length < 2:
            raise ValueError("Spectral length must be at least 2")

        pred = predicted_spectrum
        gt = gt_spectrum

        # ------------------------------------------------------------------
        # 1) Reconstruction / noise fidelity: Eq. (S3), MSE + L1
        # ------------------------------------------------------------------
        mse = F.mse_loss(pred, gt, reduction="mean")
        l1 = F.l1_loss(pred, gt, reduction="mean")
        noise = self.mse_weight * mse + self.l1_weight * l1

        # ------------------------------------------------------------------
        # 2) First-order smoothness prior on the PREDICTED corrected spectrum
        # ------------------------------------------------------------------
        differences = pred[..., 1:] - pred[..., :-1]
        smooth_per_spectrum = torch.sum(torch.abs(differences), dim=-1) / length
        smooth = torch.mean(smooth_per_spectrum)

        # ------------------------------------------------------------------
        # 3) Peak-structure preservation (predicted vs GT)
        # ------------------------------------------------------------------
        abs_pred = torch.abs(pred)
        abs_gt = torch.abs(gt)

        # 3.1 Maximum intensity deviation.
        max_pred = torch.amax(abs_pred, dim=-1)
        max_gt = torch.amax(abs_gt, dim=-1)
        max_peak = F.mse_loss(max_pred, max_gt, reduction="mean")

        # 3.2 Top-k intensity magnitude deviation (k = floor(0.05 * L)).
        k = max(1, int(self.topk_fraction * length))
        topk_pred = torch.topk(abs_pred, k=k, dim=-1, largest=True, sorted=True).values
        topk_gt = torch.topk(abs_gt, k=k, dim=-1, largest=True, sorted=True).values
        topk = F.mse_loss(topk_pred, topk_gt, reduction="mean")

        # 3.3 Maximum gradient deviation.
        grad_pred = torch.abs(pred[..., 1:] - pred[..., :-1])
        grad_gt = torch.abs(gt[..., 1:] - gt[..., :-1])
        max_grad_pred = torch.amax(grad_pred, dim=-1)
        max_grad_gt = torch.amax(grad_gt, dim=-1)
        gradient = F.mse_loss(max_grad_pred, max_grad_gt, reduction="mean")

        peak = (
            self.lambda_max * max_peak
            + self.lambda_topk * topk
            + self.lambda_grad * gradient
        )

        total = (
            self.alpha_noise * noise
            + self.alpha_smooth * smooth
            + self.alpha_peak * peak
        )
        return MASCLossTerms(
            total=total,
            noise=noise.detach(),
            mse=mse.detach(),
            l1=l1.detach(),
            smooth=smooth.detach(),
            peak=peak.detach(),
            max_peak=max_peak.detach(),
            topk=topk.detach(),
            gradient=gradient.detach(),
        )


__all__ = ["MASCLossTerms", "MASCCompositeLoss"]
