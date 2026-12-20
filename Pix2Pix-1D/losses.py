"""Least-squares conditional adversarial and L1 losses for Pix2Pix-1D.

Notation
--------
x_i : ideal spectrum (conditional input), x_i in R^N
y_i : paired real experimentally observed degraded spectrum, y_i in R^N
z_i : ~ N(0, I) Gaussian perturbation
G(x_i, z_i) : generated degraded spectrum
D(x, y)     : discriminator map of raw authenticity scores
B           : number of spectra in the current batch
N           : number of spectral points per spectrum (8192 in the manuscript)
P           : number of local discriminator scores per spectrum (N / 16)

Generator loss (minimized by G), following Eq. (2) of the manuscript:

    L_G = L_adv^G + lambda_rec * L_rec
    L_adv^G = 1/(B*P) * sum_{i,j} [ D_j(x_i, G(x_i, z_i)) - 1 ]^2
    L_rec   = 1/(B*N) * sum_{i,k} |G(x_i, z_i)_k - y_{i,k}|

Discriminator adversarial loss (minimized by D):

    L_adv^D = 1/(2*B*P) * sum_{i,j} {
                  [ D_j(x_i, y_i) - 1 ]^2
                + [ D_j(x_i, G(x_i, z_i)) ]^2
              }

The paired L1 reconstruction constraint is part of the manuscript's generator
objective, with weight lambda_rec = 100.0.  For one-channel spectra,

    lambda_rec * L_rec = (100 / N) * E_{x,y,z}[ || G(x,z) - y ||_1 ],

where ||.||_1 sums over the N spectral points and the expectation averages over
the batch.  The default is therefore lambda_rec = 100.0 and N = 8192.  Setting
lambda_rec = 0.0 disables reconstruction and gives an adversarial-only
ablation, which is not the manuscript objective.

The real term of the discriminator loss uses the REAL paired target y_i.
The generated term uses G(x_i, z_i) and is treated as a constant while D is
updated.  The squared errors are least-squares GAN losses, so discriminator
outputs must be raw scores (model.PatchGANDiscriminator1D has no Sigmoid).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminatorLossTerms(NamedTuple):
    total: torch.Tensor
    real: torch.Tensor
    fake: torch.Tensor


class GeneratorLossTerms(NamedTuple):
    total: torch.Tensor
    adversarial: torch.Tensor
    reconstruction: torch.Tensor


class Pix2Pix1DLoss(nn.Module):
    """LSGAN adversarial losses plus paired L1 reconstruction.

    Args:
        lambda_rec: Weight on the paired L1 reconstruction term.  Default
            100.0 follows Eq. (2) of the manuscript.  Setting it to 0.0
            disables reconstruction for an adversarial-only ablation.
    """

    def __init__(self, lambda_rec: float = 100.0) -> None:
        super().__init__()
        if lambda_rec < 0:
            raise ValueError("lambda_rec must be non-negative")
        self.lambda_rec = float(lambda_rec)

    @staticmethod
    def _mse_to_target(scores: torch.Tensor, target: float) -> torch.Tensor:
        target_tensor = torch.full_like(scores, target)
        return F.mse_loss(scores, target_tensor, reduction="mean")

    # ------------------------------------------------------------------
    # Discriminator objective
    # ------------------------------------------------------------------
    def discriminator(
        self,
        real_scores: torch.Tensor,
        fake_scores: torch.Tensor,
    ) -> DiscriminatorLossTerms:
        """Least-squares discriminator loss.

        Args:
            real_scores: D(x, y), output for real paired degraded spectra.
            fake_scores: D(x, G(x, z)), output for generated spectra.  The
                generated spectra should be detached / produced under no_grad.

        Returns:
            DiscriminatorLossTerms(total, real, fake).
        """
        if real_scores.shape != fake_scores.shape:
            raise ValueError(
                "real_scores and fake_scores must have the same shape, got "
                f"{tuple(real_scores.shape)} and {tuple(fake_scores.shape)}"
            )
        real_term = self._mse_to_target(real_scores, 1.0)
        fake_term = self._mse_to_target(fake_scores, 0.0)
        total = 0.5 * (real_term + fake_term)
        return DiscriminatorLossTerms(total=total, real=real_term.detach(), fake=fake_term.detach())

    # ------------------------------------------------------------------
    # Generator objective
    # ------------------------------------------------------------------
    def reconstruction(
        self,
        fake_spectra: torch.Tensor,
        real_spectra: torch.Tensor,
    ) -> torch.Tensor:
        """Mean absolute error ||G(x, z) - y||_1 over batch and spectral points."""
        if fake_spectra.shape != real_spectra.shape:
            raise ValueError(
                "fake_spectra and real_spectra must have the same shape, got "
                f"{tuple(fake_spectra.shape)} and {tuple(real_spectra.shape)}"
            )
        return F.l1_loss(fake_spectra, real_spectra, reduction="mean")

    def generator(
        self,
        fake_scores: torch.Tensor,
        fake_spectra: torch.Tensor,
        real_spectra: torch.Tensor,
    ) -> GeneratorLossTerms:
        """Total generator loss L_G = L_adv^G + lambda_rec * L_rec.

        Args:
            fake_scores: D(x, G(x, z)), output of the discriminator on the
                currently generated spectra.  Gradients must flow through D
                into G, but D parameters are not updated in this step.
            fake_spectra: G(x, z), shape [B, 1, L].
            real_spectra: paired real degraded targets y, shape [B, 1, L].
        """
        adversarial = self._mse_to_target(fake_scores, 1.0)
        reconstruction = self.reconstruction(fake_spectra, real_spectra)
        total = adversarial + self.lambda_rec * reconstruction
        return GeneratorLossTerms(
            total=total,
            adversarial=adversarial.detach(),
            reconstruction=reconstruction.detach(),
        )


# Stateless functional equivalents for users who prefer explicit calls.
def lsgan_generator_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    """(1/N) sum [D(fake) - 1]^2, averaged over all samples and patches."""
    return F.mse_loss(fake_scores, torch.ones_like(fake_scores), reduction="mean")


def lsgan_discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    """0.5 * (MSE(D(real), 1) + MSE(D(fake), 0))."""
    real_term = F.mse_loss(real_scores, torch.ones_like(real_scores), reduction="mean")
    fake_term = F.mse_loss(fake_scores, torch.zeros_like(fake_scores), reduction="mean")
    return 0.5 * (real_term + fake_term)


def l1_reconstruction_loss(fake_spectra: torch.Tensor, real_spectra: torch.Tensor) -> torch.Tensor:
    """Mean absolute spectral reconstruction error."""
    return F.l1_loss(fake_spectra, real_spectra, reduction="mean")


__all__ = [
    "DiscriminatorLossTerms",
    "GeneratorLossTerms",
    "Pix2Pix1DLoss",
    "lsgan_generator_loss",
    "lsgan_discriminator_loss",
    "l1_reconstruction_loss",
]
