#!/usr/bin/env python3
"""Train the Pix2Pix-1D conditional GAN described in the MSDAP manuscript.

Example
-------
python train.py \
    --ideal-npz  /path/to/IdealData.npz \
    --target-npz /path/to/DegradedData.npz \
    --output-dir runs/pix2pix1d

Each ``.npz`` file must contain a float array under the key ``data`` with
shape [N, L], where L = 8192 by default.  Row i of --ideal-npz is the ideal
spectrum x_i; row i of --target-npz is its paired real degraded spectrum y_i.
The arrays are assumed to be preprocessed and normalized already.

Manuscript settings implemented here
------------------------------------
* SGD, initial learning rate 0.01, for both G and D.
* Batch size 128.
* 10,000 training iterations (one iteration = one optimizer update per net).
* Learning rate multiplied by 0.25 every 2,000 iterations.
* Independent Gaussian perturbation z ~ N(0, I) sampled each iteration.
* Least-squares adversarial losses corrected as in losses.py.
* Paired L1 reconstruction is enabled by default (lambda_rec=100.0), matching
  Eq. (2) of the manuscript.  Pass --lambda-rec 0 to disable it for an
  adversarial-only ablation.

Notes on defaults not fixed by the manuscript
---------------------------------------------
* ``--momentum`` defaults to 0.0, i.e. plain SGD as named in the manuscript.
  A non-zero value may be passed explicitly as a training-stability option.
* ``--noise-dim 64`` and ``--noise-channels 32`` are used to fit a batch of
  128 spectra of length 8192 on a 16 GB GPU.  The manuscript does not specify
  these widths.

Requires PyTorch >= 2.0 and NumPy.  No other third-party package is needed.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Dataset

from losses import Pix2Pix1DLoss
from model import PatchGANDiscriminator1D, Pix2Pix1DGenerator


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class PairedSpectraDataset(Dataset):
    """Paired ideal / real-degraded spectra stored in two ``.npz`` files."""

    def __init__(self, ideal_npz: str, target_npz: str, expected_length: int) -> None:
        with np.load(ideal_npz) as archive:
            if "data" not in archive:
                raise KeyError(f"{ideal_npz} has no 'data' array")
            ideal = np.asarray(archive["data"])
        with np.load(target_npz) as archive:
            if "data" not in archive:
                raise KeyError(f"{target_npz} has no 'data' array")
            target = np.asarray(archive["data"])

        if ideal.ndim != 2 or target.ndim != 2:
            raise ValueError(
                f"Expected 2-D arrays [N, L]; got ideal {ideal.shape}, target {target.shape}"
            )
        if ideal.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: ideal {ideal.shape} versus target {target.shape}"
            )
        if ideal.shape[1] != expected_length:
            raise ValueError(
                f"Expected spectra of length {expected_length}, got {ideal.shape[1]}"
            )
        if len(ideal) == 0:
            raise ValueError("Dataset is empty")
        if not (np.isfinite(ideal).all() and np.isfinite(target).all()):
            raise ValueError("Input arrays contain NaN or Inf")

        self.ideal = torch.from_numpy(np.ascontiguousarray(ideal, dtype=np.float32))
        self.target = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32))

    def __len__(self) -> int:
        return self.ideal.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.ideal[index].unsqueeze(0), self.target[index].unsqueeze(0)


def infinite_batches(loader: DataLoader) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield mini-batches forever, reshuffling at the start of every epoch."""
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Pix2Pix-1D conditional GAN for spectral data augmentation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    data = parser.add_argument_group("data")
    data.add_argument("--ideal-npz", required=True, help="NPZ with ideal spectra under key 'data'")
    data.add_argument("--target-npz", required=True, help="NPZ with paired real degraded spectra under key 'data'")
    data.add_argument("--seq-len", type=int, default=8192, help="number of spectral points")
    data.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")

    model = parser.add_argument_group("model")
    model.add_argument("--noise-dim", type=int, default=64, help="dimension of Gaussian perturbation z")
    model.add_argument("--noise-channels", type=int, default=32, help="hidden width of the noise branch residual blocks")

    optim = parser.add_argument_group("optimization (manuscript settings)")
    optim.add_argument("--iterations", type=int, default=10000, help="number of training iterations (optimizer updates)")
    optim.add_argument("--batch-size", type=int, default=128, help="mini-batch size")
    optim.add_argument("--lr", type=float, default=0.01, help="initial SGD learning rate for both G and D")
    optim.add_argument("--momentum", type=float, default=0.0, help="SGD momentum; 0.0 is plain SGD as described in the manuscript")
    optim.add_argument("--decay-every", type=int, default=2000, help="iterations between learning-rate decays")
    optim.add_argument("--gamma", type=float, default=0.25, help="multiplicative learning-rate decay factor")
    optim.add_argument("--lambda-rec", type=float, default=100.0, help="paired L1 reconstruction weight; default 100.0 follows Eq. (2) of the manuscript; 0 disables reconstruction")

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--output-dir", type=str, default="runs/pix2pix1d", help="checkpoint directory")
    runtime.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    runtime.add_argument("--seed", type=int, default=42)
    runtime.add_argument("--log-every", type=int, default=50)
    runtime.add_argument("--save-every", type=int, default=1000, help="save a full training checkpoint every N iterations")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    for name in ("seq_len", "noise_dim", "noise_channels", "iterations", "batch_size",
                 "decay_every", "log_every", "save_every"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.batch_size < 2:
        raise ValueError("batch size must be at least 2 for BatchNorm training")
    if args.lr <= 0 or args.gamma <= 0:
        raise ValueError("--lr and --gamma must be positive")
    if args.lambda_rec < 0:
        raise ValueError("--lambda-rec must be non-negative")
    if args.momentum < 0:
        raise ValueError("--momentum must be non-negative")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")


def model_config_from_args(args: argparse.Namespace) -> Dict[str, int]:
    """Minimal configuration needed to reconstruct the generator at inference."""
    return {
        "seq_len": args.seq_len,
        "noise_dim": args.noise_dim,
        "noise_channels": args.noise_channels,
    }


def save_training_checkpoint(
    path: Path,
    iteration: int,
    generator: nn.Module,
    discriminator: nn.Module,
    g_optimizer: torch.optim.Optimizer,
    d_optimizer: torch.optim.Optimizer,
    g_scheduler: MultiStepLR,
    d_scheduler: MultiStepLR,
    model_config: Dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "model_config": model_config,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "g_optimizer_state_dict": g_optimizer.state_dict(),
            "d_optimizer_state_dict": d_optimizer.state_dict(),
            "g_scheduler_state_dict": g_scheduler.state_dict(),
            "d_scheduler_state_dict": d_scheduler.state_dict(),
        },
        path,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> None:
    validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = PairedSpectraDataset(args.ideal_npz, args.target_npz, expected_length=args.seq_len)
    if len(dataset) < args.batch_size:
        raise ValueError(
            f"Dataset has {len(dataset)} spectra, fewer than batch size {args.batch_size}"
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    batches = infinite_batches(loader)

    model_config = model_config_from_args(args)
    generator = Pix2Pix1DGenerator(
        noise_dim=args.noise_dim,
        seq_len=args.seq_len,
        noise_channels=args.noise_channels,
    ).to(device)
    discriminator = PatchGANDiscriminator1D(in_channels=2).to(device)

    # The manuscript specifies SGD with initial learning rate 0.01 for training.
    # Both networks use the stated settings; no separate D learning rate is stated.
    g_optimizer = torch.optim.SGD(generator.parameters(), lr=args.lr, momentum=args.momentum)
    d_optimizer = torch.optim.SGD(discriminator.parameters(), lr=args.lr, momentum=args.momentum)

    # Multiply the learning rate by gamma at iterations decay_every, 2*decay_every, ...
    milestones = list(range(args.decay_every, args.iterations, args.decay_every))
    g_scheduler = MultiStepLR(g_optimizer, milestones=milestones, gamma=args.gamma)
    d_scheduler = MultiStepLR(d_optimizer, milestones=milestones, gamma=args.gamma)

    criterion = Pix2Pix1DLoss(lambda_rec=args.lambda_rec).to(device)

    print("=" * 78)
    print("Pix2Pix-1D conditional GAN training")
    print("=" * 78)
    print(f"Device                 : {device}")
    print(f"Training spectra       : {len(dataset)}")
    print(f"Sequence length        : {args.seq_len}")
    print(f"Generator parameters   : {count_parameters(generator):,}")
    print(f"Discriminator params   : {count_parameters(discriminator):,}")
    print(f"Noise dimension/width  : {args.noise_dim}/{args.noise_channels}")
    print(f"Batch size             : {args.batch_size}")
    print(f"Iterations             : {args.iterations}")
    print(f"Optimizer              : SGD(lr={args.lr}, momentum={args.momentum}) for G and D")
    print(f"LR milestones / gamma  : {milestones} / {args.gamma}")
    print(f"lambda_rec             : {args.lambda_rec}")
    print("=" * 78)

    generator.train()
    discriminator.train()
    running = {"d_total": 0.0, "d_real": 0.0, "d_fake": 0.0,
               "g_total": 0.0, "g_adv": 0.0, "g_rec": 0.0}
    window_count = 0
    window_start = time.perf_counter()

    for iteration in range(1, args.iterations + 1):
        ideal, real_target = next(batches)
        ideal = ideal.to(device, non_blocking=True)
        real_target = real_target.to(device, non_blocking=True)
        batch_size = ideal.shape[0]

        # ------------------------------------------------------------------
        # 1) Discriminator update
        # ------------------------------------------------------------------
        d_optimizer.zero_grad(set_to_none=True)

        # Generate fakes for D without building a graph through G.
        with torch.no_grad():
            z_for_d = torch.randn(batch_size, args.noise_dim, device=device)
            fake_for_d = generator(z_for_d, ideal)

        real_scores = discriminator(ideal, real_target)    # D(x, y)   -> target 1
        fake_scores = discriminator(ideal, fake_for_d)     # D(x, G)   -> target 0
        d_terms = criterion.discriminator(real_scores, fake_scores)
        d_terms.total.backward()
        d_optimizer.step()

        # ------------------------------------------------------------------
        # 2) Generator update
        # ------------------------------------------------------------------
        g_optimizer.zero_grad(set_to_none=True)
        # Discard parameter gradients left on D by its own update; D is frozen
        # during the generator step and is never stepped with these gradients.
        d_optimizer.zero_grad(set_to_none=True)

        z_for_g = torch.randn(batch_size, args.noise_dim, device=device)
        fake = generator(z_for_g, ideal)                   # G(x, z)
        fake_scores_for_g = discriminator(ideal, fake)     # D(x, G(x, z))
        g_terms = criterion.generator(fake_scores_for_g, fake, real_target)
        g_terms.total.backward()
        g_optimizer.step()

        # Backpropagating L_G computed gradients on D parameters as well (they
        # are needed to reach G through D).  These must not leak into the next
        # discriminator update, so clear them without stepping d_optimizer.
        d_optimizer.zero_grad(set_to_none=True)

        # ------------------------------------------------------------------
        # 3) Learning-rate schedules, stepped once per optimizer update
        # ------------------------------------------------------------------
        g_scheduler.step()
        d_scheduler.step()

        # ------------------------------------------------------------------
        # 4) Logging
        # ------------------------------------------------------------------
        running["d_total"] += float(d_terms.total.detach().cpu())
        running["d_real"] += float(d_terms.real.detach().cpu())
        running["d_fake"] += float(d_terms.fake.detach().cpu())
        running["g_total"] += float(g_terms.total.detach().cpu())
        running["g_adv"] += float(g_terms.adversarial.detach().cpu())
        running["g_rec"] += float(g_terms.reconstruction.detach().cpu())
        window_count += 1

        if iteration % args.log_every == 0 or iteration == 1 or iteration == args.iterations:
            elapsed = time.perf_counter() - window_start
            avg = {k: v / window_count for k, v in running.items()}
            g_lr = g_optimizer.param_groups[0]["lr"]
            d_lr = d_optimizer.param_groups[0]["lr"]
            print(
                f"Iter {iteration:05d}/{args.iterations} | "
                f"D {avg['d_total']:.4f} (real {avg['d_real']:.4f}, fake {avg['d_fake']:.4f}) | "
                f"G {avg['g_total']:.4f} (adv {avg['g_adv']:.4f}, L1 {avg['g_rec']:.4f}) | "
                f"lr G/D {g_lr:.3e}/{d_lr:.3e} | {elapsed / window_count:.2f}s/iter",
                flush=True,
            )
            running = {k: 0.0 for k in running}
            window_count = 0
            window_start = time.perf_counter()

        # ------------------------------------------------------------------
        # 5) Checkpoints
        # ------------------------------------------------------------------
        if iteration % args.save_every == 0 or iteration == args.iterations:
            checkpoint_path = output_dir / f"checkpoint_iter_{iteration:06d}.pth"
            save_training_checkpoint(
                path=checkpoint_path,
                iteration=iteration,
                generator=generator,
                discriminator=discriminator,
                g_optimizer=g_optimizer,
                d_optimizer=d_optimizer,
                g_scheduler=g_scheduler,
                d_scheduler=d_scheduler,
                model_config=model_config,
            )
            print(f"Saved checkpoint: {checkpoint_path}", flush=True)

    # Retain only the trained generator for downstream data augmentation.
    final_path = output_dir / "generator_final.pth"
    torch.save(
        {
            "model_config": model_config,
            "generator_state_dict": generator.state_dict(),
            "lambda_rec": args.lambda_rec,
            "iterations": args.iterations,
        },
        final_path,
    )
    print(f"Training finished. Generator saved to: {final_path}")


if __name__ == "__main__":
    train(build_parser().parse_args())
