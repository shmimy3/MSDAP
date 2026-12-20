#!/usr/bin/env python3
"""Train MASC-Net end-to-end as described in the MSDAP manuscript.

Example
-------
python train.py \
    --raw-npz /path/to/RawData.npz \
    --gt-npz  /path/to/GTData.npz \
    --output-dir runs/mascnet

Each ``.npz`` file must contain a float array under the key ``data`` with
shape [N, L], L = 8192 by default.  Row i of --raw-npz is an experimentally
acquired Raw spectrum with noise and baseline drift; row i of --gt-npz is its
paired ground-truth (GT) clean spectrum.  The arrays are assumed to be
preprocessed/normalized already.

MASC-Net is ONE network trained end-to-end in a single supervised stage:

    raw spectrum -> MASCNet -> predicted denoised, baseline-corrected spectrum

The model output is compared directly with GT by the multi-constraint
composite loss in losses.py.  No separate noise-network or baseline-network
checkpoint is used.

Manuscript training configuration (implemented as defaults)
----------------------------------------------------------
* Optimizer: SGD, initial learning rate 0.01.
* Batch size: 128.
* Total training length: 2,000 training iterations, where one iteration is
  one mini-batch forward/backward pass and one optimizer update.
* Stepwise learning-rate decay: multiply by 0.25 every 500 iterations.
* Objective: L_total = alpha_1 L_noise + alpha_2 L_smooth + alpha_3 L_peak.

The manuscript does not state a momentum value, weight decay, or gradient
clipping for MASC-Net.  Plain SGD is therefore used by default
(``--momentum 0.0``); momentum is exposed only as an optional CLI override.

Requires PyTorch and NumPy only.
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

from losses import MASCCompositeLoss
from model import MASCNet


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_npz_array(path: str, expected_length: int) -> torch.Tensor:
    """Load ``npz['data']`` as a contiguous float32 tensor [N, L] on CPU."""
    with np.load(path) as archive:
        if "data" not in archive:
            raise KeyError(f"{path} has no 'data' array")
        array = np.asarray(archive["data"])
    if array.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D array [N, L], got shape {array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{path}: dataset is empty")
    if array.shape[1] != expected_length:
        raise ValueError(f"{path}: expected spectral length {expected_length}, got {array.shape[1]}")
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: array contains NaN or Inf")
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


class PairedSpectraDataset(Dataset):
    """Raw spectra and paired GT spectra, returned as [1, L] float tensors."""

    def __init__(self, raw_npz: str, gt_npz: str, expected_length: int) -> None:
        self.raw = load_npz_array(raw_npz, expected_length)
        self.gt = load_npz_array(gt_npz, expected_length)
        if self.raw.shape != self.gt.shape:
            raise ValueError(
                f"Shape mismatch between raw {tuple(self.raw.shape)} and GT {tuple(self.gt.shape)}"
            )
        self.raw_path = raw_npz
        self.gt_path = gt_npz

    def __len__(self) -> int:
        return self.raw.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.raw[index].unsqueeze(0), self.gt[index].unsqueeze(0)


def infinite_batches(loader: DataLoader) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield mini-batches continuously, reshuffling at each new epoch."""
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
        description="Train MASC-Net end-to-end on paired Raw and GT spectra.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    data = parser.add_argument_group("data")
    data.add_argument("--raw-npz", required=True, help="NPZ with Raw input spectra under key 'data'")
    data.add_argument("--gt-npz", required=True, help="NPZ with paired GT clean spectra under key 'data'")
    data.add_argument("--seq-len", type=int, default=8192, help="number of spectral points per sample")
    data.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")

    model = parser.add_argument_group("model")
    model.add_argument("--base-channels", type=int, default=8, help="first encoder-stage channel width")
    model.add_argument("--reduction", type=int, default=16, help="CBAM channel reduction ratio")

    optim = parser.add_argument_group("optimization (manuscript settings)")
    optim.add_argument("--iterations", type=int, default=2000, help="total training iterations (optimizer updates)")
    optim.add_argument("--batch-size", type=int, default=128, help="number of spectra per mini-batch")
    optim.add_argument("--lr", type=float, default=0.01, help="initial SGD learning rate")
    optim.add_argument("--momentum", type=float, default=0.0, help="SGD momentum; manuscript names SGD without stating momentum")
    optim.add_argument("--decay-every", type=int, default=500, help="iterations between stepwise multiplicative decays")
    optim.add_argument("--gamma", type=float, default=0.25, help="learning-rate multiplier at each decay")

    loss = parser.add_argument_group("composite loss weights")
    loss.add_argument("--alpha-noise", type=float, default=1.0, help="weight alpha_1 of L_noise")
    loss.add_argument("--alpha-smooth", type=float, default=0.05, help="weight alpha_2 of L_smooth")
    loss.add_argument("--alpha-peak", type=float, default=0.2, help="weight alpha_3 of L_peak")
    loss.add_argument("--mse-weight", type=float, default=0.8, help="MSE weight inside L_noise (Eq. S3)")
    loss.add_argument("--l1-weight", type=float, default=0.2, help="L1 weight inside L_noise")
    loss.add_argument("--lambda-max", type=float, default=1.0, help="weight lambda_1 of L_max in L_peak")
    loss.add_argument("--lambda-topk", type=float, default=0.5, help="weight lambda_2 of L_topk in L_peak")
    loss.add_argument("--lambda-grad", type=float, default=0.3, help="weight lambda_3 of L_grad in L_peak")
    loss.add_argument("--topk-fraction", type=float, default=0.05, help="fraction of largest spectral points used by L_topk")

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--output-dir", type=str, default="runs/mascnet")
    runtime.add_argument("--prefix", type=str, default="MASCNet")
    runtime.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    runtime.add_argument("--seed", type=int, default=42)
    runtime.add_argument("--log-every", type=int, default=50, help="print averaged losses every N iterations")
    runtime.add_argument("--save-every", type=int, default=100, help="save a full training checkpoint every N iterations")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    for name in ("seq_len", "base_channels", "reduction", "iterations", "batch_size",
                 "decay_every", "log_every", "save_every"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.seq_len % 16 != 0:
        raise ValueError("--seq-len must be divisible by 16 for the four-stage MASC-Net")
    if args.batch_size < 2:
        raise ValueError("--batch-size must be at least 2 for BatchNorm training")
    if args.lr <= 0 or args.gamma <= 0:
        raise ValueError("--lr and --gamma must be positive")
    if args.momentum < 0:
        raise ValueError("--momentum must be non-negative")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    for name in ("alpha_noise", "alpha_smooth", "alpha_peak", "mse_weight", "l1_weight",
                 "lambda_max", "lambda_topk", "lambda_grad"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if not 0.0 < args.topk_fraction <= 1.0:
        raise ValueError("--topk-fraction must be in (0, 1]")


def model_config_from_args(args: argparse.Namespace) -> Dict[str, int]:
    return {
        "in_channels": 1,
        "out_channels": 1,
        "base_channels": args.base_channels,
        "reduction": args.reduction,
    }


def save_checkpoint(
    path: Path,
    iteration: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: MultiStepLR,
    loss_value: float,
    model_config: Dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": loss_value,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> Dict[str, float]:
    validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = PairedSpectraDataset(args.raw_npz, args.gt_npz, args.seq_len)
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
    model = MASCNet(**model_config).to(device)
    criterion = MASCCompositeLoss(
        alpha_noise=args.alpha_noise,
        alpha_smooth=args.alpha_smooth,
        alpha_peak=args.alpha_peak,
        mse_weight=args.mse_weight,
        l1_weight=args.l1_weight,
        lambda_max=args.lambda_max,
        lambda_topk=args.lambda_topk,
        lambda_grad=args.lambda_grad,
        topk_fraction=args.topk_fraction,
    ).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    milestones = list(range(args.decay_every, args.iterations, args.decay_every))
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=args.gamma)

    print("=" * 78)
    print("MASC-Net end-to-end spectral preprocessing training")
    print("=" * 78)
    print(f"Device                 : {device}")
    print(f"Training spectra       : {len(dataset)}")
    print(f"Raw input              : {args.raw_npz}")
    print(f"GT target              : {args.gt_npz}")
    print(f"Spectral length        : {args.seq_len}")
    print(f"Model parameters       : {count_parameters(model):,}")
    print(f"Base channels          : {args.base_channels}")
    print(f"Batch size             : {args.batch_size}")
    print(f"Iterations             : {args.iterations}")
    print(f"Optimizer              : SGD(lr={args.lr}, momentum={args.momentum})")
    print(f"LR milestones / gamma  : {milestones} / {args.gamma}")
    print(f"Loss alphas            : noise={args.alpha_noise}, smooth={args.alpha_smooth}, peak={args.alpha_peak}")
    print(f"Output directory       : {output_dir.resolve()}")
    print("=" * 78, flush=True)

    model.train()
    running: Dict[str, float] = {}
    window_count = 0
    window_start = time.perf_counter()
    last_averages: Dict[str, float] = {}

    for iteration in range(1, args.iterations + 1):
        raw, gt = next(batches)
        raw = raw.to(device, non_blocking=True).float()
        gt = gt.to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)
        predicted_clean = model(raw)          # direct corrected-spectrum prediction
        terms = criterion(predicted_clean, gt)
        terms.total.backward()
        optimizer.step()
        scheduler.step()                      # once per training iteration

        window_count += 1
        for field in terms._fields:
            value = float(getattr(terms, field).detach().cpu())
            running[field] = running.get(field, 0.0) + value

        if iteration % args.log_every == 0 or iteration == 1 or iteration == args.iterations:
            averages = {key: value / window_count for key, value in running.items()}
            last_averages = averages
            elapsed = time.perf_counter() - window_start
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Iter {iteration:04d}/{args.iterations} | "
                f"total {averages['total']:.6f} | noise {averages['noise']:.6f} "
                f"(MSE {averages['mse']:.6f}, L1 {averages['l1']:.6f}) | "
                f"smooth {averages['smooth']:.6f} | peak {averages['peak']:.6f} "
                f"(max {averages['max_peak']:.6f}, topk {averages['topk']:.6f}, grad {averages['gradient']:.6f}) | "
                f"lr {lr_now:.3e} | {elapsed / window_count:.2f}s/iter",
                flush=True,
            )
            running = {}
            window_count = 0
            window_start = time.perf_counter()

        if iteration % args.save_every == 0 or iteration == args.iterations:
            checkpoint_path = output_dir / f"{args.prefix}_iter{iteration:06d}.pth"
            save_checkpoint(
                path=checkpoint_path,
                iteration=iteration,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                loss_value=last_averages.get("total", float(terms.total.detach().cpu())),
                model_config=model_config,
            )
            print(f"Saved checkpoint: {checkpoint_path}", flush=True)

    # Pure weights for direct loading: model.load_state_dict(torch.load(path)).
    final_path = output_dir / f"{args.prefix}_final.pth"
    torch.save(model.state_dict(), final_path)
    print(f"Training finished. Final MASC-Net weights saved to: {final_path}")
    return last_averages


if __name__ == "__main__":
    train(build_parser().parse_args())
