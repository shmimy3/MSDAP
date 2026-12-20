# Pix2Pix-1D

One-dimensional conditional GAN used by MSDAP for spectral data augmentation. It learns to map an ideal, noise-free spectrum plus a Gaussian perturbation into a realistic degraded spectrum containing noise and baseline drift.

## Files

| File | Purpose |
|---|---|
| `model.py` | `UNet1D`, `NoiseBranch`, `Pix2Pix1DGenerator`, `PatchGANDiscriminator1D`, residual blocks |
| `losses.py` | Least-squares conditional adversarial losses and paired L1 reconstruction |
| `train.py` | Alternating discriminator/generator training, scheduling, logging, checkpoint I/O |

## Generator

`Pix2Pix1DGenerator(noise_dim=64, seq_len=8192, noise_channels=32)`

The forward call is `generator(noise, ideal_spectrum)`:

- `noise`: `[B, noise_dim]`, sampled from a standard normal distribution;
- `ideal_spectrum`: `[B, 1, L]`, the content condition;
- output: `[B, 1, L]`, a generated degraded spectrum.

The generator has two branches:

1. **Ideal-spectrum branch** (`UNet1D`): symmetric four-level U-Net.
   - four encoder stages, each two Conv1d–BN–ReLU blocks followed by `MaxPool1d(2)`;
   - bottleneck with channel width 64;
   - four `ConvTranspose1d(kernel_size=2, stride=2)` decoder stages; each concatenates the matching encoder feature map before two Conv1d–BN–ReLU blocks;
   - final 1×1 convolution to one channel.
   - Encoder widths are 4, 8, 16, 32 and decoder widths are 32, 16, 8, 4. Input length must be divisible by `2**4 = 16`; 8192 gives 512 bottleneck positions.
2. **Noise branch** (`NoiseBranch`): Gaussian vector → two fully connected layers (`noise_dim → fc_hidden → noise_channels × seq_len`, each followed by ReLU) → reshape to `[B, noise_channels, seq_len]` → four one-dimensional residual blocks (`noise_channels → noise_channels` three times, then `noise_channels → 1`). The default `fc_hidden = 64` is an optional constructor argument.

The branch outputs are added element-wise (`noise_features + ideal_features`) and passed through three residual refinement blocks `1 → 64 → 64 → 1`.

## Discriminator

`PatchGANDiscriminator1D(in_channels=2)`

- conditioned on the ideal spectrum: input is the channel concatenation `[ideal, candidate]`, where `candidate` is either a real degraded spectrum or a generated spectrum;
- four stride-2 convolutional downsampling layers followed by residual blocks, with channel widths 32, 64, 128, 256;
- 1×1 output convolution to one channel;
- output shape `[B, 1, L/16]`, `L` divisible by 16;
- raw authenticity scores with **no sigmoid**, because training uses the least-squares GAN objective.

## Loss

`Pix2Pix1DLoss(lambda_rec=100.0)` implements the LSGAN objectives and paired L1 reconstruction of Eq. (2) in the manuscript:

- generator adversarial: mean squared error between `D(x, G(x, z))` and 1;
- discriminator: `0.5 × (MSE(D(x, y), 1) + MSE(D(x, G(x, z)), 0))`, where `y` is the paired real degraded spectrum;
- paired L1 reconstruction: `mean |G(x, z) − y|`, weighted by `lambda_rec`.

The default is `lambda_rec = 100.0`. For one-channel spectra, `100 × mean |G(x, z) − y|` equals `(100 / N) × E[‖G(x, z) − y‖₁]` in Eq. (2), with `N = 8192`; the mean is over the batch and spectral points. Passing `--lambda-rec 0` disables reconstruction and gives an adversarial-only ablation, which is not the manuscript objective. Any other non-zero weight is a departure from the reported formulation and should be stated explicitly.

The patch discriminator returns a local score map; `F.mse_loss` in `losses.py` averages over all batch items and local patch positions.

## Training

Run from the `Pix2Pix-1D` directory:

```bash
python train.py \
    --ideal-npz /path/to/IdealData.npz \
    --target-npz /path/to/DegradedData.npz \
    --output-dir runs/pix2pix1d
```

Each `.npz` archive contains a float array under the key `data` with shape `[N, L]`. Row `i` of `--ideal-npz` is the ideal conditional spectrum and row `i` of `--target-npz` is its paired real degraded target. Both arrays must have identical shape. Values are assumed to be already preprocessed/normalized.

Main defaults (all available via `--help`):

| Setting | Default |
|---|---|
| Optimizer | SGD, momentum 0.0, separately for generator and discriminator |
| Initial learning rate | 0.01 for both networks |
| Batch size | 128 |
| Iterations | 10,000, with one discriminator update and one generator update per iteration |
| LR schedule | `MultiStepLR`, multiply both optimizers by 0.25 at iterations 2,000/4,000/6,000/8,000 |
| Noise dimension | 64 |
| Noise-branch residual width | 32 |
| Noise-branch FC hidden width | 64 |
| Paired L1 reconstruction weight | 100.0 |

During each training iteration:

1. a Gaussian noise vector is drawn and a generated spectrum is produced under `torch.no_grad()` for the discriminator update;
2. the discriminator is updated on `D(ideal, real_target)` with target 1 and `D(ideal, fake)` with target 0;
3. a new Gaussian noise vector is drawn, a generated spectrum is produced, and the generator is updated through `D(ideal, G(ideal, z))` with adversarial target 1;
4. both learning-rate schedulers are stepped;
5. gradients left on the discriminator by the generator backward pass are cleared without stepping the discriminator optimizer.

Checkpoints are written every 1,000 iterations by default. The final `generator_final.pth` is a dictionary containing `model_config`, `generator_state_dict`, `lambda_rec`, and `iterations`.

## Loading the trained generator

```python
import torch
from model import Pix2Pix1DGenerator

checkpoint = torch.load("runs/pix2pix1d/generator_final.pth", map_location="cpu")
generator = Pix2Pix1DGenerator(**checkpoint["model_config"]).eval()
generator.load_state_dict(checkpoint["generator_state_dict"])

ideal = torch.randn(4, 1, 8192)
noise = torch.randn(4, 64)
with torch.no_grad():
    simulated = generator(noise, ideal)
```

## Notes

- Changing the Gaussian draw changes the generated degradation pattern for a fixed ideal spectrum.
- The generator is trained with both the LSGAN adversarial term and the paired L1 term (`lambda_rec = 100.0`) by default; use `--lambda-rec 0` only for an adversarial-only ablation.
- BatchNorm is used throughout; training requires batch size of at least 2.
- No datasets or pretrained weights are included in this directory.
- See the repository [README](../README.md) for the overall project scope, citation, and license.
