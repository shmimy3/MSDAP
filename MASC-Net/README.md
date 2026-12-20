# MASC-Net

MASC-Net is the preprocessing network of MSDAP: an attention-enhanced one-dimensional encoder–decoder that maps a raw MALDI-TOF mass spectrum directly to a denoised, baseline-corrected spectrum of the same length.

## Files

| File | Purpose |
|---|---|
| `model.py` | CBAM, residual blocks, parallel multi-scale module, encoder/decoder stages, and `MASCNet` |
| `losses.py` | `MASCCompositeLoss` and its individual loss terms |
| `train.py` | End-to-end training script, checkpoint saving, and logging |

## Network

`MASCNet(in_channels=1, out_channels=1, base_channels=8, reduction=16)`

- **Input/output:** `[B, 1, L] → [B, 1, L]`; `L` must be divisible by 16. The default `L = 8192` is supported. The output is the predicted corrected spectrum directly (not a noise residual).
- **Encoder:** four downsampling stages. With `base_channels = b`, the stage widths are `b, 2b, 4b, 8b` (default 8, 16, 32, 64). Each stage applies Conv–BN–ReLU → CBAM residual block → parallel multi-scale extraction → Conv–BN–ReLU → `MaxPool1d(2)`.
- **CBAM:** channel attention averages max-pooled and average-pooled descriptors through a shared two-layer MLP, multiplies them into the feature map, then applies spatial attention from channel-wise average/max descriptors through a 7-tap convolution and sigmoid.
- **Multi-scale extraction:** three parallel Conv–BN–ReLU branches with kernel sizes 1, 3, and 5 (same output width); the three branch outputs are summed.
- **Decoder:** four `ConvTranspose1d(kernel_size=3, stride=2, padding=1, output_padding=1)` stages, each preceded by a 1×1 Conv–BN–ReLU projection and followed by additive fusion and a 3×3 Conv–BN–ReLU refinement. **All four stages have an additive skip connection:**
  - stage 1 adds the pooled output of encoder stage 3;
  - stage 2 adds the pooled output of encoder stage 2;
  - stage 3 adds the pooled output of encoder stage 1;
  - stage 4 adds the full-resolution, pre-pooling feature map of encoder stage 1.
- **Output layer:** a final 1×1 convolution maps the decoder features to `out_channels` (default 1).

## Composite loss

`MASCCompositeLoss(predicted_spectrum, gt_spectrum)` expects two `[B, C, L]` tensors and returns a named tuple containing the total loss and each component.

\[
L_{\text{total}}=\alpha_1 L_{\text{noise}}+\alpha_2 L_{\text{smooth}}+\alpha_3 L_{\text{peak}},\qquad
L_{\text{peak}}=\lambda_1 L_{\max}+\lambda_2 L_{\text{topk}}+\lambda_3 L_{\text{grad}}.
\]

- `L_noise`: weighted MSE and L1 reconstruction error against the paired GT spectrum, `0.8 × mean((prediction − GT)²) + 0.2 × mean|prediction − GT|`, following Eq. (S3).
- `L_smooth`: length-normalized sum of absolute first-order differences of the predicted corrected spectrum, `(1/N) × Σ|prediction[i+1] − prediction[i]|`, following Eq. (S4).
- `L_max`: MSE between the per-spectrum maximum absolute intensities of prediction and GT.
- `L_topk`: MSE between the descending top-`k` absolute intensities of prediction and GT, with `k = max(1, floor(topk_fraction * L))`.
- `L_grad`: MSE between the maximum absolute first derivative of prediction and GT.

Defaults in `losses.py` / `train.py`:

| Weight | Default |
|---|---:|
| `alpha_noise` | 1.0 |
| `alpha_smooth` | 0.05 |
| `alpha_peak` | 0.2 |
| `mse_weight`, `l1_weight` | 0.8, 0.2 |
| `lambda_max`, `lambda_topk`, `lambda_grad` | 1.0, 0.5, 0.3 |
| `topk_fraction` | 0.05 |

Every weight is configurable from the command line (see `python train.py --help`).

## Training

Run from the `MASC-Net` directory:

```bash
python train.py \
    --raw-npz /path/to/RawData.npz \
    --gt-npz /path/to/GTData.npz \
    --output-dir runs/mascnet
```

Each `.npz` archive must contain a float array under the key `data` with shape `[N, L]`. Row `i` of `--raw-npz` is an experimentally acquired spectrum and row `i` of `--gt-npz` is its paired clean reference spectrum. Arrays are assumed to be already preprocessed/normalized. Inputs are validated for dimensionality, matching shapes, spectral length, and finite values.

Main defaults (all available via `--help`):

| Setting | Default |
|---|---|
| Optimizer | SGD, momentum 0.0 |
| Initial learning rate | 0.01 |
| Batch size | 128 |
| Iterations | 2,000 optimizer updates |
| LR schedule | `MultiStepLR`, multiply by 0.25 at iterations 500, 1000, and 1500 |
| Base channels / CBAM reduction | 8 / 16 |
| Spectral length | 8192 |

Training log every 50 iterations by default. Intermediate checkpoints are saved every 100 iterations as full training state (`MASCNet_iterXXXXXX.pth`); the final file `MASCNet_final.pth` is a plain `state_dict` compatible with `model.load_state_dict`.

## Loading the final weights

```python
import torch
from model import MASCNet

model = MASCNet().eval()
state = torch.load("runs/mascnet/MASCNet_final.pth", map_location="cpu")
model.load_state_dict(state)

raw = torch.randn(1, 1, 8192)
with torch.no_grad():
    corrected = model(raw)
```

If the model was trained with a non-default `--base-channels` or `--reduction`, pass the same values to `MASCNet(...)`.

## Notes

- BatchNorm is used, so training requires batch size of at least 2; evaluation/inference can use batch size 1.
- No data or pretrained weights are included in this directory.
- See the repository [README](../README.md) for the overall project scope, citation, and license.
