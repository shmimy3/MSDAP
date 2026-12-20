# MSDAP: MALDI Spectral Data Augmentation and Preprocessing

**Code repository:** <https://github.com/shmimy3/MSDAP>

Reference implementation of the two core neural networks in the manuscript
**"MSDAP: A Data Augmentation and Spectral Preprocessing Strategy for MALDI-TOF-MS"**:

- **Pix2Pix-1D** — a conditional, dual-branch one-dimensional GAN for spectral data augmentation;
- **MASC-Net** — an attention-enhanced one-dimensional encoder–decoder for joint denoising and baseline correction of MALDI-TOF mass spectra.

The repository contains the model definitions, loss functions, and training scripts for these two networks. It is a **core-module release**, not a complete reproduction package for every experiment in the article; see [Scope and reproducibility](#scope-and-reproducibility).

## Repository layout

| Path | Contents |
|---|---|
| [`Pix2Pix-1D/`](Pix2Pix-1D/) | Generator, PatchGAN discriminator, LSGAN objectives, training script, and module documentation |
| [`MASC-Net/`](MASC-Net/) | CBAM + multi-scale encoder–decoder, composite spectral-fidelity loss, training script, and module documentation |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`CITATION.cff`](CITATION.cff) | Machine-readable citation metadata |
| [`LICENSE`](LICENSE) | MIT License |

## Architectures

### Pix2Pix-1D (`Pix2Pix-1D/model.py`)

- **Generator** `Pix2Pix1DGenerator(noise, ideal_spectrum)`
  - ideal-spectrum branch: a four-level `UNet1D` with four max-pooling downsampling stages and four transposed-convolution upsampling stages with encoder–decoder skip concatenations;
  - noise branch: two fully connected layers followed by four one-dimensional residual blocks, producing a one-channel perturbation pattern from a Gaussian vector;
  - element-wise fusion of the two branch outputs followed by three residual refinement blocks.
- **Discriminator** `PatchGANDiscriminator1D`
  - takes the two-channel input `[ideal spectrum, candidate spectrum]`;
  - four stride-2 downsampling layers, each followed by a residual block;
  - outputs a raw local authenticity map of length `L / 16` without a squashing activation, as required by the least-squares adversarial objective.

### MASC-Net (`MASC-Net/model.py`)

- Four encoder stages and four transposed-convolution decoder stages; spectral length must be divisible by 16 (the default length 8192 is supported).
- Each encoder stage: Conv–BN–ReLU → CBAM residual block → parallel multi-scale module → Conv–BN–ReLU → max pooling.
- CBAM uses channel attention (shared MLP over average/max-pooled descriptors) followed by spatial attention (7-tap convolution over channel mean/max descriptors).
- Multi-scale module: three parallel Conv–BN–ReLU branches with kernel sizes 1, 3, and 5, whose outputs are summed.
- Every upsampling stage adds a corresponding encoder feature map through an additive skip connection. The fourth stage uses the full-resolution, pre-pooling feature map from the first encoder stage.
- A final 1×1 convolution maps the features to one output channel. The network predicts the denoised, baseline-corrected spectrum directly from the raw spectrum.

Detailed layer descriptions, loss definitions, and training settings are in the module READMEs.

## Requirements

The code targets **Python ≥ 3.9**, **PyTorch ≥ 2.0**, and **NumPy ≥ 1.24**. Training requires a CUDA-capable GPU for practical run times; CPU execution is supported by PyTorch.

The manuscript experiments were reported with CUDA 12.8, PyTorch 2.7.1+cu128, Python 3.9.21, and an NVIDIA GeForce RTX 5070 Ti (16 GB).

## Installation

Run the following commands from the repository root.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the CUDA 12.8 build reported in the manuscript, install the matching PyTorch wheel from the official index:

```bash
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
python -m pip install "numpy>=1.24"
```

## Data format

Both training scripts read NumPy `.npz` archives with a single floating-point array under the key `data`:

- shape `[N, L]`, where `L = 8192` by default;
- row `i` in each pair of archives corresponds to the same sample;
- values are assumed to be already preprocessed/normalized (for example, scaled to the range used by the experiments).

Example:

```python
import numpy as np

raw = np.load("RawData.npz")["data"]      # shape [N, 8192]
gt = np.load("GTData.npz")["data"]        # paired targets, same shape
```

No datasets, reference spectra, or pretrained weights are bundled in this repository.

## Training

### Pix2Pix-1D data augmentation

```bash
cd Pix2Pix-1D
python train.py \
    --ideal-npz /path/to/IdealData.npz \
    --target-npz /path/to/DegradedData.npz \
    --output-dir runs/pix2pix1d
```

`IdealData.npz` provides the conditional ideal spectra; `DegradedData.npz` provides their paired experimentally degraded spectra. Defaults in the script: SGD with initial learning rate 0.01 for both networks, batch size 128, 10,000 iterations, and learning rate ×0.25 at iterations 2,000/4,000/6,000/8,000. The paired L1 reconstruction term is enabled with weight `lambda_rec=100.0`, matching Eq. (2) of the manuscript; `--lambda-rec 0` disables it for an adversarial-only ablation. See [`Pix2Pix-1D/README.md`](Pix2Pix-1D/README.md).

### MASC-Net spectral preprocessing

```bash
cd MASC-Net
python train.py \
    --raw-npz /path/to/RawData.npz \
    --gt-npz /path/to/GTData.npz \
    --output-dir runs/mascnet
```

Defaults in the script: SGD with initial learning rate 0.01, batch size 128, 2,000 iterations, and learning rate ×0.25 every 500 iterations. The model predicts the corrected spectrum directly and is supervised by the manuscript's composite objective: weighted MSE + L1 for spectral fidelity, plus smoothness and peak-structure constraints. See [`MASC-Net/README.md`](MASC-Net/README.md).

Each script saves intermediate checkpoints (`--save-every`) and a final weight file. All architecture, optimizer, scheduler, and loss-weight options are listed by:

```bash
python train.py --help
```

## Scope and reproducibility

**Included in this release**

- `Pix2Pix-1D`: generator and discriminator definitions, LSGAN and paired L1 reconstruction losses, training loop, checkpoint I/O.
- `MASC-Net`: full model definition, composite multi-constraint loss, training loop, checkpoint I/O.
- Documentation, dependency list, and citation metadata.

**Not included in this release**

- Datasets or trained model weights.
- Spectral preprocessing used to construct reference/GT spectra (segmentation into 8,192-point windows, wavelet denoising, BEADS baseline correction, peak detection, normalization).
- Sparse peak-map sampling and the separate first-stage ideal-spectrum U-Net training code.
- Scripts that apply the trained Pix2Pix-1D generator to create augmented training sets.
- Baseline methods (polynomial fitting, wavelet transform, U-Net, Sim/GAN variants), the ResNet classifiers for cancer and *Phytophthora* isolate classification tasks, MSI processing/CNR analysis, and figure-generation code.
- Reproducible train/test splits and evaluation scripts for the metrics reported in the manuscript.

The two training scripts expect `.npz` files prepared by the user. Reported benchmark numbers depend on the full data and experimental pipeline and are not regenerated by this repository alone. This scope is stated so that users cite the software for what it actually contains.

## Citation

If you use this software, please cite the accompanying manuscript and this repository:

> Meibin Yang, Haoyuan Kuang, Chentao Zhang, Zhouyi Xu, Zhibin Yin, and Wei Hang. **MSDAP: A Data Augmentation and Spectral Preprocessing Strategy for MALDI-TOF-MS.** 2026.

> Meibin Yang, Haoyuan Kuang, Chentao Zhang, Zhouyi Xu, Zhibin Yin, and Wei Hang. **MSDAP: MALDI Spectral Data Augmentation and Preprocessing** (Version 0.1.0) [Computer software]. GitHub. https://github.com/shmimy3/MSDAP

The repository's software citation metadata are in [`CITATION.cff`](CITATION.cff); GitHub's **Cite this repository** menu reads this file directly. After the article is published, add its DOI and full journal reference here and in `CITATION.cff`. For a citable snapshot of the code itself, archive a tagged release (for example with Zenodo) and add the repository DOI to `CITATION.cff`.

## License

This project is released under the [MIT License](LICENSE).

## Contact

Please use GitHub Issues for questions about installing or running the code. For manuscript-related correspondence, use the contact information listed on the article.
