# Cancer-Mamba: Efficient State-Space Models and Generative Data Augmentation for Ovarian Medical Imaging

This repository consolidates three independent ovarian medical imaging research studies across separate Git branches, with each branch containing its respective project at the repository root:

| Branch | Study | Dataset | Primary objective |
| :--- | :--- | :--- | :--- |
| [`main`](https://github.com/pgokul-ops/Cancer-Mamba/tree/main) | **OV-Augment-US** | Ovarian Ultrasound (`ucimachinelearning/ovarian-ultrasound-image-dataset`) | 2D architecture and augmentation benchmarking (`TinyCNN2D`, `ResNet-18`, `FlatMamba2D`, `HierarchicalMamba2D`, masked pretraining) |
| [`TCIA-OV`](https://github.com/pgokul-ops/Cancer-Mamba/tree/TCIA-OV) | **Cancer-Mamba** | TCGA-OV / TCIA 3D CT | Hierarchical volumetric Mamba (`HierarchicalMamba3D`, `FlatMamba3D`, `TinyCNN3D`) and survival prediction |
| [`OV-Augment`](https://github.com/pgokul-ops/Cancer-Mamba/tree/OV-Augment) | **OV-Augment** | TCGA-OV / TCIA 3D CT | 3D conventional and generative augmentation ablations (`A0`–`A5`), preprocessing geometry repairs, and signal audits |

### Scope and Study Boundaries
- **3D CT Survival Study ([`TCIA-OV`](https://github.com/pgokul-ops/Cancer-Mamba/tree/TCIA-OV)):** Volumetric CT survival and recurrence modeling on TCGA-OV (`N=72` binary / `N=92` survival), including self-supervised 3D pretraining and Stage 5.9–7.1 pre-registered evaluations.
- **3D CT Augmentation Study ([`OV-Augment`](https://github.com/pgokul-ops/Cancer-Mamba/tree/OV-Augment)):** Controlled dataset-size and augmentation ablation (`A0`, `A0-R`, `A1`, `A2` Mixup, `A3` VAE interpolation, `A4` latent diffusion, `A5` rectified flow) with frozen `TinyCNN3D` and Phases 9–10F validity/geometry audits.
- **2D Ultrasound Study (`main`):** Native 2D architecture, augmentation, and masked-pretraining benchmark on five-class ovarian ultrasound images.
- Ultrasound classification results on `main` **do not** validate 3D CT survival prediction on `TCIA-OV` or `OV-Augment`.
- Because public ovarian ultrasound images lack patient identifiers, `main` evaluates an **exploratory image-level (derived-family-grouped) benchmark**, not unseen-patient validation.

---

## OV-Augment-US (`main` Branch Documentation)

### 1. Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision scikit-learn pandas numpy matplotlib pytest
```

### 2. Dataset Preparation (`manifest_us_v2.json`)
- Source: `ucimachinelearning/ovarian-ultrasound-image-dataset` (5 classes).
- Exact-byte deduplication (`6,876 → 2,284` unique images) followed by label-blind flip/rotation/border/translation clustering into derived source families before splitting (`manifest_us_v2.json`, SHA-256 `6dd958bcd747ca61db13b0416286449ce8645ddb4107778de55168413f605832`).
- Partition counts (`Full100` / `v2`): **1,588** real training images, **348** validation images, **348** test images (plus a **403**-image `25%` limited-train subset), with **zero source-family overlap** across splits.
- All images are resized with aspect preservation to `224×224` (`[0, 1]` grayscale for CNN/Mamba/generators; repeated to 3 channels with ImageNet normalization for `ResNet-18`). Raw images, cached tensors, and model weights are excluded from Git via `.gitignore`.

### 3. Model Architectures
- **CNN Baselines (`src/models/classifiers_2d.py`):**
  - `TinyCNN2D`: Native 2D port of `TinyCNN3D` (`1→16→32→64→64` Conv-BN-ReLU-MaxPool blocks, `60,901` params).
  - `ResNet18Classifier`: ImageNet-pretrained `ResNet-18` (`11,179,077` params).
- **2D Mamba Suite (`src/models/hierarchical_mamba_2d.py`, `src/models/flat_mamba_2d.py`):**
  - `HierarchicalMamba2D` (default `w=2, p=8, d=128`): `224×224` → `28×28` patches → `196` local `2×2` windows (`LocalWindowedMamba2D`, 2 layers) → `TokenReduction2D` (`learned_proj`) → `GlobalMamba` (2 layers) → `[mean, max]` pooling → MLP (`584,453` params).
  - `FlatMamba2D`: 4 full-sequence `MambaBlock`s over `784` raster tokens (`493,189` params).
  - Axis ablations: `hier_w1`, `hier_w5`, `hier_w10` (mask-aware partial edge windows on `28×28` without discarding pixels or leaking padding into scan/pooling), `hier_p4`, `hier_p16`, `hier_d64`, `hier_d96`, and `hier_meanpool`.
- **Self-Supervised Masked Pretraining (`src/pretraining/masked_ae_2d.py`):**
  - `HierarchicalMambaMAE2D` and `TinyCNN2DAutoencoder` (`mask_ratio=0.45`, `hybrid` random/block masking, Smooth-L1 loss on masked patches) trained strictly on the `1,588` real `TRAIN` images (`2,000` steps, seeds `42, 100, 200`).

### 4. Augmentation & Remote Execution Protocols
- **Generators (`src/generators/`):** `SpatialVAE2D` (`A3-R`, `A3` same-class different-family latent interpolation), `LatentUNet2D` shared by `LatentDiffusion2D` (`A4`, DDIM-50) and `RectifiedFlow2D` (`A5`, Euler-50).
- **Full100 Protocol:** `batch_size=32`, `400` optimizer updates (`AdamW`, `lr=0.001`, `weight_decay=0.0001`, `AMP=True`), deterministic `ResumableShuffleSampler`, seeds `[42, 100, 200]`, comparing real-only (`Full100_G0`), exact repetition (`A0R 2×`), conventional augmentation (`A1 2×`), and VAE latent interpolation (`A3 2×`, generator replicates `G0/G1/G2`).
- **Colab CLI Orchestration (`scripts/colab/run_remote.sh`):** Packages code and cached `uint8` tensors (excluding raw images/credentials), verifies SHA-256 checksums, runs detached jobs on Colab T4, tracks compute-unit consumption in `runs/compute_units_log.csv`, and terminates sessions on exit.

### 5. Corrected v2 Primary Results

#### A. `HierarchicalMamba2D` vs `FlatMamba2D` & Architecture Suite (`Full100` Real-Only, 3 Seeds on Colab T4)
| Model | Init | Params | Macro-F1 (Mean ± SD) | Acc | T4 Train Time (s) | Peak VRAM (MB) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: |
| `resnet18` | ImageNet | 11,179,077 | **0.9875 ± 0.0096** | 0.9875 | 26.41 | 600.62 |
| `hier_w5` | Scratch | 908,037 | **0.9843 ± 0.0028** | 0.9847 | 107.76 | 1,719.45 |
| `hier_w2` (default) | Scratch | 584,453 | 0.9823 ± 0.0000 | 0.9828 | 172.39 | 2,121.31 |
| `hier_p16` | Scratch | 514,949 | 0.9823 ± 0.0000 | 0.9828 | **44.11** | **555.76** |
| `hier_w10` | Scratch | 2,133,381 | 0.9804 ± 0.0037 | 0.9808 | 165.08 | 1,670.38 |
| `hier_d64` | Scratch | 190,853 | 0.9794 ± 0.0024 | 0.9799 | 128.37 | 1,083.21 |
| `hier_d96` | Scratch | 362,309 | 0.9794 ± 0.0024 | 0.9799 | 148.05 | 1,602.63 |
| `hier_meanpool` | Scratch | 518,533 | 0.9794 ± 0.0000 | 0.9799 | 168.70 | 2,120.54 |
| `flat_mamba` (`L=784`) | Scratch | 493,189 | 0.9750 ± 0.0033 | 0.9751 | 709.52 | 3,451.84 |
| `hier_w1` (`L_global=784`) | Scratch | 610,565 | 0.9739 ± 0.0062 | 0.9741 | 446.35 | 3,563.37 |
| `hier_p4` (`56×56`) | Scratch | 954,629 | 0.9719 ± 0.0088 | 0.9722 | 696.19 | 8,384.19 |
| `hier_mae_pretrain` | Masked AE | 584,453 | 0.9674 ± 0.0049 | 0.9684 | 171.03 | 2,120.50 |
| `cnn_ae_pretrain` | Masked AE | 60,901 | 0.9290 ± 0.0159 | 0.9301 | 10.58 | 387.91 |
| `tiny_cnn_2d` | Scratch | 60,901 | 0.8759 ± 0.1235 | 0.9042 | 10.62 | 392.34 |

- **Matched same-T4 primary benchmark:** `hier_w2` (`170.67s`, `2,121.35 MB` VRAM, `399.31 img/s` inference) vs `flat_mamba` (`711.44s` / **4.17× slower**, `3,451.84 MB` / **1.63× higher VRAM**, `186.55 img/s` / **2.14× slower**).
- **Masked pretraining:** `cnn_ae_pretrain` stabilized `TinyCNN2D` (`+0.0530` macro-F1 on real-only, `95% CI [+0.0318, +0.0710]`), while `hier_mae_pretrain` scored `0.9674` vs `0.9823` scratch (`−0.0150`).
- **Augmentation across `Full100`:** On high-performing from-scratch Mamba models (`0.972–0.984`) and `ResNet-18` (`0.9875`), neither `A1 2×` nor `A3 2×` improved over `100%` real training data.

Detailed reports are in [`docs/ovus_v2_cancer_mamba_suite_report.md`](docs/ovus_v2_cancer_mamba_suite_report.md), [`docs/ovus_v2_mamba2d_report.md`](docs/ovus_v2_mamba2d_report.md), and [`docs/ovus_v2_final_report.md`](docs/ovus_v2_final_report.md).

### 6. Reproducibility & Tests
Run the local unit test suite (no GPU or Colab required):
```bash
python -m pytest -q
```
