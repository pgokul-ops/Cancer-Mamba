# Phase 6 Report: Class-Conditional 3D Latent Diffusion (`A4`)

**Project**: OV-Augment (`TinyCNN3D`, `73,097` params, fixed `480` optimizer steps/fold)  
**Hardware**: Google Colab Pro `Tesla T4` (`14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`)  
**Total Downstream Runs**: `45` (`A4_x2`, `A4_x4`, `A4_x8` × `3` seeds `[42, 100, 200]` × `5` folds)

---

## 1. Shared Generative Backbone & Diffusion Objective

- **Backbone (`src/generators/latent_unet3d.py`):** `LatentUNet3D` (`683,816` trainable parameters) operating on normalized `(B, 8, 10, 10, 10)` VAE latents:
  - Base channels `32`, multipliers `[1, 2]` (`32` at `10³` ↔ `64` at `5³`), residual 3D conv blocks (`GroupNorm`, `SiLU`), encoder-decoder skip connections, continuous sinusoidal time embedding (`t ∈ [0, 1]`), and learned binary outcome-class embedding (`y ∈ {0, 1}`). Reusable identically in Phase 7 (Rectified Flow).
- **Diffusion Process (`src/generators/latent_diffusion.py`):** `T = 1000` timesteps, cosine noise schedule, epsilon-prediction MSE loss, EMA (`0.999`), `AdamW(lr=1e-4, wd=1e-4)`, `batch_size=16`, AMP, `50`-step deterministic DDIM (`eta=0.0`) with `z0_pred.clamp(-5.0, 5.0)` stability thresholding at high-noise steps (`sqrt(alpha_bar_999) = 4.93e-5`).

## 2. Fold-0 Inner-Split Pilot & Frozen Configuration

- **Pilot (`45` inner train / `12` inner val patients on `T4`):**
  - `2,000` steps: `train=0.3273`, `val_ema=0.3833`
  - `4,000` steps: `train=0.2696`, **`val_ema=0.2359`** (minimum region; selected and frozen)
  - `6,000–8,000` steps: `val_ema` rose to `0.3974` at `6k` (`0.2728` at `8k`) while `train` dropped (`0.2182`), indicating overfitting on `97` latent volumes.
  - Peak VRAM: `86.82 MB`; throughput: `679.5 samples/sec`; DDIM-50 + VAE decode latency: `0.0685 s/vol` (`0.548s` for 8 vols).

## 3. All-5-Fold Quality, Class-Conditioning & Memorization Audit

| Fold | Orig Train | `A4` Mean ± SD (Real Mean ± SD) | `S→R` NN L1 (`R→R` NN L1) | `A4` C0–C1 Latent RMSE (`Real`) | Near-Dup |
|---:|---:|---|---|---|---|
| 0 | 131 | `0.5162 ± 0.2673` (`0.4941 ± 0.2842`) | `0.2293` (`0.1893`) | `0.2377` (`0.1723`) | 0 |
| 1 | 131 | `0.5060 ± 0.2638` (`0.4909 ± 0.2861`) | `0.2240` (`0.1834`) | `0.2573` (`0.1627`) | 0 |
| 2 | 116 | `0.4558 ± 0.2932` (`0.4825 ± 0.2902`) | `0.2451` (`0.1860`) | `0.2242` (`0.1586`) | 0 |
| 3 | 136 | `0.4979 ± 0.2561` (`0.4895 ± 0.2848`) | `0.2198` (`0.1824`) | `0.2575` (`0.1608`) | 0 |
| 4 | 122 | `0.5158 ± 0.2601` (`0.4897 ± 0.2869`) | `0.2279` (`0.1829`) | `0.2337` (`0.1732`) | 0 |

- **Expansion Counts (Nested `2× ⊂ 4× ⊂ 8×`, `aug_seed = 5000 + fold`):** Fold 0/1: `131 → 262 / 524 / 1,048`; Fold 2: `116 → 232 / 464 / 928`; Fold 3: `136 → 272 / 544 / 1,088`; Fold 4: `122 → 244 / 488 / 976`.

## 4. Downstream Classification Results (`TinyCNN3D`, `3` Seeds `[42, 100, 200]`)

| Config | Mean Fold AUC (Seed SD) | Pooled OOF AUC (Seed SD) | Per-Seed OOF AUCs | PR-AUC | Bal. Acc | F1 | Sens | Spec | Brier | 5-Fold Train (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` (ref) | 0.5568 ± 0.0777 | 0.5580 ± 0.0600 | `[0.5893, 0.4889, 0.5959]` | 0.6748 | 0.5173 | 0.6653 | 0.7259 | 0.3086 | 0.2906 | 64.87 |
| `A4_x2` | 0.5849 ± 0.0611 | 0.5416 ± 0.0390 | `[0.5259, 0.5128, 0.5860]` | 0.6453 | 0.5407 | 0.7387 | 0.8593 | 0.2222 | 0.2508 | 52.71 |
| `A4_x4` | 0.5793 ± 0.0478 | 0.5366 ± 0.0124 | `[0.5350, 0.5498, 0.5251]` | 0.6643 | 0.5482 | 0.7823 | 0.9852 | 0.1111 | 0.2526 | 53.19 |
| `A4_x8` | 0.5869 ± 0.0594 | 0.5649 ± 0.0345 | `[0.6033, 0.5547, 0.5366]` | 0.6656 | 0.5173 | 0.7216 | 0.8370 | 0.1975 | 0.2495 | 53.26 |

## 5. Paired Patient-Level Bootstrap ($B = 5,000$, $N = 72$)

| Comparison | $\Delta$ OOF AUC | Boot SE | 95% CI | Unadjusted $p$ | BH FDR $q$ |
|---|---:|---:|---|---:|---:|
| `A4_x2 vs A0_v2` | -0.0165 | 0.0622 | `[-0.1380, +0.1054]` | 0.8096 | 0.9260 |
| `A4_x4 vs A0_v2` | -0.0214 | 0.0510 | `[-0.1254, +0.0740]` | 0.6800 | 0.9260 |
| `A4_x8 vs A0_v2` | +0.0069 | 0.0652 | `[-0.1216, +0.1342]` | 0.9260 | 0.9260 |
| `A4_x8 vs A0-R_x8` | +0.0285 | 0.0421 | `[-0.0569, +0.1091]` | 0.4932 | — |
| `A4_x8 vs A1_x8` | +0.0173 | 0.0411 | `[-0.0657, +0.0949]` | 0.6800 | — |
| `A4_x8 vs A3_x8` | +0.0222 | 0.0625 | `[-0.0968, +0.1444]` | 0.7312 | — |

## 6. Compute, Limitations & Artifacts

- **Compute & Latency:** Total Phase 6 units consumed = `1.36` units (`197.36 → 196.00`, well under `20.0`-unit cap). `4,000`-step diffusion training took `~87–91s/fold` (`90.8 MB` peak VRAM); DDIM-50 sampling took `~0.013–0.015 s/latent` (`50` NFE per sample); VAE decoding took `~0.021 s/volume`.
- **Limitations:** One fixed generator seed per fold (`4000 + fold`); `A4` samples have no anchor patient and therefore cannot preserve individual patient contribution weights; DDIM-50 samples inherit the `8×` spatial smoothing of the frozen VAE decoder.
- **Artifacts:** `runs/phase6_diffusion/` (`fold_{0..4}/diffusion_fold_*.pt`, `latents_a4_fold_*.pt`, `manifest_a4_x{2,4,8}.{json,csv}`, `phase6_summary.csv`, `phase6_bootstrap.json`), `runs/phase6_matrix/`, `runs/cumulative_summary.{csv,json}`, and PNG+PDF figures in `runs/phase6_diffusion/figures/`.

