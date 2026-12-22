# Phase 5 Report: Lightweight 3D Variational Autoencoder & Latent-Space Augmentation

**Project**: OV-Augment (`TinyCNN3D`, `73,097` params, fixed `480` optimizer steps/fold)  
**Hardware**: Google Colab Pro `Tesla T4` (`14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`)  
**Total Downstream Runs**: `60` (`A3-R_x2`, `A3_x2`, `A3_x4`, `A3_x8` × `3` seeds `[42, 100, 200]` × `5` folds)

---

## 1. Canonical Training Protocol Audit

- **Canonical Protocol (`v2`):** `ResumableShuffleSampler` + isolated `DataLoader(..., generator=torch.Generator().manual_seed(fold_seed))` + `TinyCNN3D(dropout=0.2)` + `AdamW(lr=1e-3, wd=1e-4)` + `BCEWithLogitsLoss(pos_weight=0.6)` + `480` steps/fold + AMP.
- **Compatibility:** `A0_v2`, `A2` (Phase 4), `A3-R`, and `A3` (Phase 5) share this exact canonical `v2` protocol. Historical `A0` (`RandomSampler`) and Phase 3 `A0-R` / `A1` (without isolated `DataLoader` generator) are preserved unmodified and versioned separately.

## 2. SpatialVAE3D Architecture & Pilot Selection

- **Architecture (`src/generators/vae3d.py`):** Fully convolutional `SpatialVAE3D` with `485,681` trainable parameters:
  - Encoder: `(B, 1, 80, 80, 80) → 16 (40³) → 32 (20³) → 64 (10³)` (`Conv3d` stride-2, `GroupNorm`, `SiLU`).
  - Latent heads: `mu`, `logvar` of shape `(B, 8, 10, 10, 10)` (`8,000` latent dims).
  - Decoder: `ConvBlock3D(8→64)` + 3× `Upsample(trilinear, 2×) + ConvBlock3D(64→32→16→16)` + `Conv3d(16→1)` + `Sigmoid`.
- **Fold-0 Inner-Split Pilot (`45` inner train / `12` inner val patients, `800` steps on `T4`):**
  - Peak VRAM: `1,138.49 MB` (`7.8%` of `T4` VRAM — no `L4` needed). Train time: `139.6s`.
  - Inner-val metrics: `MAE = 0.09945`, `MSE = 0.020814`, `PSNR = 16.859 dB`, `SSIM = 0.8601`, `KL/element = 0.63096`, `throughput = 88.79 vols/s`.
  - Zero posterior collapse: all 8 channels active (`per_channel_var` in `[0.084, 2.015]`). Configuration frozen.

## 3. Five-Fold VAE Training & Latent Infrastructure (Phases 6–7 Ready)

Each fold's `SpatialVAE3D` was trained exclusively on its eligible labeled training volumes (`800` steps, `kl_weight=0.01`, `200`-step linear warmup, `gen_seed = 3000 + fold`):

| Fold | Train Vols | MAE | PSNR (dB) | SSIM | KL / elem | Checkpoint SHA-256 (prefix) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 131 | 0.0977 | 17.10 | 0.8462 | 0.6058 | `c054ae59ca05` |
| 1 | 131 | 0.0943 | 17.33 | 0.8482 | 0.6821 | `a3cbe077fad0` |
| 2 | 116 | 0.1025 | 16.47 | 0.8456 | 0.6130 | Saved in `fold_2/` |
| 3 | 136 | 0.1042 | 16.71 | 0.8255 | 0.6205 | Saved in `fold_3/` |
| 4 | 122 | 0.0975 | 17.02 | 0.8417 | 0.6493 | Saved in `fold_4/` |

Reusable artifacts per fold (`runs/phase5_vae/fold_{0..4}/`): `vae_fold_{f}.pt`, `latents_fold_{f}.pt` `(N_train, 8, 10, 10, 10)`, `latent_norm_fold_{f}.json` (training-only per-channel mean/std), and `manifest_a3r_x2.{json,csv}` + `manifest_a3_x{2,4,8}.{json,csv}`.

## 4. Synthetic Quality & Memorization Audit (`Fold 0`, `n = 131`)

- **Integrity:** `0` NaN volumes, `0` Inf volumes, `0` near-duplicates (`L1 < 1e-3`).
- **Intensity:** Real `0.4941 ± 0.2842` vs `A3` `0.4902 ± 0.2585`.
- **Nearest-Neighbour L1 Distance:** Synthetic-to-Real NN mean `0.0829` (`min = 0.0447`), Synthetic-to-Synthetic NN `min = 0.0962`, Real-to-Real NN mean `0.1893`.

## 5. Downstream Classification Results (`TinyCNN3D`, `3` Seeds `[42, 100, 200]`)

| Config | Mean Fold AUC (Seed SD) | Pooled OOF AUC (Seed SD) | Per-Seed OOF AUCs | PR-AUC | Bal. Acc | F1 | Sens | Spec | Brier | 5-Fold Train (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` (ref) | 0.5568 ± 0.0777 | 0.5580 ± 0.0600 | `[0.5893, 0.4889, 0.5959]` | 0.6748 | 0.5173 | 0.6653 | 0.7259 | 0.3086 | 0.2906 | 64.87 |
| `A3-R_x2` | 0.5778 ± 0.0577 | 0.5240 ± 0.0480 | `[0.5086, 0.4856, 0.5778]` | 0.6535 | 0.5025 | 0.7032 | 0.8074 | 0.1975 | 0.2701 | 51.47 |
| `A3_x2` | 0.5536 ± 0.0692 | 0.5062 ± 0.0350 | `[0.4938, 0.4790, 0.5457]` | 0.6367 | 0.5049 | 0.7175 | 0.8370 | 0.1728 | 0.2725 | 51.74 |
| `A3_x4` | 0.5612 ± 0.0916 | 0.5199 ± 0.0618 | `[0.5416, 0.5679, 0.4502]` | 0.6313 | 0.5383 | 0.7132 | 0.7926 | 0.2839 | 0.2827 | 51.77 |
| `A3_x8` | 0.5533 ± 0.0250 | 0.5427 ± 0.0269 | `[0.5342, 0.5728, 0.5210]` | 0.6502 | 0.5321 | 0.6963 | 0.7556 | 0.3086 | 0.2894 | 51.34 |

## 6. Paired Patient-Level Bootstrap ($B = 5,000$, $N = 72$)

| Comparison | $\Delta$ OOF AUC | Boot SE | 95% CI | Unadjusted $p$ | BH FDR $q$ |
|---|---:|---:|---|---:|---:|
| `A3-R_x2 vs A0_v2` | -0.0340 | 0.0533 | `[-0.1381, +0.0718]` | 0.5148 | 0.6772 |
| `A3_x2 vs A0_v2` | -0.0519 | 0.0489 | `[-0.1473, +0.0447]` | 0.2932 | 0.6772 |
| `A3_x4 vs A0_v2` | -0.0381 | 0.0486 | `[-0.1369, +0.0533]` | 0.4284 | 0.6772 |
| `A3_x8 vs A0_v2` | -0.0154 | 0.0398 | `[-0.0915, +0.0623]` | 0.6772 | 0.6772 |
| `A3_x8 vs A3-R_x2` | +0.0187 | 0.0597 | `[-0.1028, +0.1298]` | 0.7620 | — |
| `A3_x8 vs A0-R_x8` | +0.0063 | 0.0413 | `[-0.0761, +0.0857]` | 0.8888 | — |
| `A3_x8 vs A1_x8` | -0.0049 | 0.0481 | `[-0.1031, +0.0854]` | 0.9116 | — |
| `A3_x8 vs A2_alpha02` | +0.0005 | 0.0432 | `[-0.0851, +0.0828]` | 0.9980 | — |

## 7. Limitations, Compute Cost & Artifacts

- **Limitations:** One fixed generator training seed per fold (`3000 + fold`) measures classifier-seed variability but not generator-training variability; `8×` spatial compression smooths fine high-frequency CT texture (`SSIM ~0.84`).
- **Compute Cost:** Total Phase 5 units consumed = `2.05` units (`199.41 → 197.36`? Wait: Phase 4 ended at `198.81` → Phase 5 ended at `197.36` = **`1.45` units** total across pilot, 5-fold VAEs, generation, and 60 classifier runs, well under the `20.0`-unit budget cap). `0` active sessions remain.
- **Artifacts:** `runs/phase5_vae/` (checkpoints, latents, normalizers, manifests, `phase5_summary.csv`, `phase5_bootstrap.json`), `runs/phase5_matrix/`, `runs/cumulative_summary.csv`, and PNG+PDF figures in `runs/phase5_vae/figures/` and `runs/phase5_vae/pilot/figures/`.

