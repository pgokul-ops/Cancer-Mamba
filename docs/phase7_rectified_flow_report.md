# Phase 7 Report: Class-Conditional 3D Latent Rectified Flow (`A5`)

## 1. Overview and Formulation

Phase 7 evaluates **single-stage class-conditional 3D latent rectified flow** (`A5`) against **class-conditional 3D latent diffusion** (`A4`, Phase 6) and all prior baselines (`A0_v2`, `A0-R`, `A1`, `A2`, `A3-R`, `A3`) under matched architecture, training, latent-space, and sampling-NFE budgets on **Tesla T4**.

In `src/generators/rectified_flow.py` (`RectifiedFlow3D`), we implement straight-path conditional flow matching with the convention $t=0$ as standard Gaussian noise and $t=1$ as normalized real training latent $z_{\text{data}}$:
$$z_t = (1 - t)\, z_{\text{noise}} + t\, z_{\text{data}}, \qquad v_{\text{target}} = z_{\text{data}} - z_{\text{noise}}, \qquad t \sim \mathcal{U}(0, 1).$$
The velocity field $v_\theta(z_t, t, y)$ is trained by minimizing $\mathbb{E}_{t, z_{\text{noise}}, z_{\text{data}}}[\|v_\theta(z_t, t, y) - v_{\text{target}}\|_2^2]$. Sampling integrates $dz/dt = v_\theta(z, t, y)$ from $t=0$ to $t=1$ using explicit **Euler-50** (50 network function evaluations, matching `A4` DDIM-50) as the primary downstream sampler, with **Heun** integration also implemented and benchmarked. No iterative reflow (2-rectified flow) was performed.

---

## 2. Shared Backbone and Matched Protocol

- **Backbone:** `LatentUNet3D` (`src/generators/latent_unet3d.py`), **683,816** trainable parameters, operating on `(B, 8, 10, 10, 10)` normalized VAE posterior-mean latents (`base_channels=32`, `channel_mults=(1, 2)`, GroupNorm + SiLU, sinusoidal continuous-time embedding + binary outcome class embedding).
- **Frozen Autoencoder & Normalizer:** Reuses the five fold-specific `SpatialVAE3D` checkpoints (`runs/phase5_vae/fold_{0..4}/vae_fold_{f}.pt`), training-only latents (`latents_fold_{f}.pt`), and training-only normalizers (`latent_norm_fold_{f}.json`).
- **Generator Training:** Five independent models trained from scratch (`4,000` optimizer steps, `batch_size=16`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `EMA=0.999`, `max_grad_norm=1.0`, `AMP=True`, `gen_seed = 4000 + fold`).
- **Patient-Level Leakage Prevention:** Each fold generator uses only eligible labelled training volumes from its corresponding fold (`verify_no_leakage` asserted zero overlap with `val` patients).
- **Nested Dataset Expansion:** Using `aug_seed = 5000 + fold` and Euler-50, 7 class-balanced synthetic blocks matching each fold's real class counts $(n_0, n_1)$ were generated so `A5_x2 ⊂ A5_x4 ⊂ A5_x8`.
- **Downstream Classifier:** Canonical `TinyCNN3D` (`73,097` parameters, `batch_size=4`, `480` optimizer steps, `AdamW(lr=1e-3, wd=1e-4)`, `BCEWithLogitsLoss(pos_weight=0.6)`, `ResumableShuffleSampler`, `AMP=True`, seeds `[42, 100, 200]`).

---

## 3. Unit and Integration Tests

`python -m pytest -q` passes **11/11** tests, including `test_rectified_flow_math_ode_and_resume` in `tests/test_ov_augment.py`, verifying:
- Straight-path endpoints ($t=0 \to z_{\text{noise}}$, $t=1 \to z_{\text{data}}$) and target velocity $z_{\text{data}} - z_{\text{noise}}$.
- Exact constant-field integration for both Euler and Heun, and improved accuracy of Heun on a linear time-varying field ($dz/dt = 2t$).
- Deterministic generation from a fixed `torch.Generator` seed.
- Finite gradients, EMA updates, and `DiffusionTrainer` checkpoint recovery.

---

## 4. Five-Fold Generator Results & Quality / Memorization Audit

All five fold-specific `RectifiedFlow3D` models converged smoothly with zero NaN/Inf values in latents or decoded volumes (`runs/phase7_flow/all_folds_flow_summary.json`):

| Fold | $n_{\text{real}}$ | $n_{\text{synth}}$ (`8x`) | Train Time (s) | Train Peak VRAM (MB) | Gen Time (s) | Final Loss | `r2r_nn` | `s2r_nn` | `s2s_nn` | Near-Dup Rate | Real Class Sep | Synth Class Sep |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 131 | 917 | 88.67 | 87.30 | 10.83 | 0.9705 | 111.93 | 111.61 | 112.61 | 0.00 | 19.28 | 9.43 |
| 1 | 131 | 917 | 86.53 | 87.30 | 10.93 | 0.9238 | 110.04 | 112.09 | 111.73 | 0.00 | 18.81 | 8.84 |
| 2 | 116 | 812 | 90.15 | 87.30 | 9.76 | 0.9450 | 110.97 | 110.29 | 107.88 | 0.00 | 18.49 | 8.82 |
| 3 | 136 | 952 | 87.22 | 87.30 | 11.38 | 0.9471 | 110.08 | 109.81 | 111.50 | 0.00 | 18.08 | 8.40 |
| 4 | 122 | 854 | 89.25 | 87.30 | 11.11 | 0.9194 | 110.80 | 112.35 | 109.89 | 0.00 | 19.62 | 9.38 |

**Audit Observations:**
- Synthetic-to-real nearest-neighbor distances (`s2r_nn = 109.81–112.35`) closely match real-to-real nearest-neighbor distances (`r2r_nn = 110.04–111.93`), with `0.00` near-duplicate rate across all 5 folds.
- Latent standard deviation is well calibrated (`0.933–0.961` vs `1.000` real), and decoded CT intensities remain within `[0, 1]` (`mean ~ 0.470–0.523`, `std ~ 0.218–0.252`).
- Class conditioning produces consistent, non-exaggerated latent centroid separation (`8.40–9.43` vs `18.08–19.62` real).
- Fold-0 representative axial/coronal/sagittal slices are saved in `runs/phase7_flow/a5_class_slices_fold0.{png,pdf}`.

---

## 5. Sampling Efficiency Benchmark (Tesla T4)

Benchmarked on Fold 0 (`runs/phase7_flow/pilot/pilot_report.json`) with matching batch sizes and frozen `SpatialVAE3D` decoder:

| Sampler | Steps | NFE | Latent (ms/vol) | Decode (ms/vol) | E2E (ms/vol) | Throughput (vols/s) | Peak VRAM (MB) | `nan_steps` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A4_DDIM` | 5 | 5 | 1.65 | 16.37 | 18.02 | 55.50 | 1644.84 | 0 |
| `A4_DDIM` | 10 | 10 | 3.04 | 14.58 | 17.62 | 56.76 | 1675.09 | 0 |
| `A4_DDIM` | 20 | 20 | 6.35 | 14.71 | 21.06 | 47.49 | 1675.09 | 0 |
| `A4_DDIM` | 50 | 50 | 14.21 | 14.70 | 28.90 | 34.60 | 1676.84 | 0 |
| `A5_Euler` | 5 | 5 | 1.56 | 14.77 | 16.33 | 61.24 | 1675.09 | 0 |
| `A5_Euler` | 10 | 10 | 3.13 | 14.73 | 17.86 | 55.98 | 1676.84 | 0 |
| `A5_Euler` | 20 | 20 | 5.69 | 14.94 | 20.63 | 48.48 | 1675.09 | 0 |
| `A5_Euler` | 50 | 50 | 13.58 | 14.63 | 28.20 | 35.46 | 1676.84 | 0 |
| `A5_Heun` | 5 | 10 | 2.80 | 14.71 | 17.51 | 57.09 | 1675.09 | 0 |
| `A5_Heun` | 10 | 20 | 5.39 | 14.64 | 20.03 | 49.91 | 1676.84 | 0 |
| `A5_Heun` | 25 | 50 | 12.74 | 14.82 | 27.56 | 36.29 | 1675.09 | 0 |

At matched NFE=50, `A5_Euler` (`28.20` ms/vol, `35.46` vols/s) and `A5_Heun` (`27.56` ms/vol, `36.29` vols/s) match `A4_DDIM` (`28.90` ms/vol, `34.60` vols/s), while `A5_Euler` at 5 NFE achieves stable `decoded_std = 0.2363` (`61.24` vols/s).

---

## 6. Downstream Classification Results (3 Seeds × 5 Folds)

From `runs/cumulative_summary.csv` and `runs/phase7_flow/phase7_analysis_results.json`:

| Config | Mean Fold ROC-AUC | Pooled OOF ROC-AUC | Per-Seed OOF AUCs `[42, 100, 200]` | PR-AUC | Balanced Acc | F1 | Sensitivity | Specificity | Brier | 5-Fold Train (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` (`1x`) | 0.5568 ± 0.0777 | 0.5580 ± 0.0600 | `[0.5893, 0.4889, 0.5959]` | 0.6748 | 0.5173 | 0.6653 | 0.7259 | 0.3086 | 0.2906 | 64.87 |
| `A4_x2` | 0.5849 ± 0.0611 | 0.5416 ± 0.0390 | `[0.5259, 0.5128, 0.5860]` | 0.6453 | 0.5407 | 0.7387 | 0.8593 | 0.2222 | 0.2508 | 52.71 |
| `A4_x4` | 0.5793 ± 0.0478 | 0.5366 ± 0.0124 | `[0.5350, 0.5498, 0.5251]` | 0.6643 | 0.5482 | 0.7823 | 0.9852 | 0.1111 | 0.2526 | 53.19 |
| `A4_x8` | 0.5869 ± 0.0594 | 0.5649 ± 0.0345 | `[0.6033, 0.5547, 0.5366]` | 0.6656 | 0.5173 | 0.7216 | 0.8370 | 0.1975 | 0.2495 | 53.26 |
| `A5_x2` | 0.5296 ± 0.0477 | 0.5084 ± 0.0174 | `[0.4922, 0.5062, 0.5267]` | 0.6311 | 0.5136 | 0.7161 | 0.8296 | 0.1975 | 0.2886 | 52.37 |
| `A5_x4` | 0.5798 ± 0.0563 | 0.5265 ± 0.0277 | `[0.4979, 0.5531, 0.5284]` | 0.6403 | 0.5395 | 0.6903 | 0.7333 | 0.3457 | 0.2770 | 52.09 |
| `A5_x8` | 0.5906 ± 0.0341 | 0.5232 ± 0.0393 | `[0.5111, 0.4914, 0.5671]` | 0.6342 | 0.5185 | 0.6642 | 0.7037 | 0.3333 | 0.2981 | 52.69 |

---

## 7. Paired Patient-Level Bootstrap Comparisons ($B = 5{,}000$, $N = 72$)

### Primary Comparisons (`A5` vs `A4`, BH-FDR across 3 tests)
| Comparison | $\Delta$ Pooled OOF ROC-AUC | Boot SE | 95% Bootstrap CI | Exploratory $p$ | BH-FDR $q$ |
|---|---:|---:|---|---:|---:|
| `A5_x2 vs A4_x2` | -0.0332 | 0.0509 | `[-0.1317, 0.0661]` | 0.5072 | 0.7608 |
| `A5_x4 vs A4_x4` | -0.0102 | 0.0381 | `[-0.0850, 0.0663]` | 0.7868 | 0.7868 |
| `A5_x8 vs A4_x8` | -0.0417 | 0.0592 | `[-0.1582, 0.0737]` | 0.4944 | 0.7608 |

### Secondary Comparisons (`A5` vs `A0_v2`, `A0-R`, `A1`, `A3`, BH-FDR across 12 tests)
| Comparison | $\Delta$ Pooled OOF ROC-AUC | 95% Bootstrap CI | Exploratory $p$ | BH-FDR $q$ |
|---|---:|---|---:|---:|
| `A5_x2 vs A0_v2` | -0.0497 | `[-0.1792, 0.0798]` | 0.4452 | 0.9532 |
| `A5_x4 vs A0_v2` | -0.0316 | `[-0.1370, 0.0694]` | 0.5620 | 0.9532 |
| `A5_x8 vs A0_v2` | -0.0348 | `[-0.1435, 0.0812]` | 0.5552 | 0.9532 |
| `A5_x2 vs A0-R_x2` | -0.0159 | `[-0.1437, 0.1072]` | 0.7936 | 0.9532 |
| `A5_x4 vs A0-R_x4` | +0.0027 | `[-0.1172, 0.1172]` | 0.9532 | 0.9532 |
| `A5_x8 vs A0-R_x8` | -0.0132 | `[-0.1287, 0.1024]` | 0.8184 | 0.9532 |
| `A5_x2 vs A1_x2` | -0.0255 | `[-0.1521, 0.0928]` | 0.6804 | 0.9532 |
| `A5_x4 vs A1_x4` | +0.0115 | `[-0.1068, 0.1258]` | 0.8472 | 0.9532 |
| `A5_x8 vs A1_x8` | -0.0244 | `[-0.1365, 0.0850]` | 0.6556 | 0.9532 |
| `A5_x2 vs A3_x2` | +0.0022 | `[-0.1021, 0.1018]` | 0.9516 | 0.9532 |
| `A5_x4 vs A3_x4` | +0.0066 | `[-0.0555, 0.0693]` | 0.8384 | 0.9532 |
| `A5_x8 vs A3_x8` | -0.0195 | `[-0.1533, 0.1218]` | 0.7972 | 0.9532 |

No statistically detectable difference is observed between `A5` rectified flow and `A4` latent diffusion or any prior baseline (`all BH-FDR q >= 0.76`).

---

## 8. Compute Requirements & Cleanup

- **Hardware:** Tesla T4 (`14.56` GB VRAM), PyTorch `2.14.1+cu130`.
- **Compute Units:** Starting Phase 7 balance was `196.00` units; ending balance is `193.64` units (**`2.36` units** total consumed across pilot, 5-fold flow training/generation, smoke check, and 45-run classifier matrix, well within the `20.0` unit budget).
- **Session Cleanup:** `ova-phase7-t4` terminated cleanly; `colab --auth adc sessions` reports 0 active sessions.

---

## 9. Limitations and Failure Modes

1. **Small Cohort ($N = 72$ patients):** Paired bootstrap SEs (`0.032–0.071`) yield wide 95% CIs (`±0.06–0.13`), so modest effect sizes cannot be resolved.
2. **Single Generator Seed per Fold:** Each fold uses one generator training seed (`4000 + fold`), capturing downstream classifier-seed variability (`[42, 100, 200]`) rather than full generator-training variability.
3. **Cross-Validation Dependence:** Out-of-fold predictions share training cohorts across folds and are not 45 independent clinical observations.
4. **Single-Stage Flow:** Without iterative reflow, `A5` trajectories may retain curvature, though `Euler-50` and `Heun-25 (50 NFE)` produced stable, zero-NaN latents.

---

## 10. Exportable Artifacts

- **Flow Checkpoints & Nested Latents:** `runs/phase7_flow/fold_{0..4}/flow_fold_{f}.pt`, `latents_a5_fold_{f}.pt`, `manifest_a5_x{2,4,8}.{json,csv}`.
- **Downstream Matrix:** `runs/phase7_matrix/A5_x{2,4,8}_s{42,100,200}/` (plus isolated `runs/phase7_matrix/smoke/`).
- **Analysis & Figures:** `runs/phase7_flow/phase7_analysis_results.json`, `runs/cumulative_summary.{csv,json}`, and `runs/phase7_flow/figures/fig{1..6}_*.{png,pdf}`.

