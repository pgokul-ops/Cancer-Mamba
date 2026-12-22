# Phase 4 Report: Controlled 3D Volumetric Mixup Experiments

**Project**: OV-Augment (`TinyCNN3D`, `73,097` params, fixed `480` optimizer steps/fold)  
**Hardware**: Google Colab Pro `Tesla T4` (`14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`)  
**Total Runs**: `45` Mixup runs (`A2_alpha01/02/05` × `3` seeds `[42, 100, 200]` × `5` folds) + `5` `A0_x1_s42_v2` runs (`ResumableShuffleSampler` parity)

---

## 1. Implementation Audit & Updated Checkpoint Recovery

- **Sampler Audit (`A0_x1_s42` vs `A0_x1_s42_v2`):** Phase 2's `seed=42` baseline used PyTorch's `RandomSampler` (`0.5440` OOF AUC), whereas Phase 3 used `ResumableShuffleSampler`. To ensure identical sampling across all 3 `A0` seeds, `A0_x1_s42_v2` was rerun with `ResumableShuffleSampler` (`0.5893` OOF AUC), yielding `A0_v2` 3-seed OOF AUC = `0.5580 ± 0.0600`. Both `A0` (legacy `0.5429`) and `A0_v2` (`0.5580`) are preserved and versioned.
- **`DataLoader` RNG Isolation:** Passing `generator=torch.Generator().manual_seed(fold_seed)` to `DataLoader` prevents `DataLoader.__iter__()` from drawing from the global PyTorch RNG, preserving `Dropout(0.2)` mask parity across mid-epoch resume.
- **Checkpoint Recovery (`verify_checkpoint_recovery.py` on `Tesla T4`):** With `TinyCNN3D(dropout=0.2)`, `ResumableShuffleSampler`, `Mixup3D(alpha=0.2)`, `StepLR`, and AMP `GradScaler`:
  - Interrupted at step `16`, resumed to step `32` (`mixup_lambdas_match = True`, `scaler_scale = 65536.0`).
  - `max_weight_abs_diff = 0.0`, `max_logit_abs_diff = 0.0`. (Note: `3D MaxPool` backward `atomicAdd` on CUDA remains a potential source of minor nondeterminism in general runs.)

## 2. Mixup Configurations & Diagnostics

All three configurations applied standard linear interpolation $\tilde{x} = \lambda x_i + (1-\lambda) x_{\pi(i)}$, $\tilde{y} = \lambda y_i + (1-\lambda) y_{\pi(i)}$ with $\lambda \sim \text{Beta}(\alpha, \alpha)$ to every training batch (`batch_size=4`, `BCEWithLogitsLoss(pos_weight=0.6)`):

| Config | $\alpha$ | Same-Class Frac | Cross-Class Frac | Self-Pair Frac | $\lambda$ Mean $\pm$ SD |
|---|---:|---:|---:|---:|---:|
| `A2_alpha01` | 0.1 | 0.7133 | 0.2867 | 0.2447 | 0.4943 $\pm$ 0.4567 |
| `A2_alpha02` (primary) | 0.2 | 0.7092 | 0.2908 | 0.2463 | 0.4983 $\pm$ 0.4222 |
| `A2_alpha05` | 0.5 | 0.7040 | 0.2960 | 0.2462 | 0.5004 $\pm$ 0.3567 |

*(Self-pair fraction $\approx 0.245$ matches the theoretical expectation $1/B = 0.25$ for uniform random within-batch permutation of $B=4$.)*

## 3. Experimental Results (3 Seeds `[42, 100, 200]`, 5 Folds)

| Config | Mean Fold AUC (Seed SD) | Pooled OOF AUC (Seed SD) | Per-Seed OOF AUCs | PR-AUC | Bal. Acc | F1 | Sens | Spec | Brier | 5-Fold Train (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` | 0.5568 ± 0.0777 | 0.5580 ± 0.0600 | `[0.5893, 0.4889, 0.5959]` | 0.6748 | 0.5173 | 0.6653 | 0.7259 | 0.3086 | 0.2906 | 64.87 |
| `A2_alpha01` | 0.5864 ± 0.0740 | 0.5602 ± 0.0512 | `[0.5868, 0.5012, 0.5926]` | 0.6890 | 0.5654 | 0.7023 | 0.7481 | 0.3827 | 0.2975 | 67.40 |
| `A2_alpha02` | 0.5511 ± 0.0859 | 0.5421 ± 0.0405 | `[0.5860, 0.5062, 0.5342]` | 0.6466 | 0.5370 | 0.7471 | 0.8889 | 0.1852 | 0.2800 | 69.00 |
| `A2_alpha05` | 0.5457 ± 0.0612 | 0.5473 ± 0.0464 | `[0.5984, 0.5078, 0.5358]` | 0.6676 | 0.5136 | 0.7308 | 0.8667 | 0.1605 | 0.2837 | 68.07 |

Peak VRAM was `157.11 MB` across all configurations (~`3–4s` 5-fold Mixup overhead vs `A0_v2`).

## 4. Paired Patient-Level Bootstrap Comparisons ($B = 5,000$, $N = 72$)

### Prespecified Primary Comparisons (vs `A0_v2`)

| Comparison | $\Delta$ OOF AUC | Boot SE | 95% CI | Unadjusted $p$ | BH FDR $q$ |
|---|---:|---:|---|---:|---:|
| `A2_alpha01 vs A0_v2` | +0.0022 | 0.0244 | `[-0.0451, +0.0502]` | 0.9300 | 0.9300 |
| `A2_alpha02 vs A0_v2` | -0.0159 | 0.0371 | `[-0.0927, +0.0533]` | 0.6736 | 0.9300 |
| `A2_alpha05 vs A0_v2` | -0.0107 | 0.0481 | `[-0.1037, +0.0847]` | 0.8256 | 0.9300 |

### Retrospective Exploratory Comparisons (vs `A1_x8`, OOF AUC `0.5476`)

| Comparison | $\Delta$ OOF AUC | Boot SE | 95% CI | Unadjusted $p$ |
|---|---:|---:|---|---:|
| `A2_alpha01 vs A1_x8` | +0.0126 | 0.0388 | `[-0.0627, +0.0909]` | 0.7688 |
| `A2_alpha02 vs A1_x8` | -0.0055 | 0.0457 | `[-0.0949, +0.0847]` | 0.8864 |
| `A2_alpha05 vs A1_x8` | -0.0003 | 0.0629 | `[-0.1221, +0.1237]` | 0.9876 |

## 5. Limitations of Volumetric CT Mixup & Cumulative Summary

- **Anatomical & Clinical Limitations:** Linear voxel-space blending between unregistered patients superimposes discordant organ boundaries (ghosting artifacts) and interpolates binary survival labels; mixed volumes are strictly synthetic training regularizers, not realistic clinical CT scans.
- **Cumulative OV-Augment Comparison (`A0`, `A0-R`, `A1`, `A2`):** Across all `155` runs (`A0` `0.5429` / `A0_v2` `0.5580`, `A0-R` `0.5237–0.5363`, `A1` `0.5149–0.5476`, `A2` `0.5421–0.5602`), every configuration clusters within the near-chance band (`0.51–0.56` OOF ROC-AUC) with overlapping 95% CIs, confirming no detectable improvement over `A0` at $N=72$.
- **Compute Budget:** Total Phase 4 units consumed = `0.29` units (`199.10 → 198.81` balance, well under the `3.0`-unit cap); `0` active sessions remain.

## 6. Artifact Locations

- **Phase 4 Runs & Summary:** `runs/phase4_mixup/` (`A0_x1_s42_v2/`, `A2_alpha{01,02,05}_s{42,100,200}/`, `phase4_summary.csv`)
- **Cumulative Summary:** `runs/cumulative_summary.{csv,json}`
- **Figures (PNG + PDF):** `runs/phase4_mixup/figures/` (`roc_auc_vs_alpha`, `seed_distributions`, `calibration_comparison`, `sensitivity_specificity`, `lambda_distributions`, `cumulative_comparison`, `mixup_matched_slices`)

