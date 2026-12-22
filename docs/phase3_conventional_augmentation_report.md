# Phase 3 Report: Conventional Volumetric Data Augmentation & Dataset-Size Ablation

**Project**: OV-Augment (`TinyCNN3D`, `73,097` params, fixed `480` optimizer steps/fold)  
**Hardware**: Google Colab Pro `Tesla T4` (`14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`)  
**Total Runs**: `105` fold runs (`7` configurations × `3` seeds `[42, 100, 200]` × `5` folds, reusing Phase 2 `A0_x1_s42`)

---

## 1. Implementation Changes & Reproducibility Test Results

- **Resumable Deterministic Shuffled Sampler (`src/training/sampler.py`):** Added `ResumableShuffleSampler` generating deterministic per-epoch permutations from `(base_seed, epoch)` and supporting exact intra-epoch `start_sample_idx` resume.
- **Replication Control (`A0-R`) & Nested `A1` (`src/augmentation/conventional.py`, `src/data/dataset.py`):**
  - `ReplicationControlAugmentor`: zero-copy manifest replication (`2×`, `4×`, `8×`) with no duplicate `.pt` files on disk.
  - `Conventional3DAugmentor.build_nested_manifest`: nested expansion (`2× ⊂ 4× ⊂ 8×`) using `aug_seed = 1000 + fold` (separate from classifier seeds `[42, 100, 200]`), reconstructed deterministically from stored transformation parameters (`0 GB` extra disk vs `8.49 GB` projected for materialized `8×` tensors).
- **Reproducibility Test Results:**
  - Local `pytest` (`7/7` passed): verified bit-exact (`0.0` max weight diff) mid-epoch shuffled resume on CPU with `dropout=0.0`, plus `A0-R` counts, `A1` nesting, and leakage guards.
  - Remote `T4` (`verify_checkpoint_recovery.py`, `ResumableShuffleSampler`, `StepLR`, AMP `GradScaler`): `max_weight_abs_diff = 0.0`, `max_logit_abs_diff = 0.0`.
  - **Documented Limitations:** On CUDA, `3D MaxPool` backward (`atomicAdd`) and AMP FP16 reductions are nondeterministic; additionally, `DataLoader.__iter__()` draws one global PyTorch RNG `int64` per iterator start, which shifts `Dropout` masks if resumed mid-epoch. Augmentation-generation variability across different `aug_seed` values is not yet measured (held fixed at `1000 + fold`).

## 2. Verified Dataset Expansion Counts & Frozen `A1` Policy

| Fold | Orig Train (Pts / Vols) | Val (Pts / Vols) | `2×` Total Train | `4×` Total Train | `8×` Total Train |
|---:|---:|---:|---:|---:|---:|
| 0 | 57 / 131 | 15 / 28 | 262 | 524 | 1,048 |
| 1 | 57 / 131 | 15 / 28 | 262 | 524 | 1,048 |
| 2 | 58 / 116 | 14 / 43 | 232 | 464 | 928 |
| 3 | 58 / 136 | 14 / 23 | 272 | 544 | 1,088 |
| 4 | 58 / 122 | 14 / 37 | 244 | 488 | 976 |

**Frozen `A1` Augmentation Policy (on `[0, 1]`-normalized `(1, 80, 80, 80)` CT):**
- **Flipping:** Disabled (`p_flip_w = 0.0`, `p_flip_h = 0.0`) to preserve pelvic/abdominal left-right anatomical asymmetry.
- **Spatial (`bilinear`, `border` padding):** Axial rotation `±8.0°`, 3D translation `±3.0` voxels, isotropic scaling `[0.95, 1.05]`.
- **Intensity (clipped to `[0.0, 1.0]`):** Gamma `[0.92, 1.08]`, gain `[0.92, 1.08]`, bias `[-0.04, 0.04]`, Gaussian noise `std ∈ [0.0, 0.015]`.

## 3. Synthetic Sample Quality Assessment (`runs/phase3_a1_quality_qa/`)

- **Shape / Integrity:** `(1, 80, 80, 80)`, `0` NaN volumes, `0` Inf volumes, `0.0%` unchanged samples.
- **Intensity & Similarity (`n=20` Fold-0 pairs):** Original mean `0.5456 ± 0.2495` vs `A1` mean `0.5471 ± 0.2373`; mean voxel MAE `0.1300`; mean 3D SSIM `0.6912`.
- **Storage Benchmark:** Materializing `.pt` files costs `1.95 MB/vol` (`8.49 GB` for `8×` across 5 folds); deterministic reconstruction from stored parameters takes `1.691s / 20 vols` (`~85 ms/vol`) at `0 GB` extra disk.

## 4. Complete Experimental Matrix (3 Seeds `[42, 100, 200]`, 5 Folds Each)

| Config | Mean Fold AUC (Seed SD) | Fold SD | Pooled OOF AUC (Seed SD) | PR-AUC | Bal. Acc | F1 | Sens | Spec | Brier | 5-Fold Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_x1` | 0.5672 ± 0.0858 | 0.2102 | 0.5429 ± 0.0535 | 0.6513 | 0.4988 | 0.6583 | 0.7259 | 0.2716 | 0.2951 | 63.22 |
| `A0-R_x2` | 0.6085 ± 0.0121 | 0.1764 | 0.5245 ± 0.0017 | 0.6375 | 0.5556 | 0.7060 | 0.7778 | 0.3333 | 0.3103 | 64.26 |
| `A0-R_x4` | 0.5798 ± 0.0634 | 0.2038 | 0.5237 ± 0.0060 | 0.6406 | 0.5037 | 0.6490 | 0.6741 | 0.3333 | 0.3200 | 64.05 |
| `A0-R_x8` | 0.5590 ± 0.0646 | 0.2406 | 0.5363 ± 0.0129 | 0.6438 | 0.5445 | 0.6984 | 0.7556 | 0.3333 | 0.2956 | 61.10 |
| `A1_x2` | 0.5758 ± 0.0230 | 0.1942 | 0.5339 ± 0.0436 | 0.6532 | 0.5321 | 0.7241 | 0.8296 | 0.2346 | 0.2835 | 62.96 |
| `A1_x4` | 0.5188 ± 0.0410 | 0.1865 | 0.5149 ± 0.0249 | 0.6315 | 0.5062 | 0.6954 | 0.7778 | 0.2346 | 0.2923 | 65.28 |
| `A1_x8` | 0.6072 ± 0.0540 | 0.2202 | 0.5476 ± 0.0381 | 0.6510 | 0.5654 | 0.5925 | 0.5259 | 0.6049 | 0.3075 | 56.76 |

- **Per-seed Pooled OOF AUCs (`[42, 100, 200]`):**
  - `A0_x1`: `[0.5440, 0.4889, 0.5959]`
  - `A0-R_x2`: `[0.5251, 0.5259, 0.5226]`
  - `A0-R_x4`: `[0.5259, 0.5284, 0.5169]`
  - `A0-R_x8`: `[0.5226, 0.5383, 0.5481]`
  - `A1_x2`: `[0.4914, 0.5786, 0.5317]`
  - `A1_x4`: `[0.5325, 0.4864, 0.5259]`
  - `A1_x8`: `[0.5679, 0.5712, 0.5037]`

## 5. Paired Patient-Level Bootstrap Comparisons ($B = 5,000$, $N = 72$)

| Comparison | $\Delta$ OOF AUC | Boot SE | 95% CI | Exploratory $p$ |
|---|---:|---:|---|---:|
| `A0-R_x2 vs A0` | -0.0187 | 0.0688 | `[-0.1494, +0.1154]` | 0.8000 |
| `A0-R_x4 vs A0` | -0.0192 | 0.0616 | `[-0.1359, +0.1051]` | 0.7624 |
| `A0-R_x8 vs A0` | -0.0066 | 0.0421 | `[-0.0892, +0.0752]` | 0.8976 |
| `A1_x2 vs A0` | -0.0091 | 0.0557 | `[-0.1150, +0.1039]` | 0.8736 |
| `A1_x2 vs A0-R_x2` | +0.0096 | 0.0322 | `[-0.0544, +0.0732]` | 0.7888 |
| `A1_x4 vs A0` | -0.0280 | 0.0574 | `[-0.1355, +0.0878]` | 0.6424 |
| `A1_x4 vs A0-R_x4` | -0.0088 | 0.0253 | `[-0.0586, +0.0397]` | 0.7296 |
| `A1_x8 vs A0` | +0.0047 | 0.0504 | `[-0.0924, +0.1048]` | 0.9012 |
| `A1_x8 vs A0-R_x8` | +0.0112 | 0.0311 | `[-0.0501, +0.0719]` | 0.7072 |

**Interpretation:** Every 95% CI spans zero, and fold-level SD (`0.18–0.24`) dominates seed-level SD (`0.002–0.086`). Under a fixed 480-step budget on $N=72$ patients, neither `A0-R` replication nor conservative `A1` augmentation yields a detectable improvement over `A0`.

## 6. Computational Costs & Failure Modes

- **Remote T4 Wall Time:** `2m28s` (pilot + recovery) + `38m18s` (100-run matrix). Peak VRAM was `157.11 MB` across all configurations.
- **Compute Units Consumed:** `0.87` units (`199.97 → 199.10` observed account balance difference; well under the `5.0`-unit budget cap). Note that Colab reports account balance rounded to `0.01` units asynchronously, so per-experiment unit attribution is approximate.
- **Observed Failure Modes:** None in the remote Phase 3 matrix (`0/100` failures). Earlier local unit testing revealed that `DataLoader.__iter__()` consumes one global PyTorch RNG `int64` per iterator creation, shifting `Dropout` masks on mid-epoch resume.

## 7. Artifact Locations

- **Matrix Runs:** `runs/phase3_matrix/` (`A0_x1_s{100,200}`, `A0-R_x{2,4,8}_s{42,100,200}`, `A1_x{2,4,8}_s{42,100,200}`, `pilot/A1_x2_s42`) + `runs/20261222_045637_baseline_a0_5fold/`
- **Summary & Bootstrap:** `runs/phase3_analysis/phase3_summary.{csv,json}`
- **Figures (PNG + PDF):** `runs/phase3_analysis/figures/` (`roc_auc_vs_expansion`, `pr_auc_vs_expansion`, `threshold_metrics_vs_expansion`, `variability_decomposition`, `compute_costs`) and `runs/phase3_a1_quality_qa/figures/` (`a1_matched_slices`, `a1_intensity_histogram`)
- **Registry:** `runs/experiment_registry.{csv,jsonl}`

