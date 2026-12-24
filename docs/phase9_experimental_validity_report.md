# Phase 9 Diagnostic Report: Experimental Validity, Predictive Signal & Baseline Stability Audit

## Executive Summary

Phase 9 audited the entire OV-Augment / Cancer-Mamba experimental pipeline before any further augmentation experiments. **We identified two Verified Defects and four Observed Limitations** that explain why previous augmentation experiments (Phases 3–8B) exhibited high variance and inconclusive results:

1. **Verified Defect — Severe Preprocessing FOV Truncation:** `standardize_volume` (`1.5 × 1.5 × 3.0 mm`, `80 × 80 × 80` center crop) retains only **`120 × 120 × 240 mm`** out of median `380 × 380 × 435 mm` CT scans (**`6.47%`** mean physical volume; **`100%`** of all 159 volumes clipped at X/Y boundaries).
2. **Verified Defect — Severe Overfitting & Uncalibrated Cross-Fold Logit Offsets:** `TinyCNN3D` memorizes the `N ≈ 57–58` training patients (`Train AUC = 0.8146 → 0.9814` across `480 → 1,920` steps) while outer validation stagnates (`0.5665 → 0.5610`, Brier `0.2960 → 0.3501`, worse than the `0.2346` trivial prevalence predictor).
3. **Rule-Out — Implementation Nondeterminism:** Repeated identical runs on Tesla T4 (Fold 0 & Fold 1) are **100% bitwise reproducible** (`max_abs_weight_diff = 0.0`, `max_abs_prob_diff = 0.0`), ruling out CUDA nondeterminism as the cause of instability.

---

## 1. Dataset & Label Audit (`runs/phase9/phase9_data_preproc_audit.json`)

- **Cohort & Labels:** `92` patients on disk; `72` eligible under `label_v2` (`159` CT volumes, `1–12` volumes/patient, median `2.0`; `17` patients with `>1` study); `20` excluded due to censoring `< 1825` days or missing OS.
- **Verification:** `0` censoring-before-5-year violations, `0` `label_v2` mismatches against `ClinicalData101515.csv`, `0` patient overlaps across `folds_v1.json`, and `0` near-duplicate volumes (`min` within-patient pairwise MAE = `0.0847`).
- **Acquisition Heterogeneity:** `4` CT manufacturers across the 159 eligible volumes (`GE MEDICAL SYSTEMS: 91`, `SIEMENS: 60`, `Philips: 4`, `Imatron: 4`), raw in-plane spacing `0.521–0.977 mm` (median `0.742 mm`), and slice thickness median `5.0 mm`.

---

## 2. Preprocessing Information-Loss Audit

- **Mechanism (`Cancer-Mamba/preprocessing/resampling.py`):** Resamples to `(1.5, 1.5, 3.0) mm` (`median` resampled grid `253 × 253 × 145` voxels) and applies `crop_or_pad_3d` to `(80, 80, 80)` (`120 × 120 × 240 mm`).
- **Measured Loss:** Mean physical volume retained = **`6.47%`** (`min 2.09%`, `max 20.05%`); **`100.0%` (`1.0`)** of volumes have soft tissue clipped at the X/Y crop boundaries. Lateral pelvic/abdominal anatomy (ovaries/adnexa, pelvic sidewalls, omentum, liver/spleen) is systematically discarded.
- *(Note: `pydicom` and `SimpleITK` are not installed in the `OV-Augment` conda environment, so raw DICOM slice re-rendering was skipped; all physical FOV measurements were computed directly from the cached `.pt` metadata `original_shape` and `original_spacing`.)*

---

## 3. Deterministic Execution Audit (`runs/phase9/determinism_audit.json`)

Repeated identical `A0_v2` runs (`seed=42`, `480` steps, Tesla T4) on Fold 0 (`AUC = 0.3333`) and Fold 1 (`AUC = 0.7222`) with `torch.use_deterministic_algorithms(False)` and `(True, warn_only=True)`:
- `init_sha_match = True`, `final_sha_match = True`, `max_abs_weight_diff = 0.0`, `max_abs_prob_diff = 0.0`, `max_abs_loss_diff = 0.0` in all 4 comparisons. **Implementation nondeterminism is ruled out.**

---

## 4. 20-Seed Baseline Stability & Train-vs-Eval Analysis (`runs/phase9/phase9_gpu_analysis.json`)

100 trajectories (`20` seeds × `5` folds) evaluated at `480`, `960`, and `1,920` steps (`300` checkpoints):

| Budget | Pooled OOF AUC (Mean ± SD) | Median `[min, max]` (IQR) | Mean Fold AUC | Train AUC | Train Loss | Val Brier |
|---:|---:|---|---:|---:|---:|---:|
| 480 | `0.5665 ± 0.0440` | `0.5603 [0.4889, 0.6551]` (`0.0556`) | `0.6016 ± 0.0540` | `0.8146` | `0.4075` | `0.2960` |
| 960 | `0.5886 ± 0.0371` | `0.5807 [0.5276, 0.6790]` (`0.0433`) | `0.6373 ± 0.0325` | `0.8941` | `0.3470` | `0.3113` |
| 1920 | `0.5610 ± 0.0383` | `0.5516 [0.5070, 0.6354]` (`0.0512`) | `0.6210 ± 0.0408` | `0.9814` | `0.2002` | `0.3501` |

- **Per-Fold Pathology (`480` steps, 20 seeds):** Fold 0 = **`0.3352 ± 0.1021`** (`[0.1111, 0.5741]`), Fold 1 = **`0.8259 ± 0.1211`**, Fold 2 = `0.5278 ± 0.0859`, Fold 3 = `0.7500 ± 0.1323`, Fold 4 = `0.5689 ± 0.0811`. Fold 0 is systematically inverted across seeds and budgets (`0.2972` at `1,920` steps), while every fold exhibits `0.08–0.13` SD across seeds.
- **Code Definition of "Consistently Misranked" (`scripts/experiments/run_phase10a_audit.py`):** A patient is flagged as consistently misranked across the 20 classifier seeds at `480` steps if `(true_label == 1 and mean_prob_20seeds < 0.45) or (true_label == 0 and mean_prob_20seeds > 0.65)`.

---

## 5. Patient-Level Label Permutation Test (`N = 99` Permutations, `480` Steps)

Using within-fold patient-level label permutation preserving patient grouping and fold class counts with a **single fixed classifier seed (`seed=42`)**:
- **Empirical Null (`N=99`, `seed=42`):** Pooled OOF ROC-AUC = **`0.4958 ± 0.0510`** (`[0.3416, 0.6082]`), Mean Fold = `0.5010`.
- **Matched Fixed-Seed Finite-Permutation $p$-value:** Against the matched `seed=42` observed `A0_v2` run (`0.5893`): **`p = 0.030`** (`(1 + 2)/100`). *(Note: any comparison of the `seed=42` single-seed null against the 20-seed mean is unmatched and therefore omitted here.)*
- **Caveat:** Exchangeability is imperfect due to multi-manufacturer acquisition differences and single-seed variance.

---

## 6. Simple Feature Baselines & Representation Analysis

### Simple Whole-Volume Baselines (`runs/phase9/phase9_baselines_cal_fairness.json`)
Trained on 29 intensity/gradient/2×2×2-pooling features with training-only scaling and inner-CV hyperparameter selection:
- **`LogReg`:** Mean Fold = `0.6363`, **Pooled OOF = `0.6189`**, PR-AUC = `0.7266`, Brier = `0.2360`.
- **`RandomForest`:** Mean Fold = `0.6452`, Pooled OOF = `0.5737`, PR-AUC = `0.7114`, Brier = `0.2373`.
- **`LinearSVM`:** Mean Fold = `0.5941`, Pooled OOF = `0.5712`, PR-AUC = `0.6895`, Brier = `0.2450`.
- All three simple baselines outperform `TinyCNN3D` (`0.5665` 20-seed mean, Brier `0.2960`).

### Penultimate-Layer Embeddings (`seed=42`, `480` steps)
- In **4 of 5 folds** (Folds 0, 1, 2, 4), `TinyCNN3D` penultimate embeddings separate **CT manufacturer (`GE` vs `SIEMENS` centroid L2 = `1.91, 2.07, 2.10, 2.34`) more strongly than survival class (`L2 = 0.65, 1.71, 1.70, 1.19`)**.

---

## 7. Evaluation, Calibration & Augmentation Fairness

- **Pair-Count-Weighted vs Pooled OOF AUC (`A0_v2`):** At `480, 960, 1920`, pair-weighted within-fold AUC (`0.5570, 0.6434, 0.5741`) tracks mean-fold AUC (`0.5568, 0.6469, 0.5814`) closely, whereas pooled OOF AUC drops at `960`/`1920` (`0.6000, 0.5420`) due to cross-fold logit offsets.
- **Paired Augmentation Deltas:** Even with identical classifier seeds, paired `(Method - A0_v2)` deltas vary widely across seeds (`std_delta = 0.041–0.088`, e.g., `A1_x8 - A0` at `480`: `[-0.0214, +0.0823, -0.0922]`). Additionally, `A1` used only a single `aug_seed` per fold.

---

## 8. Ranked Root Causes & Classification

| Rank | Finding | Classification | Supporting Evidence |
|---:|---|---|---|
| 1 | **Severe center-crop FOV truncation (`6.47%` volume retained, `100%` X/Y boundary clipping)** | **Verified Defect** | `.pt` metadata across all 159 volumes (`380×380×435 mm` $\to$ `120×120×240 mm`). |
| 2 | **Small-sample overfitting & uncalibrated cross-fold logit drift** | **Verified Defect** | 20-seed `Train AUC = 0.9814` vs `Val AUC = 0.5610`, Brier `0.3501 > 0.2346` trivial baseline. |
| 3 | **Scanner/manufacturer confounding in CNN embeddings** | **Observed Limitation** | `GE vs SIEMENS` centroid L2 (`1.91–2.34`) exceeds survival class L2 (`0.65–1.71`) in 4/5 folds. |
| 4 | **Small cohort ($N=72$ patients) & Fold-0 inversion (`0.3352`)** | **Observed Limitation** | 20-seed Fold-0 mean `0.3352` vs Fold-1 `0.8259`; permutation `p = 0.090` for 20-seed mean. |
| 5 | **Single `A1` generation seed & single `G0` prior seed** | **Observed Limitation** | Phase 8B showed `gen_std ~ 0.04–0.05`; paired `A1 - A0` delta `std = 0.088`. |
| 6 | **Tumor-specific signal resides outside central `120×120 mm` box** | **Untested Hypothesis** | `LogReg` on `80^3` gets `0.6189`, suggesting global intensity/texture carries some signal; full-FOV or body-crop (`roi_mode='body_crop'`) remains untested. |

---

## 9. Recommended Corrective Actions (Prior to Any Phase 8C/Further Augmentation)

1. **Fix Preprocessing FOV:** Re-evaluate `roi_mode="body_crop"` or isotropic full-abdomen/pelvis resampling (retaining `>90%` of body FOV instead of `6.47%`) in a controlled preprocessing ablation before running any new augmentation sweeps.
2. **Replace/Regularize `TinyCNN3D`:** Use stronger regularization / lower-capacity or pretrained-feature / multi-window models with training-side inner-CV early stopping and fold-wise logit centering/calibration.
3. **Harmonize Acquisition Differences:** Account for manufacturer/spacing covariates (`GE` vs `SIEMENS`) and report simple whole-volume `LogReg` alongside deep models.

---

## 10. Compute Cost & Artifacts

- **Compute:** Tesla T4; balance `179.30 -> 175.12` (**`4.18` units** spent vs `15.0` unit budget); `colab --auth adc sessions` confirms **0 active sessions**.
- **Artifacts:** `scripts/experiments/{audit_phase9_data_and_preproc,audit_phase9_baselines_and_cal,run_phase9_gpu_diagnostics,analyze_phase9}.py`, `runs/phase9/{phase9_data_preproc_audit,phase9_baselines_cal_fairness,determinism_audit,phase9_gpu_analysis}.json`, `runs/phase9/stability_20seed/`, `runs/phase9/permutations/`, `runs/phase9/embeddings_s42/`, and `runs/phase9/figures/fig{1..4}_*.{png,pdf}`.

