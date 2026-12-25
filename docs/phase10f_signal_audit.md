# Phase 10F: Acquisition Metadata vs Valid Foreground Image Content Signal Audit

**Scope:** Local CPU only. Frozen `v3` manifest (`87` series, `72` patients, `5` original folds). No Colab allocation, CNN retraining, augmentation, generator training, cohort edits, or `Cancer-Mamba` modifications.  
**Artifacts:**
- [`runs/phase10f/phase10f_results.json`](../runs/phase10f/phase10f_results.json)
- [`runs/phase10f/patient_features_deidentified.csv`](../runs/phase10f/patient_features_deidentified.csv)
- [`runs/phase10f/patient_oof_predictions_deidentified.csv`](../runs/phase10f/patient_oof_predictions_deidentified.csv)
- Script: [`scripts/experiments/run_phase10f.py`](../scripts/experiments/run_phase10f.py)

---

## 1. Reproduction & Audit of Phase 10B Logistic Regression

Re-running [`scripts/experiments/run_phase10b_logreg.py`](../scripts/experiments/run_phase10b_logreg.py) reproduced the archived pooled OOF ROC-AUCs exactly:
- **`P0`:** `0.4230` (mean fold `0.4407`, Brier `0.2788`, PR-AUC `0.5695`)
- **`P1`:** `0.5679` (mean fold `0.5333`, Brier `0.2471`, PR-AUC `0.6439`)

**Implementation audit:**
- **Features:** `extract_simple_features` extracts `30` features (`5` global stats/thresholds, `7` percentiles, `8` `[0,1]` histogram bins, `2` gradient stats, `8` `40×40×40` octant means) over the **entire `80³` cube including zero-padding**.
- **Splits & regularization:** No patient overlap, no outcome-derived features, and no globally fitted transforms (`StandardScaler` and inner 3-fold `StratifiedKFold` C-selection `[0.01, 0.1, 1.0, 10.0]` with `class_weight="balanced"` fit on training folds only).
- **Unequal patient weighting:** Training fit on **series-level** rows (`87` rows), giving the `15` patients with `2` series `2×` weight relative to the `57` single-series patients before averaging predicted probabilities at evaluation.

---

## 2. Frozen Phase 10F Protocol (`N = 72` Patient-Level Rows, `P1`)

- **Aggregation:** One row per patient prior to fitting (numeric features averaged across `1` or `2` series; categoricals by mode).
- **Pipeline:** Training-only `SimpleImputer(strategy="median")` + `StandardScaler()` for numerics; `OneHotEncoder(handle_unknown="ignore", min_frequency=3)` for categoricals; fixed `LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)` across `M1, M2, M3`.
- **Feature sets:**
  - **`M0`:** Training-fold positive-class prevalence only.
  - **`M1` (Acquisition & preprocessing geometry only):** `pixel_spacing_x_mm` (`0` missing), `dz_median_mm`, `z_span_mm`, `n_slices`, `eff_iso_mm`, `pad_frac_80cube`, `series_count`, `any_repaired_stack`, `contrast_recorded` (`52` recorded vs `20` missing — missing is *not* treated as confirmed absence), `manufacturer` (`GE MEDICAL SYSTEMS: 51`, `SIEMENS: 18`, `Philips: 2`, `Imatron: 1`), `kernel` (`15` raw tags, rare `< 3` collapsed on training fold).
  - **`M2` (Valid foreground image content only, `vol > 0.0`):** `fg_mean`, `fg_std`, `fg_skew`, `fg_kurt`, `fg_q10`, `fg_q50`, `fg_q90`, `fg_iqr`, `fg_grad_mean`, `fg_grad_std` (excludes zero-padding and explicit geometry/metadata).
  - **`M3` (`M1 + M2`):** Combined features.

---

## 3. Patient-Level Evaluation & Comparison vs `B11` (480 Steps, 20 Seeds)

| Model | Within-Fold AUC | Pooled OOF AUC | Brier | Avg Precision | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0`** (Prevalence) | `0.5000` | `0.4778` | `0.2346` | `0.6150` | `0.5000` | `0.5000` | `0.5000` | `0.5000` | `0.5000` |
| **`M1`** (Metadata only) | `0.5720` | `0.5391` | `0.2665` | `0.6787` | `0.4630` | `0.4815` | `0.4889` | `0.8222` | `0.6444` |
| **`M2`** (Image content only) | `0.6543` | `0.6420` | `0.2322` | `0.7071` | `0.5926` | `0.7407` | `0.5778` | `0.6444` | `0.7111` |
| **`M3`** (`M1 + M2`) | `0.6091` | `0.6156` | `0.2472` | `0.7105` | `0.6111` | `0.4630` | `0.5111` | `0.7556` | `0.7333` |
| **`B11` (20-seed mean)** | `0.5692 ± 0.0395` | `0.5264 ± 0.0198` | — | — | — | — | — | — | — |
| **`B11` (20-seed avg pred)** | `0.5885` | `0.5449` | `0.2475` | `0.6468` | `0.5185` | `0.4815` | `0.4667` | `0.8667` | `0.6444` |

### Stratified Paired Patient Bootstrap (`5,000` Resamples, Conditional on Fitted Models & Fixed Splits)

| Contrast | Within-Fold Δ (95% CI) | Pooled OOF Δ (95% CI) |
|---|---|---|
| **`M3 - M1` (Primary)** | **`+0.0370`** (`[-0.0741, +0.1481]`) | **`+0.0765`** (`[-0.0198, +0.1695]`) |
| `M2 - M1` | `+0.0823` (`[-0.1070, +0.2716]`) | `+0.1029` (`[-0.0741, +0.2708]`) |
| `M2 - M0` | `+0.1543` (`[+0.0062, +0.3025]`) | `+0.1642` (`[+0.0276, +0.2992]`) |
| `M1 - M0` | `+0.0720` (`[-0.0679, +0.2078]`) | `+0.0613` (`[-0.0646, +0.1905]`) |
| `M3 - B11_20seed_avg` | `+0.0206` (`[-0.1358, +0.1770]`) | `+0.0708` (`[-0.0650, +0.2074]`) |

### Leave-One-Fold-Out (LOFO) Sensitivity
- **`M3 - M1`:** within-fold Δ ranges from `+0.0053` (omit Fold 0) to `+0.0606` (omit Fold 3); pooled Δ ranges from `+0.0467` (omit Fold 4) to `+0.1005` (omit Fold 1).
- **`M2 - M1`:** within-fold Δ ranges from `+0.0317` (omit Fold 1) to `+0.1414` (omit Fold 3); pooled Δ ranges from `+0.0767` (omit Fold 1) to `+0.1301` (omit Fold 3).

---

## 4. Matched Global Label-Null Diagnostic (`999` Within-Fold Permutations for `M3 - M1`)

Refitting both `M1` and `M3` pipelines on `999` patient-level within-fold label permutations (seed `2026`, `468.1s`):
- **Observed within-fold Δ (`M3 - M1`):** `+0.0370`
- **Null distribution:** mean `+0.0022 ± 0.0672`, 5th–95th percentile `[-0.0988, +0.1156]`
- **Permutation p-values:** `p_one_sided_ge = 0.256`, `p_two_sided_abs = 0.522`
- *(Global label-null diagnostic only, not a formal conditional independence test of image features given metadata.)*

---

## 5. Decision Answers

1. **Is acquisition metadata alone competitive with image features?** Yes: `M1` (`0.5720` within-fold, `0.5391` pooled) performs comparably to `TinyCNN3D` `B11` (`0.5692` 20-seed mean within-fold, `0.5264` pooled; `0.5885` / `0.5449` for 20-seed averaged predictions), though `M2` foreground features achieved a higher point estimate (`0.6543` / `0.6420`, not independently validated).
2. **Does adding image features (`M3`) improve on metadata alone (`M1`), and how uncertain is it?** The point estimate is slightly positive (`+0.0370` within-fold, `+0.0765` pooled), but uncertainty is wide (`95%` CI `[-0.0741, +0.1481]` within-fold) and indistinguishable from the 999-permutation null (`p = 0.256`).
3. **Is the conclusion dependent on one fold?** No: `M3 - M1` and `M2 - M1` remain positive across all 5 LOFO omissions, though omitting Fold 0 reduces `M3 - M1` within-fold Δ to `+0.0053`.
4. **Is the corrected baseline informative enough for an augmentation study?** **No.** With `N = 72` patients, `TinyCNN3D` (`B11`) indistinguishable from acquisition metadata (`M1`), and `M3 - M1` indistinguishable from the label-permutation null, the current experimental setup cannot reliably distinguish augmentation methods. Phase 8C remains paused.

