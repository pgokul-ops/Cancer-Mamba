# Phase 10B Stage 2: Matched Baseline Comparison Report

**Project:** OV-Augment (`TinyCNN3D`, 73,097 parameters, 5-fold patient-level CV, 20 Phase 9 seeds)  
**Cohort:** `v3` frozen training-ready cohort — **87 series / 72 patients** (**earliest-available imaging**, *not* verified pretreatment CT)  
**Frozen Manifest:** [`runs/phase10b/frozen_v3_training_manifest.json`](../runs/phase10b/frozen_v3_training_manifest.json)  
- Internal `manifest_sha256`: `e44ca4f6e4d78b02610925ed3f16df668bde5c9c43d7a4aa40b9bebc17ec974d`  
- File SHA-256: `adaf84c20980db456797700fe8ecd2aa7d7ccff807f0e0708dbd18594db0fb40`  

---

## 1. Cohort, Exclusions, and Preprocessing QA

### 1.1 Frozen `v3` Cohort Summary
All 72 eligible survival-labelled patients retain 1 or 2 abdominopelvic soft-tissue CT series from their earliest available study (87 series total; 57 patients with 1 series, 15 patients with 2 series). Three large-gap series (`P002 vol 1`, `P064 vol 2`, `P071 vol 1`), chest-only series, and duplicate reconstructions were excluded prior to freezing `v3`, and 23 series with repeated slice positions underwent deterministic stack repair.

| Fold | Eval Patients (Pos / Total) | Eval Series (Pos / Total) |
|---|---|---|
| Fold 0 | 9 / 15 | 12 / 19 |
| Fold 1 | 9 / 15 | 13 / 21 |
| Fold 2 | 9 / 14 | 11 / 16 |
| Fold 3 | 9 / 14 | 10 / 15 |
| Fold 4 | 9 / 14 | 11 / 16 |
| **Total** | **45 / 72 (62.5%)** | **57 / 87 (65.5%)** |

### 1.2 Matched `P0` and `P1` Inputs
For every retained series, `P0` and `P1` were built from the **exact same selected DICOM instances in the same physical order** ([`scripts/experiments/run_phase10b_stage2_prep.py`](../scripts/experiments/run_phase10b_stage2_prep.py)):
- **`P0` (Historical centre crop):** $80^3$ voxels covering $120 \times 120 \times 240\text{ mm}$ ($1.5 \times 1.5 \times 3.0\text{ mm}$ spacing). Unchanged series matched stored historical tensors within `< 1e-6`; repaired stacks differed from historical `P0` with MAE in `[0.20296, 0.37816]`.
- **`P1` (Wider body bounding box):** Aspect-preserving largest-connected-component body bounding box resampled and padded to $80^3$. Effective isotropic spacing: median `5.375 mm` (range `[3.607, 8.989] mm`); foreground fraction after resampling: mean `0.6178`; padding fraction: mean `0.7027`.

> **Important Confounder:** Moving from `P0` to `P1` changes **both** anatomical coverage (120×120×240 mm centre crop → full body bounding box) **and** spatial resolution (~1.5×1.5×3.0 mm → ~5.38 mm isotropic). Observed differences cannot be attributed to anatomical coverage alone.

---

## 2. Protocol Pairing and Sampling Verification

All 400 trajectories (`4` configs × `20` seeds × `5` folds, uninterrupted `960`-step runs evaluated at `480` and `960` steps) were verified in [`runs/phase10b/phase10b_stage2_analysis.json`](../runs/phase10b/phase10b_stage2_analysis.json):
- **Initial weight pairing:** `0 / 100` `(seed, fold)` mismatches — `B00`, `B01`, `B10`, and `B11` shared identical `init_weight_sha256` for every `(seed, fold)`.
- **Sampler draw pairing:** `0 / 100` mismatches for `B00 == B10` (volume-uniform) and `0 / 100` mismatches for `B01 == B11` (patient-uniform).
- **Realized sampling behaviour (480 steps):**
  - Volume-uniform (`B00`, `B10`): realized positive draw rate `0.6553 ± 0.0077`; per-patient draw counts ranged from `26` to `60`.
  - Patient-uniform (`B01`, `B11`): realized positive draw rate `0.6251 ± 0.0055` (matching the 62.5% patient-level prevalence); per-patient draw counts were balanced at `33` to `34`.

---

## 3. 29-Feature Logistic Regression Baseline (`P0` vs `P1`)

Evaluated on the frozen `v3` cohort with training-only feature scaling and identical patient-level mean-logit aggregation ([`runs/phase10b/phase10b_logreg_results.json`](../runs/phase10b/phase10b_logreg_results.json)):

| Representation | Pooled OOF ROC-AUC | Mean Fold ROC-AUC | PR-AUC | Brier Score | Fold AUCs (F0..F4) |
|---|---:|---:|---:|---:|---|
| `P0` (29-feat LogReg) | `0.4230` | `0.4407` | `0.5695` | `0.2788` | `[0.3148, 0.3333, 0.4889, 0.6222, 0.4444]` |
| `P1` (29-feat LogReg) | `0.5679` | `0.5333` | `0.6439` | `0.2471` | `[0.4259, 0.6852, 0.3111, 0.6000, 0.6444]` |

---

## 4. Matched `TinyCNN3D` Results (20 Seeds × 5 Folds)

### 4.1 Summary at 480 Optimizer Steps (Primary Budget)

| Config | Pooled OOF AUC | Within-Fold AUC | PR-AUC | Brier | Train AUC | Patient Pred SD (Mean) | Fold 0 AUC | Fold 1 AUC | Fold 2 AUC | Fold 3 AUC | Fold 4 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` (hist, 159 ser) | `0.5665 ± 0.0440` | `0.6016 ± 0.0540` | `0.6696` | `0.2959` | `0.8146` | `0.2460` | `0.3352 ± 0.1021` | `0.8259 ± 0.1211` | `0.5278 ± 0.0859` | `0.7500 ± 0.1323` | `0.5689 ± 0.0811` |
| `B00` (`P0` + Vol) | `0.4759 ± 0.0250` | `0.4625 ± 0.0459` | `0.6027` | `0.3716` | `0.8772` | `0.3228` | `0.3083 ± 0.0857` | `0.4514 ± 0.1242` | `0.4633 ± 0.1220` | `0.5972 ± 0.0773` | `0.4922 ± 0.0642` |
| `B01` (`P0` + Pat) | `0.4935 ± 0.0323` | `0.5026 ± 0.0489` | `0.6219` | `0.3603` | `0.9088` | `0.3064` | `0.3546 ± 0.0844` | `0.4741 ± 0.1152` | `0.5145 ± 0.1163` | `0.6133 ± 0.1373` | `0.5567 ± 0.0795` |
| `B10` (`P1` + Vol) | `0.5187 ± 0.0280` | `0.5511 ± 0.0495` | `0.6527` | `0.3729` | `0.9685` | `0.3662` | `0.4611 ± 0.1640` | `0.4352 ± 0.0620` | `0.4550 ± 0.1085` | `0.8189 ± 0.0935` | `0.5856 ± 0.0787` |
| `B11` (`P1` + Pat) | `0.5264 ± 0.0197` | `0.5742 ± 0.0404` | `0.6599` | `0.3761` | `0.9741` | `0.3658` | `0.5602 ± 0.1290` | `0.4509 ± 0.1123` | `0.4622 ± 0.1208` | `0.8300 ± 0.0884` | `0.5678 ± 0.0890` |

### 4.2 Summary at 960 Optimizer Steps (Sensitivity Check)

| Config | Pooled OOF AUC | Within-Fold AUC | PR-AUC | Brier | Train AUC | Patient Pred SD (Mean) | Fold 0 AUC | Fold 1 AUC | Fold 2 AUC | Fold 3 AUC | Fold 4 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` (hist, 159 ser) | `0.5886 ± 0.0371` | `0.6373 ± 0.0325` | `0.6897` | `0.3117` | `0.8941` | `0.3011` | `0.3768 ± 0.1332` | `0.8356 ± 0.0746` | `0.5783 ± 0.0760` | `0.8156 ± 0.0793` | `0.5800 ± 0.0865` |
| `B00` (`P0` + Vol) | `0.4894 ± 0.0216` | `0.4970 ± 0.0448` | `0.6164` | `0.4222` | `0.9659` | `0.3889` | `0.3037 ± 0.1046` | `0.4981 ± 0.1070` | `0.4755 ± 0.1157` | `0.6822 ± 0.1169` | `0.5256 ± 0.0718` |
| `B01` (`P0` + Pat) | `0.5012 ± 0.0176` | `0.5401 ± 0.0407` | `0.6314` | `0.4057` | `0.9669` | `0.3748` | `0.3648 ± 0.0933` | `0.4787 ± 0.1056` | `0.5678 ± 0.0845` | `0.7156 ± 0.1287` | `0.5739 ± 0.0802` |
| `B10` (`P1` + Vol) | `0.5461 ± 0.0342` | `0.5956 ± 0.0318` | `0.6679` | `0.3789` | `0.9990` | `0.3932` | `0.5565 ± 0.1120` | `0.4398 ± 0.0603` | `0.4711 ± 0.0779` | `0.8755 ± 0.0670` | `0.6350 ± 0.0963` |
| `B11` (`P1` + Pat) | `0.5398 ± 0.0200` | `0.5916 ± 0.0413` | `0.6726` | `0.4011` | `0.9978` | `0.4225` | `0.5250 ± 0.1196` | `0.4565 ± 0.0734` | `0.4689 ± 0.0812` | `0.8856 ± 0.0555` | `0.6222 ± 0.0856` |

---

## 5. Prespecified Paired Contrasts & Uncertainty (5,000-Replicate Patient Bootstrap)

| Contrast | Budget | Paired Seed Delta (Mean ± SD) | Seed Delta Range `[Min, Max]` | Direction Reversals | Patient-Bootstrap 95% CI (SE) | Exploratory `p` |
|---|---|---:|---:|---:|---:|---:|
| **`B11 - B01` (Main: `P1` vs `P0` \| Pat)** | **480** | **`+0.0329 ± 0.0431`** | `[-0.0461, +0.1313]` | **`4 / 20`** | **`[-0.0458, +0.1083]` (`0.0394`)** | `0.3992` |
| `B11 - B01` (Sensitivity) | 960 | `+0.0386 ± 0.0224` | `[+0.0094, +0.0815]` | `0 / 20` | `[-0.0347, +0.1123]` (`0.0382`) | `0.3180` |
| `B01 - B00` (Pat vs Vol \| `P0`) | 480 | `+0.0176 ± 0.0427` | `[-0.0708, +0.0757]` | `7 / 20` | `[-0.0170, +0.0517]` (`0.0175`) | `0.3056` |
| `B01 - B00` (Pat vs Vol \| `P0`) | 960 | `+0.0119 ± 0.0273` | `[-0.0268, +0.0642]` | `8 / 20` | `[-0.0296, +0.0516]` (`0.0206`) | `0.5524` |
| `B10 - B00` (`P1` vs `P0` \| Vol) | 480 | `+0.0428 ± 0.0426` | `[-0.0296, +0.1625]` | `2 / 20` | `[-0.0282, +0.1113]` (`0.0357`) | `0.2248` |
| `B10 - B00` (`P1` vs `P0` \| Vol) | 960 | `+0.0568 ± 0.0483` | `[-0.0296, +0.1720]` | `2 / 20` | `[-0.0207, +0.1337]` (`0.0394`) | `0.1560` |
| `B11 - B10` (Pat vs Vol \| `P1`) | 480 | `+0.0077 ± 0.0313` | `[-0.0691, +0.0675]` | `7 / 20` | `[-0.0475, +0.0588]` (`0.0269`) | `0.7468` |
| `B11 - B10` (Pat vs Vol \| `P1`) | 960 | `-0.0063 ± 0.0416` | `[-0.0979, +0.0741]` | `8 / 20` | `[-0.0471, +0.0339]` (`0.0211`) | `0.7556` |
| Interaction `(B11-B01)-(B10-B00)` | 480 | `-0.0099 ± 0.0564` | `[-0.1230, +0.0889]` | — | `[-0.0672, +0.0465]` (`0.0293`) | `0.7488` |
| Interaction `(B11-B01)-(B10-B00)` | 960 | `-0.0182 ± 0.0532` | `[-0.1312, +0.0770]` | — | `[-0.0690, +0.0339]` (`0.0261`) | `0.4812` |
| **`B00 - A0_v2` (Cohort/Repair/Eval)** | **480** | **`-0.0906 ± 0.0405`** | `[-0.1683, -0.0338]` | **`0 / 20`** | **`[-0.1590, -0.0278]` (`0.0342`)** | `0.0080` |
| `B00 - A0_v2` (Cohort/Repair/Eval) | 960 | `-0.0992 ± 0.0460` | `[-0.2140, -0.0099]` | `0 / 20` | `[-0.1725, -0.0289]` (`0.0372`) | `0.0076` |

### Key Takeaways
1. **Main Comparison (`B11 - B01`):** Under patient-uniform sampling, `P1` (`B11`) improves mean pooled OOF ROC-AUC over `P0` (`B01`) by `+0.0329` at 480 steps (`4/20` seed reversals) and `+0.0386` at 960 steps (`0/20` seed reversals), with Fold 0 rising from `0.3546` to `0.5602` (480 steps). However, the 95% patient-level bootstrap confidence intervals span zero (`[-0.0458, +0.1083]` at 480; `[-0.0347, +0.1123]` at 960), and overall discrimination remains near chance (`0.5264`–`0.5398`).
2. **Historical `A0_v2` (20-seed Phase 9, `0.5665`) vs Matched `B00` (`0.4759`):** Across the 20 Phase 9 seeds (`runs/phase9/stability_20seed/`, distinct from the 3-seed `A0-v2` subset `[42, 100, 200]` which averaged `0.5580` in `runs/phase8a_matrix/`), `B00` had lower pooled OOF ROC-AUC than historical `A0_v2` at 480 steps (`Δ = -0.0906`, 95% CI `[-0.1590, -0.0278]`, `0/20` reversals), with Fold 1 (`0.8259 → 0.4514`) and Fold 3 (`0.7500 → 0.5972`) showing the largest differences. Because `B00` differs simultaneously in scan selection, geometry repair, evaluation-series aggregation, and classifier retraining, this overall difference cannot be attributed to the excluded scans alone (see Phase 10C decomposition).
3. **Patient-Uniform Sampling:** Balancing patient draws (`B01 - B00`, `B11 - B10`) produced small, inconsistent differences (`+0.0176` on `P0`, `+0.0077` on `P1` at 480 steps) with CIs spanning zero.
4. **Overfitting & Prediction Instability:** Across all four matched configurations, `TinyCNN3D` rapidly memorizes the training folds (`TrainAUC = 0.8772–0.9741` at 480 steps; `0.9659–0.9990` at 960 steps) while exhibiting high across-seed per-patient probability SD (`0.3064–0.4225`).

Figures are saved in `runs/phase10b/figures/`:
- [`fig1_matched_baseline_aucs.png`](../runs/phase10b/figures/fig1_matched_baseline_aucs.png) (and `.pdf`)
- [`fig2_paired_seed_deltas.png`](../runs/phase10b/figures/fig2_paired_seed_deltas.png) (and `.pdf`)
- [`fig3_per_fold_comparison.png`](../runs/phase10b/figures/fig3_per_fold_comparison.png) (and `.pdf`)
- [`fig4_patient_pred_variability.png`](../runs/phase10b/figures/fig4_patient_pred_variability.png) (and `.pdf`)

---

## 6. Compute Usage & Cleanup

Executed on Google Colab Pro Tesla T4 via `scripts/colab/run_remote.sh` (cap: `10.00` CU):
- `ova-p10b-s1` (`--smoke` + `B00`, `B01`): `5,625s`, `1.9900` CU (`175.12 → 173.13`), peak VRAM `157.11 MB`
- `ova-p10b-s2` (`B10`, `B11`): `5,567s`, `2.0400` CU (`173.13 → 171.09`), peak VRAM `157.12 MB`
- **Total Stage 2 Spend:** **`4.0300` CU** (within the 10-CU cap; 0 active sessions remaining).

---

## 7. Remaining Limitations & Stop Condition

1. **Confounded `P0 → P1` change:** `P1` changes both anatomical coverage and voxel spacing simultaneously.
2. **Timing uncertainty:** The `v3` cohort represents **earliest-available imaging**, not verified pretreatment CT.
3. **Statistical power:** At `N = 72` patients, paired patient-bootstrap SEs for `P1 - P0` are `~0.038–0.039` AUC units, limiting detection to large effects (`>= ~0.08`).
4. **Severe overfitting:** `TinyCNN3D` (73,097 params) reaches `TrainAUC ~ 0.97–1.00` on `57` training patients with near-chance OOF AUC.
5. **Stop condition:** Stage 2 is complete. Phase 8C and further augmentation/scarcity experiments remain paused pending research direction review.

