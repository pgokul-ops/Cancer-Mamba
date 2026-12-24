# Phase 10A Report: CT Physical Coverage, Scan Timing, Patient Weighting & Fold-0 Audit

## 1. Physical Crop Reconstruction & Coverage (`runs/phase10a/phase10a_audit_results.json`)

Using `src/data/crop_geometry.py` and `Cancer-Mamba/preprocessing/resampling.py`, we mapped the `80 × 80 × 80` (`1.5 × 1.5 × 3.0 mm` = `120 × 120 × 240 mm`) center crop back onto all **159** eligible original DICOM volumes (`72` patients):
- **Exact Numerical Reproduction (Verified):** Re-running `reconstruct_volume_from_dicom` + `standardize_volume` reproduced all 159 stored `.pt` tensors with `repro_max_abs_diff_overall = 0.0`.
- **Scan-Field Coverage (Verified):** Mean = **`6.47%`** (`min 2.09%`, `max 20.05%`).
- **Body-Foreground Coverage (`HU > -500`, Verified):** Mean = **`12.86%`** (`min 5.15%`, `max 31.06%`). Thus **~87.1% of the patient's body foreground** falls outside the `120 × 120 × 240 mm` center crop.
- **Tumour Masks & Local Review:** No tumour segmentation masks exist in `Cancer-Mamba/DATA/`. De-identified axial/coronal/sagittal overlays for all 159 volumes (`runs/phase10a/overlays/P001..P072/vol_*.png`) and an outcome-blinded review sheet (`runs/phase10a/anatomical_review_sheet.csv`) were generated locally.

---

## 2. Scan Selection, Contrast & Timing Audit (`runs/phase10a/volume_audit_deidentified.csv`)

- **Series Roles & Chest/Lung Contamination (Verified):** Across the 159 eligible volumes: `primary_routine: 98`, `contrast_enhanced_general: 23`, `delayed: 16`, `lung_window: 13`, `chest_std: 5`, `non_contrast: 4`. **`18 / 159` (`11.3%`)** are chest or lung-window series rather than abdominopelvic soft-tissue scans; `0` localizers (`<=5` slices) were included.
- **Contrast & Slice Spacing (Verified):** `95 / 159` volumes record a `ContrastBolusAgent` in the DICOM header; `64` have none recorded. `SimpleITK.ImageSeriesReader` flagged non-uniform slice spacing / missing slices in multiple series (maximum nonuniformity up to `46.75`).
- **Timing Uncertainty (Verified Limitation):** `17 / 72` patients have `> 1` study (`Study Date`), and `45 / 72` have `> 1` volume (up to `12`). `ClinicalData101515.csv` contains no diagnosis, surgery, or treatment dates, so whether scans are pre-treatment baseline or post-treatment cannot be verified from the available clinical table.

---

## 3. Patient Weighting Under `A0_v2` (`480` Steps = `1,920` Draws)

Because `ResumableShuffleSampler` samples uniformly over *volumes* rather than *patients*:
- Single-volume patients receive **`14–16` training draws**, whereas a 12-volume patient receives **`158–199` draws** (`>12×` higher effective weight).
- **Class-Balance Shift (Verified):** Patient-level positive rate is **`62.07%–63.16%`** across folds, whereas the volume-weighted training positive rate is **`70.69%–77.10%`**.

---

## 4. Fold 0 vs Folds 1–4 (`runs/phase10a/phase10a_audit_results.json`)

| Fold | Val Patients (`+`/`-`) | Mean Vols/Pat | Multi-Study Pats | Chest/Lung Pats | Val Body-FG Cov | Unseen Train Sites (`TSS`) | Consistently Misranked Pats (20 seeds) |
|---:|---|---:|---:|---:|---:|---|---:|
| **0** | `15 (9/6)` | 1.87 | 4 | **5 (`33.3%`)** | 0.1418 | **`["30"]`** | **7 / 19** |
| 1 | `15 (9/6)` | 1.87 | 1 | 3 | 0.1246 | `[]` | 2 / 19 |
| 2 | `14 (9/5)` | 3.07 | 4 | 2 | 0.1108 | `[]` | 4 / 19 |
| 3 | `14 (9/5)` | 1.64 | 3 | 4 | 0.1236 | `[]` | 2 / 19 |
| 4 | `14 (9/5)` | 2.64 | 5 | 3 | 0.1336 | `[]` | 4 / 19 |

Fold 0 concentrates **7 of the 19 consistently misranked patients** across 20 seeds, has the highest proportion of validation patients with chest/lung series (`5/15`), and contains a tissue source site (`TSS=30`) completely absent from its training fold.

---

## 5. Statistical Report Corrections

1. **Permutation Test (`runs/phase9/`):** The 99-permutation null distribution used 1 fixed classifier seed (`seed=42`). Only the matched fixed-seed test (`obs_s42 = 0.5893`, `p = 0.030`) is a matched test; the comparison against the 20-seed `A0_v2` mean (`0.5665`, `p = 0.090`) is **unmatched** and is formally marked as such.
2. **29-Feature Logistic Regression:** Verified (`scripts/experiments/audit_phase9_baselines_and_cal.py`) that `LogReg` (`0.6189` Pooled OOF AUC) extracted features from the **exact same `80^3` cropped `.pt` tensors** as `TinyCNN3D`, not the original full CT scans.

---

## 6. Candidate Preprocessing Representations (`P0`, `P1`, `P2`)

- **`P0` (Historical):** `80^3` center crop at `1.5 × 1.5 × 3.0 mm` (`120 × 120 × 240 mm`, `12.86%` mean body-foreground coverage).
- **`P1` (Body-Bounding-Box Aspect-Preserving):** Crop to `HU > -500` body bounding box and isotropically resample + pad to `80^3`. Preserves `100%` of available body coverage at a **median effective isotropic spacing of `5.50 mm` (`3.35–8.99 mm`)** (`~7.4×` in-plane downsampling from `0.74 mm`), trading fine spatial detail for full anatomical coverage.
- **`P2` (Anatomically Targeted Abdominopelvic):** Not feasible without external organ/pelvis landmark or tumour segmentation models (no masks or landmarks exist on disk).

**Proposed Matched Baseline Experiment (Pending Approval):** Compare `P0` vs `P1` (with and without excluding the `18` `chest_std`/`lung_window` series, and with patient-balanced vs volume-uniform sampling) using canonical `TinyCNN3D` (`480` and `960` steps, `20` seeds, `A0` only) before any further augmentation experiments.

