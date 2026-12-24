# Phase 10C: Baseline Decomposition, Cross-Fold AUC Analysis, and Verification

**Scope:** Local CPU only. No Colab allocation, new training, augmentation, checkpoint selection, or modifications to `Cancer-Mamba`.  
**Machine-Readable Artifacts:**
- [`runs/phase10c/phase10c_analysis.json`](../runs/phase10c/phase10c_analysis.json)
- [`runs/phase10c/fold_pair_tables.csv`](../runs/phase10c/fold_pair_tables.csv)
- Analysis script: [`scripts/experiments/analyze_phase10c.py`](../scripts/experiments/analyze_phase10c.py)

---

## 1. Correction to Phase 10B Interpretation & Baseline Provenance

- **20-seed Phase 9 baseline (`0.5665 ± 0.0440` at 480 steps):** Stored in `runs/phase9/stability_20seed/s{seed}_f{fold}.json` across `20` seeds (`42, 100, 200, 300..1900`).
- **3-seed `A0_v2` baseline (`0.5580 ± 0.0600` at 480 steps):** Stored in `runs/phase8a_matrix/A0_v2_b480_s{42,100,200}/` (`s42 = 0.5893`, `s100 = 0.4889`, `s200 = 0.5959`). These 3 seeds match `runs/phase9/stability_20seed/s{42,100,200}_f*.json` identically.
- **Correction applied to [`docs/phase10b_matched_baseline_report.md`](phase10b_matched_baseline_report.md):** Preserved `B00 - A0_v2 = -0.0906` (20 seeds, 480 steps), removed the unsupported claim that excluded scans caused the drop, and noted that `B00` differs simultaneously in scan selection, geometry repair, evaluation-series aggregation, and classifier retraining.

---

## 2. Artifact Inventory (20 Phase 9 Seeds × 5 Folds)

| Artifact | Availability | Notes |
|---|---|---|
| Phase 9 patient-level `val_patient_table` | `20 / 20` seeds | `runs/phase9/stability_20seed/s{seed}_f{fold}.json` |
| Historical `159`-volume logits (`volume_predictions.csv`) | **`3 / 20` seeds** (`42, 100, 200`) | `runs/phase8a_matrix/A0_v2_b480_s{42,100,200}/fold_{0..4}/` |
| Historical `480`-step checkpoints (`checkpoint_last.pt`) | **`3 / 20` seeds** (`42, 100, 200`) | `runs/phase4_mixup/A0_x1_s42_v2` (`s42`); `runs/phase3_matrix/A0_x1_s{100,200}` (`max_diff = 1e-6` vs Phase 8A) |
| Historical unmodified `P0` tensors | **`87 / 87` `v3` series** | 1-to-1 mapped via `Cancer-Mamba/data/processed/patient_index.json` |
| Repaired `v3` `P0` tensors & `B00` predictions | **`87 / 87` series, `20 / 20` seeds** | `runs/phase10b/p0_tensors/` & `runs/phase10b_matrix/B00/` |

- **Identifiable without retraining:** `H0`, `H1`, `H2`, and `H3` are **100% identifiable** for the **3 canonical seeds (`42, 100, 200`)**.
- **Missing for the remaining 17 seeds (`300..1900`):** `H1` and `H2` cannot be recovered without retraining because `runs/phase9/stability_20seed/` saved only patient-level predictions. Minimum rerun to recover them: `85` trajectories (`17` seeds × `5` folds × `480` steps on historical `159`-volume `P0` saving per-volume logits and 480-step checkpoints) — **not launched**.

---

## 3. Sequential Decomposition `H0 → H1 → H2 → H3` (480 Steps, Seeds `42, 100, 200`)

Sanity check: evaluating the frozen 480-step checkpoints (`model.eval()`) on the `87` historical `P0` tensors reproduced `H1` volume logits with max abs diff `0.0175` (CPU FP32 vs Colab AMP).

| Stage | Description | Pooled OOF AUC | Within-Fold AUC | Cross-Fold AUC |
|---|---|---:|---:|---:|
| **`H0`** | Historical classifier, `159` vols, historical `P0` | `0.5580 ± 0.0600` | `0.5569` | `0.5583` |
| **`H1`** | Same classifier, `87` `v3` vols, historical `P0` | `0.5602 ± 0.0742` | `0.5624` | `0.5597` |
| **`H2`** | Same frozen classifier, `87` `v3` vols, **repaired `P0`** | `0.4947 ± 0.0387` | `0.4883` | `0.4962` |
| **`H3`** | `B00` retrained & evaluated on repaired `v3` `P0` | `0.4642 ± 0.0136` | `0.4047` | `0.4791` |

| Seed | `H1 - H0` (Eval Selection) | `H2 - H1` (Eval Geom Repair) | `H3 - H2` (Retraining) | `H3 - H0` (Total) |
|---|---:|---:|---:|---:|
| `42` | `+0.0313` | `-0.0815` | `-0.0593` | `-0.1095` |
| `100` | `-0.0115` | `-0.0091` | `-0.0132` | `-0.0337` |
| `200` | `-0.0132` | `-0.1062` | `-0.0189` | `-0.1383` |
| **3-Seed Mean** | **`+0.0022`** | **`-0.0656`** | **`-0.0305`** | **`-0.0938`** |

**Key finding:** Evaluation-series selection (`H1 - H0 = +0.0022`) did **not** cause the performance drop. Most of the drop (`H2 - H1 = -0.0656`) occurred immediately when frozen historical classifiers trained on unmodified `P0` were evaluated on repaired `P0` tensors (a train/eval geometry shift on the 23 repaired series), with retraining (`H3 - H2 = -0.0305`) accounting for the remainder.

---

## 4. Exact Pooled OOF ROC-AUC Decomposition & 5×5 Fold-Pair Tables

Across all `N = 72` patients (`45` positive, `27` negative), every evaluation has exactly **`243` same-fold pairs**, **`972` cross-fold pairs**, and **`1,215` total pairs**. Across all configs, budgets, and 20 seeds, the exact identity:
$$\text{Pooled AUC} = 0.20 \times \text{Within-Fold Pair-Weighted AUC} + 0.80 \times \text{Cross-Fold AUC}$$
held to machine precision (`max_identity_err = 1.11e-16`).

### 4.1 20-Seed Mean Decomposition (480 and 960 Steps)

| Config | Budget | Pooled AUC | Within-Fold (Pair-Weighted) | Cross-Fold AUC |
|---|---|---:|---:|---:|
| `A0_v2` | 480 | `0.5665` | `0.5999` | `0.5581` |
| `B00` | 480 | `0.4759` | `0.4566` | `0.4807` |
| `B01` | 480 | `0.4935` | `0.4961` | `0.4929` |
| `B10` | 480 | `0.5187` | `0.5433` | `0.5126` |
| `B11` | 480 | `0.5264` | `0.5692` | `0.5157` |
| `A0_v2` | 960 | `0.5886` | `0.6350` | `0.5770` |
| `B00` | 960 | `0.4894` | `0.4898` | `0.4892` |
| `B01` | 960 | `0.5013` | `0.5325` | `0.4934` |
| `B10` | 960 | `0.5461` | `0.5898` | `0.5352` |
| `B11` | 960 | `0.5398` | `0.5831` | `0.5290` |

### 4.2 5×5 Fold-Pair Mean AUC at 480 Steps (`pos_fold` rows × `neg_fold` cols; pair counts `54, 54, 45, 45, 45` per row)

**`A0_v2` (480 steps):**
| `pos \ neg` | Fold 0 (`54`) | Fold 1 (`54`) | Fold 2 (`45`) | Fold 3 (`45`) | Fold 4 (`45`) |
|---|---:|---:|---:|---:|---:|
| **Fold 0** | **`0.3347`** | `0.5819` | `0.5244` | `0.6000` | `0.5033` |
| **Fold 1** | **`0.4667`** | `0.8259` | `0.5956` | `0.5833` | `0.5033` |
| **Fold 2** | **`0.4296`** | `0.5861` | `0.5278` | `0.5211` | `0.4311` |
| **Fold 3** | **`0.4574`** | `0.7694` | `0.6167` | `0.7500` | `0.5628` |
| **Fold 4** | **`0.4667`** | `0.7148` | `0.6411` | `0.6056` | `0.5689` |

**`B00` (480 steps):**
| `pos \ neg` | Fold 0 (`54`) | Fold 1 (`54`) | Fold 2 (`45`) | Fold 3 (`45`) | Fold 4 (`45`) |
|---|---:|---:|---:|---:|---:|
| **Fold 0** | **`0.3093`** | `0.5694` | `0.5100` | `0.5078` | `0.5422` |
| **Fold 1** | **`0.2944`** | `0.4514` | `0.4522` | `0.4378` | `0.5333` |
| **Fold 2** | **`0.3593`** | `0.5287` | `0.4633` | `0.4600` | `0.5022` |
| **Fold 3** | **`0.3907`** | `0.6009` | `0.5700` | `0.5972` | `0.6678` |
| **Fold 4** | **`0.3458`** | `0.4704` | `0.5044` | `0.4244` | `0.4922` |

**`B11` (480 steps):**
| `pos \ neg` | Fold 0 (`54`) | Fold 1 (`54`) | Fold 2 (`45`) | Fold 3 (`45`) | Fold 4 (`45`) |
|---|---:|---:|---:|---:|---:|
| **Fold 0** | **`0.5606`** | `0.5065` | `0.6356` | `0.7100` | `0.4878` |
| **Fold 1** | `0.4620` | `0.4509` | `0.5833` | `0.7533` | `0.4600` |
| **Fold 2** | `0.3574` | `0.3889` | `0.4622` | `0.4889` | `0.3189` |
| **Fold 3** | `0.3954` | **`0.3250`** | `0.6678` | **`0.8300`** | **`0.3644`** |
| **Fold 4** | `0.5509` | `0.5417` | `0.6928` | `0.7422` | `0.5678` |

**Fold 0 diagnosis:** In `A0_v2` and `B00`, Fold 0 depresses pooled AUC through **both** poor within-fold ranking (`(0,0) = 0.3347` and `0.3093`) **and** cross-fold score offsets where Fold 0 negatives receive higher predicted probabilities than positives from Folds 1–4 (`neg_fold = 0` column: `0.4296–0.4667` in `A0_v2`; `0.2944–0.3907` in `B00`). In `B11`, Fold 0 within-fold ranking improves to `0.5606`, and Fold 3 within-fold reaches `0.8300`, but cross-fold calibration offsets (e.g., Fold 3 positives vs Fold 1/4 negatives: `0.3250`, `0.3644`) dilute pooled AUC (`80%` weight on cross-fold pairs).

---

## 5. Seed Randomness & Patient Within-Fold Misranking

### 5.1 Per-Seed Paired Effects (`20` Seeds)

| Contrast | Budget | Pooled Delta (Mean ± SD, Neg) | Within-Fold Delta (Mean ± SD, Neg) | Cross-Fold Delta (Mean ± SD, Neg) |
|---|---|---:|---:|---:|
| `B11 - B01` | 480 | `+0.0329 ± 0.0431` (`4/20`) | **`+0.0731 ± 0.0688` (`2/20`)** | `+0.0228 ± 0.0391` (`6/20`) |
| `B10 - B00` | 480 | `+0.0428 ± 0.0427` (`2/20`) | **`+0.0867 ± 0.0701` (`1/20`)** | `+0.0318 ± 0.0394` (`2/20`) |
| `B11 - B01` | 960 | `+0.0386 ± 0.0224` (`0/20`) | `+0.0506 ± 0.0611` (`4/20`) | `+0.0355 ± 0.0234` (`0/20`) |
| `B10 - B00` | 960 | `+0.0567 ± 0.0483` (`2/20`) | **`+0.1000 ± 0.0543` (`1/20`)** | `+0.0459 ± 0.0521` (`4/20`) |

### 5.2 Per-Patient Within-Fold Misranked Fraction (480 Steps, 20 Seeds)

| Config | All 72 Patients (Mean / Median of Means) | Mean Across-Seed SD | Fold 0 7-Patient Subgroup (Mean ± SD) | Other 65 Patients (Mean) |
|---|---:|---:|---:|---:|
| `A0_v2` | `0.3991 / 0.3642` | `0.1955` | `0.8060 ± 0.1586` | `0.3553` |
| `B00` | `0.5396 / 0.5642` | `0.2079` | `0.8091 ± 0.1413` | `0.5106` |
| `B01` | `0.4998 / 0.5389` | `0.2116` | `0.7651 ± 0.1554` | `0.4713` |
| `B10` | `0.4519 / 0.4611` | `0.2208` | `0.5492 ± 0.2718` | `0.4415` |
| `B11` | `0.4276 / 0.3858` | `0.2236` | `0.4623 ± 0.2607` | `0.4239` |

---

## 6. Analysis Code Verification

Verified in `analyze_phase10c.py` and `tests/test_ov_augment.py`:
- **Vectorized AUC vs `sklearn.metrics.roc_auc_score` with ties:** max diff `0.0`.
- **Fast bootstrap vs reference `paired_patient_bootstrap` (500 synthetic replicates with ties & repeated patients):** exact match on `obs_cand_auc`, `obs_ref_auc`, `obs_delta`, `boot_se`, `ci_95_low`, `ci_95_high`, and `n_replicates`; `p_value_exploratory` differed by `0.004` (1/500 replicate at `~0.0` float boundary). On real `B11 vs B01` (200 replicates), all fields including `p_value_exploratory` matched (`diff = 0.0`).
- **Single-class bootstrap policy:** Resamples containing only one class are skipped (`if len(np.unique(yb)) < 2: continue`) and the realized replicate count is recorded in `n_replicates`.

