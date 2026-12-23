# Phase 8A Report: Canonical Experiment Verification & Classifier Training-Budget Ablation

## 1. Canonical Protocol Audit & Integrity Verification

We audited all **63** historical `(config × seed)` runs (**315** total fold evaluations) across Phases 2–7 (`runs/phase8a/canonical_audit_report.json`):
- **Integrity Checks:** **0** structural issues (`total_issues = 0`). Every historical configuration has 5 completed folds, 72 unique out-of-fold patients, 0 duplicates, 100% matching survival labels and fold assignments against `folds_v1.json`, `73,097` `TinyCNN3D` parameters, `480` optimizer steps, and exact dataset expansion counts.
- **Non-Canonical Historical Configurations Identified:**
  1. `A0_x1` (seed 42, Phase 2): Used `DataLoader(shuffle=True)` without `ResumableShuffleSampler` (already superseded by `A0_v2` seed 42 in Phase 4). `A0_x1` seeds `100` and `200` (Phase 3) used `ResumableShuffleSampler` and `fold_seed = seed * 100 + val_fold` (identical to `A0_v2` uninterrupted trajectories).
  2. `A5_x{2,4,8}` (seeds `42, 100, 200`, Phase 7): Used `fold_seed = seed + fold` instead of the canonical `fold_seed = seed * 100 + fold` used across Phases 3–6. In Phase 8A, `A5_x8` is re-evaluated under the canonical `fold_seed = seed * 100 + fold` at `480`, `960`, and `1,920` steps (`0.4722 ± 0.0277` at `b480` vs `0.5232 ± 0.0393` historical).

---

## 2. Trivial Reference Baselines (`runs/phase8a/trivial_baselines.json`)

Computed strictly from real training-fold patients per outer fold (never using full-cohort prevalence; PR-AUC via `sklearn.metrics.average_precision_score`):

| Reference Baseline | Pooled OOF ROC-AUC | Mean Fold ROC-AUC | PR-AUC | Brier Score | Balanced Acc | F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training-Derived Prevalence Predictor | 0.4778 | 0.5000 | 0.6150 | **0.2346** | 0.5000 | 0.7692 | 1.0000 | 0.0000 |
| Training-Derived Majority Predictor | 0.5000 | 0.5000 | 0.6250 | 0.3750 | 0.5000 | 0.7692 | 1.0000 | 0.0000 |

Notably, the fold-specific training prevalence predictor achieves a **lower Brier score (`0.2346`)** than every trained `TinyCNN3D` configuration (`0.2495–0.3343`), reflecting extreme probability overconfidence in small-sample 3D CNN training.

---

## 3. Training-Budget Ablation Design & Multi-Budget Equivalence

- **Budgets:** `480`, `960`, and `1,920` optimizer steps (`configs/training_budget_ablation.yaml`, constant `lr=0.001`, `AdamW(wd=1e-4)`, `batch_size=4`, `pos_weight=0.6`, `AMP=True`, seeds `[42, 100, 200]`, 5 folds).
- **Configurations:** `A0_v2` (`1x`), `A0-R_x8` (`8x`), `A1_x8` (`8x`), `A2_alpha02` (`1x` underlying real volumes, online per-batch Mixup: `1,920`, `3,840`, and `7,680` mixed draws at `480`, `960`, `1,920` steps), `A3_x8` (`8x`), `A4_x8` (`8x`), `A5_x8` (`8x`, canonical seed).
- **Execution:** **105** uninterrupted `1,920`-step trajectories yielding **315** evaluated checkpoints (`runs/phase8a_matrix/`). RNG states (`python`, `numpy`, `torch`, `cuda`) were snapshotted before and restored after each `480`/`960` evaluation; local equivalence testing confirmed exact `480`-step parity (`0.490387 == 0.490387`).

---

## 4. Complete Training-Budget Ablation Results (`runs/phase8a/phase8a_summary.csv`)

| Config | Budget | Eff. Passes | Mean Fold AUC | Pooled OOF AUC (Mean ± SD) | PR-AUC | Brier | Final Loss | 5-Fold Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_v2` | 480 | 15.14 | 0.5568 | 0.5580 ± 0.0600 | 0.6739 | 0.2906 | 0.4002 | 58.1 |
| `A0_v2` | 960 | 30.29 | 0.6469 | 0.6000 ± 0.0364 | 0.6962 | 0.3008 | 0.3441 | 114.6 |
| `A0_v2` | 1920 | 60.58 | 0.5820 | 0.5420 ± 0.0253 | 0.6409 | 0.3279 | 0.1753 | 227.3 |
| `A0-R_x8` | 480 | 1.89 | 0.5590 | 0.5363 ± 0.0129 | 0.6438 | 0.2956 | 0.4476 | 57.5 |
| `A0-R_x8` | 960 | 3.79 | 0.6254 | 0.5827 ± 0.0399 | 0.6797 | 0.2804 | 0.3830 | 113.4 |
| `A0-R_x8` | 1920 | 7.57 | 0.6393 | 0.5751 ± 0.0254 | 0.6701 | 0.3164 | 0.2652 | 225.4 |
| `A1_x8` | 480 | 1.89 | 0.6072 | 0.5476 ± 0.0381 | 0.6510 | 0.3075 | 0.4557 | 58.7 |
| `A1_x8` | 960 | 3.79 | 0.5911 | 0.5676 ± 0.0428 | 0.6462 | 0.2674 | 0.4136 | 115.6 |
| `A1_x8` | 1920 | 7.57 | 0.6721 | **0.6469 ± 0.0439** | **0.7320** | 0.2626 | 0.3550 | 229.8 |
| `A2_alpha02` | 480 | 15.14* | 0.5511 | 0.5421 ± 0.0405 | 0.6466 | 0.2800 | 0.4222 | 60.1 |
| `A2_alpha02` | 960 | 30.29* | 0.6163 | 0.5704 ± 0.0066 | 0.6539 | 0.2869 | 0.3768 | 118.4 |
| `A2_alpha02` | 1920 | 60.58* | 0.5852 | 0.5359 ± 0.0278 | 0.6512 | 0.3343 | 0.2843 | 234.9 |
| `A3_x8` | 480 | 1.89 | 0.5533 | 0.5427 ± 0.0269 | 0.6502 | 0.2894 | 0.4472 | 55.2 |
| `A3_x8` | 960 | 3.79 | 0.5874 | 0.5495 ± 0.0692 | 0.6623 | 0.2903 | 0.3866 | 109.1 |
| `A3_x8` | 1920 | 7.57 | 0.6326 | 0.6071 ± 0.0439 | 0.7058 | 0.2967 | 0.3033 | 217.5 |
| `A4_x8` | 480 | 1.89 | 0.5869 | 0.5649 ± 0.0345 | 0.6657 | **0.2495** | 0.4748 | 54.6 |
| `A4_x8` | 960 | 3.79 | 0.6328 | 0.5746 ± 0.0697 | 0.7056 | 0.2593 | 0.4605 | 108.0 |
| `A4_x8` | 1920 | 7.57 | 0.6094 | 0.5887 ± 0.0228 | 0.6740 | 0.2520 | 0.4486 | 215.2 |
| `A5_x8` | 480 | 1.89 | 0.5099 | 0.4722 ± 0.0277 | 0.5980 | 0.3100 | 0.4629 | 55.0 |
| `A5_x8` | 960 | 3.79 | 0.5677 | 0.5289 ± 0.0184 | 0.6771 | 0.3097 | 0.4310 | 108.8 |
| `A5_x8` | 1920 | 7.57 | 0.5440 | 0.5298 ± 0.0333 | 0.6594 | 0.3146 | 0.4063 | 216.9 |

*\*For `A2_alpha02`, `15.14 / 30.29 / 60.58` represent underlying real-volume draws (`1,920 / 3,840 / 7,680` mixed training instances).*

---

## 5. Prespecified Questions & Paired Statistical Interaction Analysis ($B = 5{,}000$, $N = 72$)

1. **Q1 (Does increasing steps improve `A0_v2`?):** `A0_v2` peaks at `960` (`+0.0420`, `95% CI [-0.0649, +0.1543]`, $q=0.6199$) and declines at `1,920` (`-0.0160`, `95% CI [-0.0989, +0.0645]`, $q=0.7096$) while training loss drops from `0.4002` to `0.1753` and Brier worsens (`0.2906 → 0.3279`) — **clear overfitting** on `1×` data.
2. **Q2 (Augmentation-by-budget interactions):** None of the 12 `(M_b - M_480) - (A0_b - A0_480)` interactions are statistically significant after BH-FDR (all $q = 0.9476$). The largest point estimate is `A1_x8` at `1,920` (`+0.1333`, `95% CI [-0.0513, +0.3203]`, exploratory $p=0.1580$).
3. **Q3 (`A4_x8` vs `A0_v2` at extended budgets):** At `960`, $\Delta = -0.0254$ ($q=0.7096$); at `1,920`, $\Delta = +0.0468$ (`95% CI [-0.0563, +0.1421]`, $q=0.6199$).
4. **Q4 (`A5_x8` vs `A4_x8` at matched budgets):** `A5_x8` trails `A4_x8` at `480` ($\Delta = -0.0927$, exploratory $p=0.0432$, $q=0.3024$), `960` ($\Delta = -0.0457$, $q=0.6199$), and `1,920` ($\Delta = -0.0590$, $q=0.6199$).
5. **Q5 (Declining generalization despite decreasing loss):** Both `1×`-volume methods (`A0_v2`, `A2_alpha02`) exhibit declining OOF ROC-AUC and worsening Brier score from `960 → 1,920` steps as training loss drops sharply (`0.344 → 0.175` and `0.377 → 0.284`). In contrast, `8×` methods (`A1_x8`, `A3_x8`, `A4_x8`) maintain higher training loss and non-declining OOF AUC through `1,920` steps.

**Interpretation:** While `480` steps (`1.89` passes on `8×` datasets) appears to undertrain `8×` augmented datasets relative to `1,920` steps (`7.57` passes), **statistical power at $N=72$ is insufficient** to confirm whether the observed `A1_x8` / `A3_x8` / `A4_x8` gains at `1,920` steps reflect genuine signal or cohort variance.

---

## 6. Cross-Fold Calibration & Why Mean Fold AUC > Pooled OOF AUC

- Across configurations, `mean_fold_roc_auc` exceeds `pooled_oof_roc_auc` by `0.02–0.06` (`runs/phase8a/phase8a_analysis_results.json`).
- **Root Cause:** Each outer fold's `TinyCNN3D` develops a **distinct logit offset** while validation class prevalence is nearly constant (`0.600–0.643`). For `A0_v2_b480`, fold mean logits span `+0.0472` (Fold 0) to `+4.6196` (Fold 3, max `13.82`), with pooled logistic calibration `intercept = 0.4715`, `slope = 0.0263`. At `1,920` steps, `A0_v2` logit dispersion worsens (`Fold 0: +3.48`, `Fold 1: +4.16`, `Fold 2: +0.41`, `slope = 0.0239`). Pooling uncalibrated probabilities across folds mixes shifted score scales, degrading pooled ranking relative to within-fold ranking.
- `A4_x8` produces the tightest logit ranges (`mean 0.04–1.72`, `slope 0.196–0.211`) and lowest Brier score (`0.2495–0.2520`).

---

## 7. Compute Cost & Artifacts

- **Compute:** Executed on **Tesla T4** (`14.56 GB` VRAM). Balance: `193.64 -> 191.05` compute units (**`2.59` units** total vs `15.0` budget). `colab --auth adc sessions` confirms **0 active sessions**.
- **Artifacts:** `configs/training_budget_ablation.yaml`, `scripts/experiments/{audit_canonical_protocol,run_phase8_budget_ablation,analyze_phase8_budget}.py`, `runs/phase8a/{canonical_audit_report,trivial_baselines,phase8a_analysis_results}.json`, `runs/phase8a/phase8a_summary.csv`, `runs/cumulative_summary.{csv,json}`, and `runs/phase8a/figures/fig{1..6}_*.{png,pdf}`.

