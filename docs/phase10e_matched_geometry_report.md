# Phase 10E: Matched 2×2 Geometry-Repair Experiment & Stage A Audit Report

**Scope:** Stage A local audit + Stage B matched `2×2` experiment (`30` trajectories on Colab T4, `0.41` CU total, `<= 2` CU cap) using frozen `v3` (`87` series / `72` patients, `5` folds, seeds `42, 100, 200`, `480` steps). Diagnostic 3-seed study, not confirmatory. Phase 8C, new augmentation, and `Cancer-Mamba` edits remain paused.

---

## Stage A — Local Audit Before GPU Allocation

### 1. `H1` / `H2` Reconciliation (Seeds `42, 100, 200`)
Comparing archived AMP `volume_predictions.csv` (`H1_csv`) against fresh CPU FP32 frozen-model inference (`H1_cpu`) on the `87` `v3` historical `P0` tensors ([`runs/phase10e/phase10e_stage_a.json`](../runs/phase10e/phase10e_stage_a.json)):
- **Seed `42`:** `vol_logit_max_diff = 0.0090`, `H1_csv = 0.6206`, `H1_cpu = 0.6206` (`0` pair flips).
- **Seed `100`:** `vol_logit_max_diff = 0.0142`, `H1_csv = 0.4774`, `H1_cpu = 0.4774` (`0` pair flips).
- **Seed `200`:** `vol_logit_max_diff = 0.0175`, `H1_csv = 0.5827` (Phase 10C) vs `H1_cpu = 0.5844` (Phase 10D), `2 / 1,215` pair flips.
- Using one consistent CPU FP32 inference path (`H1_cpu` vs `H2_cpu`), the 3-seed mean `H2 - H1 = -0.0661` (`-0.0815`, `-0.0091`, `-0.1078`).

### 2. `23` Repair-Exposed Patients, `541`-Pair Split, and Leave-One-Out Influence
- **Class balance of the `23` repair-exposed patients:** **`13` positives and `10` negatives**.
- **`541` `one_changed` pairs split (`H2_cpu` vs `H1_cpu`, 3-seed mean):**
  - `pos_only_changed` (`221` pairs): `15.33` gains vs `11.67` losses (`+3.67` net gains, pooled AUC contrib **`+0.0030`**).
  - `neg_only_changed` (`320` pairs): `3.00` gains vs `67.00` losses (`-64.00` net gains, pooled AUC contrib **`-0.0527`**).
  - (`both_changed`: `130` pairs, `-20.00` net gains, `-0.0165`; `neither_changed`: `544` pairs, `0.0000`).
- **Leave-one-patient-out (LOO) without retraining:** Across all `23` exposed patients, omitting any single patient yields `H2 - H1` in **`[-0.0707, -0.0490]`** (full = `-0.0661`; **`0` sign reversals**). Top 3 influences: `P039` (`-0.0490` without), `P041` (`-0.0493` without), `P014` (`-0.0527` without).

### 3. Blinded Geometry Review of the `19` Flagged Repairs
- **Orientation reconciliation:** Across all `19` flagged series, `max_unique_iops_in_any_flagged_series = 1` (`all_single_orientation = True`, [`runs/phase10e/flagged_19_geometry_audit.csv`](../runs/phase10e/flagged_19_geometry_audit.csv)). **Phase 10D's reference to "mixed orientations" was inaccurate**; the historical `P0` artifacts arose from mixing multiple axial acquisition/reconstruction stacks (up to `3` stacks) or duplicate slice positions within a single axial orientation.
- **Selected stacks & padding shifts:** Every repaired series is a single coherent axial stack (`all_repaired_stacks_single_coherent_stack = True`). Detailed overlays (`runs/phase10e/overlays/*_detailed.png`) show large expected shifts when the frozen `v3` rule (`largest z_span, then most slices`) isolates one coherent stack (e.g., `P039_vol02`: `3` stacks → `z_mid_shift = +210.0 mm`, `pad: 0.161 → 0.493`; `P056_vol01`: `1` stack → `z_mid_shift = -32.0 mm`, `pad: 0.210 → 0.420`; `P014_vol01`: `2` stacks → `z_mid_shift = -90.0 mm`, `pad: 0.057 → 0.239`; `P041_vol02`: `3` stacks → `z_mid_shift = +22.5 mm`, `pad: 0.055 → 0.129`).

---

## Stage B — Matched `2×2` Experiment (`87` Series, Seeds `42, 100, 200`, `480` Steps)

### 1. Parity, Pairing & Artifact Verification
Verified in [`runs/phase10e/phase10e_stage_b.json`](../runs/phase10e/phase10e_stage_b.json):
- **Checkpoints & pairing:** `30 / 30` immutable `480`-step checkpoints saved (`runs/phase10e_matrix/checkpoints/`); `0 / 15` `init_weight_sha256` mismatches and `0 / 15` `draw_sequence_sha256` mismatches between `hist_p0` and `rep_p0` arms.
- **`H3_replay` vs Stage 2 `B00` (480 steps):** `max_prob_diff = 0.0`, `max_fold_auc_diff = 0.0` across all `15` `(seed, fold)` pairs.

### 2. Matched `2×2` Cell Summary (3-Seed Mean, `480` Steps)

| Cell | Train Repr | Eval Repr | Pooled OOF AUC | Within-Fold AUC | Brier | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`K0`** | `hist_p0` | `hist_p0` | `0.5202 ± 0.0202` | `0.5569` | `0.3722` | `0.3272` | `0.6234` | `0.4000` | `0.8519` | `0.6148` |
| **`K1`** | `hist_p0` | `rep_p0` | `0.4741 ± 0.0054` | `0.4623` | `0.3974` | `0.3333` | `0.5000` | `0.3333` | `0.6815` | `0.4815` |
| **`J0`** | `rep_p0` | `hist_p0` | `0.4949 ± 0.0350` | `0.4540` | `0.3603` | `0.2901` | `0.3704` | `0.3259` | `0.6444` | `0.6889` |
| **`H3_replay`** | `rep_p0` | `rep_p0` | `0.4642 ± 0.0136` | `0.4047` | `0.3664` | `0.2284` | `0.3518` | `0.3333` | `0.6074` | `0.5481` |

### 3. Paired Contrasts (5,000-Replicate Patient Bootstrap)

| Contrast | Interpretation | Mean Pooled Δ | Mean Within Δ | Seeds `42 / 100 / 200` (Pooled Δ) | Patient-Bootstrap 95% CI |
|---|---|---:|---:|---|---|
| **`H3_replay - K0`** | Matched end-to-end repair | `-0.0560` | `-0.1523` | `-0.0626 / -0.0601 / -0.0453` | `[-0.1959, +0.0843]` |
| **`K1 - K0`** | Eval repair under `hist_p0` train | `-0.0461` | `-0.0947` | `-0.0733 / -0.0354 / -0.0296` | `[-0.0904, -0.0070]` |
| **`H3_replay - J0`** | Eval repair under `rep_p0` train | `-0.0307` | `-0.0494` | `-0.0494 / -0.0412 / -0.0016` | `[-0.0697, +0.0057]` |
| **`H3_replay - K1`** | Train repair under `rep_p0` eval | `-0.0099` | `-0.0576` | `+0.0107 / -0.0247 / -0.0156` | `[-0.1526, +0.1334]` |
| **Interaction** | `(H3_replay - J0) - (K1 - K0)` | **`+0.0154`** | — | `+0.0239 / -0.0058 / +0.0280` | `[-0.0328, +0.0661]` |

**Conclusion:** Switching evaluation from `hist_p0` to `rep_p0` lowers AUC in all 3 seeds regardless of whether the model trained on `hist_p0` (`K1 - K0 = -0.0461`) or `rep_p0` (`H3_replay - J0 = -0.0307`), with no detectable interaction (`+0.0154`, 95% CI `[-0.0328, +0.0661]`). Compute spent: `0.41` CU (`0.13` failed + `0.28` `ova-p10e-sb2`), `0` active Colab sessions.

