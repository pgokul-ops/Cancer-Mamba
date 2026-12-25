# Phase 10D: Repair-Effect Audit (`H1` vs `H2` and `B00` Checkpoint Inventory)

**Scope:** Local CPU only. No Colab allocation, retraining, new augmentation, cohort edits, or modifications to `Cancer-Mamba`.  
**Machine-Readable Outputs:**
- [`runs/phase10d/phase10d_analysis.json`](../runs/phase10d/phase10d_analysis.json)
- [`runs/phase10d/tensor_comparison_87.csv`](../runs/phase10d/tensor_comparison_87.csv)
- [`runs/phase10d/repair_qa_23.csv`](../runs/phase10d/repair_qa_23.csv)
- Overlays (`23` PNGs): `runs/phase10d/overlays/`
- Script: [`scripts/experiments/analyze_phase10d.py`](../scripts/experiments/analyze_phase10d.py)

---

## 1. `B00` 480-Step Checkpoint Inventory & `J0` Recoverability

- **Checked:** Seeds `[42, 100, 200]` × Folds `0..4` (`15` expected checkpoints).
- **Available locally:** **`0 / 15`** (`tmp_ckpts` were transient on the Colab VM during Stage 2 and were overwritten at `960` steps; only prediction JSONs were archived).
- **Consequence:** `J0` (frozen `B00` 480-step checkpoints evaluated on the `87` historical `P0` tensors), `H3 - J0`, and the `(H3 - J0) - (H2 - H1)` 2×2 interaction **cannot be recovered without retraining**.
- **Minimum runs required to recover `J0` (not launched):** Re-run `B00` for seeds `[42, 100, 200]` × `5` folds = **`15` trajectories** at `480` steps saving `checkpoint_last.pt`, verify `H3` parity on repaired `P0`, then evaluate frozen checkpoints on the `87` historical `P0` tensors.

---

## 2. Exact `87`-Tensor `P0` Comparison (Historical vs Repaired)

Every `v3` series was compared against its 1-to-1 historical source tensor in `Cancer-Mamba/data/processed/` by SHA-256 and voxel-wise difference:
- **Unchanged tensors:** `64 / 87` (`max_abs_diff = 0.0`, identical SHA-256). Under the same frozen historical models (`model.eval()`, CPU FP32), all `64` unchanged tensors produced **`0.0` max abs logit difference** between `H1` and `H2`.
- **Changed tensors:** `23 / 87` (`max_abs_diff = 1.0`, `MAE` in `[0.2030, 0.3782]`).
- **Reconciliation with `repaired_23`:** Exact 1-to-1 match (`unexplained_changes_outside_repaired_23 = []`, `repaired_23_with_zero_change = []`).
- **Patient-level exposure (`N = 72`):** `49` patients had `0` changed tensors, `23` patients had `1` changed tensor, and `0` patients had `2` changed tensors.

---

## 3. Ranking-Change Attribution (`H1` vs `H2`, Seeds `42, 100, 200`)

Evaluating the `15` frozen historical 480-step models on historical `P0` (`H1`) vs repaired `P0` (`H2`) on CPU FP32 gave 3-seed pooled OOF AUCs:
- Seed `42`: `0.6206 → 0.5391` (`Δ = -0.0815`)
- Seed `100`: `0.4774 → 0.4683` (`Δ = -0.0091`)
- Seed `200`: `0.5844 → 0.4765` (`Δ = -0.1078`)

Splitting all `1,215` positive–negative patient pairs (`243` within-fold, `972` cross-fold) by whether `0`, `1`, or `2` patients in the pair had a changed tensor (3-seed mean):

| Scope | Pair Group | Pairs | Mean Gains | Mean Losses | Mean Unchanged | Mean AUC Delta Contrib |
|---|---|---:|---:|---:|---:|---:|
| **All (`1,215`)** | `neither_changed` | `544` | `0.0` | `0.0` | `544.0` | **`0.0000`** |
| **All (`1,215`)** | `one_changed` | `541` | `18.3` | `78.7` | `444.0` | **`-0.0497`** |
| **All (`1,215`)** | `both_changed` | `130` | `3.3` | `23.3` | `103.3` | **`-0.0165`** |
| **Within (`243`)** | `neither_changed` | `101` | `0.0` | `0.0` | `101.0` | `0.0000` |
| **Within (`243`)** | `one_changed` | `124` | `6.7` | `22.0` | `95.3` | `-0.0631` |
| **Within (`243`)** | `both_changed` | `18` | `1.3` | `4.0` | `12.7` | `-0.0110` |
| **Cross (`972`)** | `neither_changed` | `443` | `0.0` | `0.0` | `443.0` | `0.0000` |
| **Cross (`972`)** | `one_changed` | `417` | `11.7` | `56.7` | `348.7` | `-0.0463` |
| **Cross (`972`)** | `both_changed` | `112` | `2.0` | `19.3` | `90.7` | `-0.0178` |

**Concentration:** All `23` patients with a repaired tensor (`23 / 23`) had nonzero probability shifts; the top 5 absolute 3-seed mean probability shifts (`|Δp|`) were `0.3466` (Fold 2), `0.2732` (Fold 1), `0.2500` (Fold 0), `0.2100` (Fold 4), and `0.1983` (Fold 2). Thus, the `H2 - H1` drop is distributed across the `23` repaired-tensor patients rather than driven by a single outlier.

---

## 4. Outcome-Blinded Overlay & Geometry QA for the `23` Repairs

Side-by-side axial/coronal/sagittal overlays (`runs/phase10d/overlays/*.png`) and [`runs/phase10d/repair_qa_23.csv`](../runs/phase10d/repair_qa_23.csv) show why the historical models' predictions shifted:
- Historical `P0` tensors mixed multiple acquisition stacks/orientations at repeated slice positions (producing interleaved/blurred coronal and sagittal anatomy), whereas repaired `P0` isolates a single coherent stack, shifting the physical centre and superior/inferior padding (`hist_pad_frac` vs `rep_pad_frac`, e.g., `P039_vol02`: `0.1608 → 0.4933`; `P041_vol02`: `0.0551 → 0.1288`).
- `19 / 23` repaired series were flagged by the automated QA threshold (`MAE > 0.25` or `rep_max_z_jump > 0.15`) for visual review (listed in `phase10d_analysis.json`), reflecting the substantial difference between coherent single-stack `P0` crops and the historical mixed-stack `P0` crops.

---

## 5. Stop Condition
Phase 10D is complete. Phase 8C, generator retraining, and `J0` recovery reruns remain paused pending review.

