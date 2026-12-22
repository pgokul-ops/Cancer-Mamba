# Compatibility and Dataset Audit (Cancer-Mamba -> OV-Augment)

**Source Repository**: `/home/gokul-p/Project/Cancer-Mamba` (read-only; unmodified)  
**Audit Date**: 2026-12-22

## 1. Verified Dataset Statistics (from `data/processed/patient_index.json` & `data/splits/folds_v1.json`)

| Metric | Verified Value | Notes |
|---|---|---|
| Total patients | `92` | Matches expected `~92` |
| Total processed CT volumes | `203` | Matches expected `~203` |
| Eligible 5-year survival patients (`label_v2 != None`) | `72` (`45` pos, `27` neg) | Matches expected `72` |
| Eligible 5-year survival volumes | `159` | Matches expected `159` |
| Unlabeled patients (excluded from supervised training) | `20` (`44` volumes) | Never assigned fabricated labels |
| Volume tensor shape & dtype | `(1, 80, 80, 80)`, `torch.float32` | Normalized to `[0.0, 1.0]` |

### Five-Fold Patient-Stratified Splits (`data/splits/folds_v1.json`)

| Fold | Total Patients | `label_v2` Positive | `label_v2` Negative | Unlabeled |
|---|---:|---:|---:|---:|
| Fold 0 | 19 | 9 | 6 | 4 |
| Fold 1 | 19 | 9 | 6 | 4 |
| Fold 2 | 18 | 9 | 5 | 4 |
| Fold 3 | 18 | 9 | 5 | 4 |
| Fold 4 | 18 | 9 | 5 | 4 |
| **Total** | **92** | **45** | **27** | **20** |

## 2. Reused Cancer-Mamba Components & Provenance

| Component | Source in Cancer-Mamba | Target in OV-Augment | Modifications / Notes |
|---|---|---|---|
| `TinyCNN3D` | `models/tiny_cnn3d.py` | `src/models/tiny_cnn3d.py` | Ported verbatim (`73,097` trainable params; `1->8->16->32->64`) |
| Patient-level volume loader | `datasets/volume_dataset.py` | `src/data/dataset.py` | Preserves `label_v2` filtering, `folds_v1.json` alignment, adds manifest & leakage checks |
| Patient-level evaluation | `evaluation/metrics.py` | `src/evaluation/metrics.py` | Preserves mean-logit pooling; adds Brier score and per-volume/per-patient export |
| Baseline CNN config | `configs/baseline_cnn.yaml` | `configs/baseline_a0.yaml` | Preserves `AdamW(lr=1e-3, wd=1e-4)`, `BCEWithLogitsLoss(pos_weight=0.6)`, `AMP`, `batch_size=4`; adds fixed optimizer update budget |
| Processed volumes & splits | `data/processed/`, `data/splits/folds_v1.json` | Referenced read-only / staged | Immutable; never modified |

## 3. Compatibility Findings

1. **Colab Python 3.13 vs `requires-python`**: Colab VMs run Python `3.13.16`; `OV-Augment` sets `requires-python = ">=3.10"` so `pip install -e . --no-deps` works cleanly without `--ignore-requires-python` or clobbering Colab's preinstalled `torch`.
2. **Colab CLI `v0.7.4`**:
   - Global `--auth adc` must precede the subcommand (`colab --auth adc <cmd>`).
   - `colab upload` stalls on large single files (`>25 MB`), so `scripts/colab/` splits archives >25 MB into 25 MB chunks and reassembles + verifies `sha256sum -c` remotely.
   - `colab new` can return transient `503 Service Unavailable`, so provisioning uses bounded retries with backoff.
3. **Fixed Optimizer Update Budget**: To compare dataset expansion factors (`1x`, `2x`, `4x`, `8x`, `16x`) fairly without confounding by extra gradient steps, training uses a fixed `max_optimizer_steps` budget (default `480` steps $\approx 15$ epochs $\times 32$ batches/epoch at `batch_size=4` on 4 training folds $\approx 127$ volumes) rather than fixed epoch count.

