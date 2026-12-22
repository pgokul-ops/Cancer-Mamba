# Phase 2 Report: Remote Execution Validation & A0 Baseline Establishment

**Run Directory**: `runs/20261222_045637_baseline_a0_5fold`  
**Hardware**: Google Colab Pro `Tesla T4` (`14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`)  
**Compute Consumed**: `0.03` units (`200.00 -> 199.97` across smoke test + checkpoint recovery + 5-fold A0 baseline)

## 1. Preflight Audit Summary

- **Architecture (`TinyCNN3D`)**: Exact layer-by-layer match with `Cancer-Mamba/models/tiny_cnn3d.py` (`14` parameter tensors, `73,097` trainable parameters).
- **Label & Split Preservation**: `label_v2` (`72` patients: `45` pos, `27` neg; `159` volumes), `pos_weight=0.6`, `[0.0, 1.0]` normalization, patient-level mean-logit pooling, and `data/splits/folds_v1.json` preserved exactly.
- **Training Budget Distinction (`15 epochs` vs `480 optimizer steps`)**:
  - In Cancer-Mamba, `15 epochs` at `batch_size=4` yields `495, 495, 435, 510, 465` steps across Folds 0–4 (mean = `480.0` steps).
  - OV-Augment fixes `max_optimizer_steps = 480` per fold so dataset expansion factors (`1×/2×/4×/8×`) receive identical gradient updates.
  - Constant `lr = 0.001` (`AdamW`, `scheduler = None`), so switching to optimizer steps introduces no unintended LR-schedule drift.
- **Upload Hygiene**: `ov_augment_data.tar.gz` (`128 MB`) contains only `data/processed`, `data/manifests`, and `data/splits`; zero raw DICOMs, clinical CSVs, or credentials.

## 2. Comparison with Original Cancer-Mamba Baseline

| Metric / Attribute | Cancer-Mamba Stage 2 (`20260905_163731`) | Cancer-Mamba Stage 7.1 (`tiny_cnn3d`, seed=42) | OV-Augment A0 Baseline (`20261222_045637`, seed=42) |
|---|---|---|---|
| **Architecture** | `TinyCNN3D` (`73,097` params) | `TinyCNN3D` (`73,097` params) | `TinyCNN3D` (`73,097` params) |
| **Hardware** | Local GTX 1650 (4 GB) | Colab `Tesla T4` (15 GB) | Colab `Tesla T4` (15 GB) |
| **Training Budget** | `15` epochs/fold (`435–510` steps) | `15` epochs/fold (`435–510` steps) | Fixed `480` optimizer steps/fold |
| **Evaluation Protocol** | 5-fold patient-level mean-logit | 5-fold patient-level mean-logit | 5-fold patient-level mean-logit |
| **Mean Fold Patient ROC-AUC** | `0.7052 ± 0.1474` | `0.6185` | `0.6200 ± 0.2491` |
| **Pooled OOF Patient ROC-AUC ($N=72$)** | Not reported | `0.5613` | `0.5440` |
| **Pooled OOF PR-AUC / Brier** | `0.8050` (mean fold PR-AUC) | — | `0.6325` / `0.2762` |
| **Peak VRAM** | `156.15 MB` | `157.58 MB` | `157.11 MB` |

**Interpretation**: OV-Augment's A0 baseline (`0.5440` pooled OOF AUC, `0.6200` mean fold AUC) closely reproduces Cancer-Mamba Stage 7.1's T4 benchmark (`0.5613` pooled OOF AUC, `0.6185` mean fold AUC) under the same `seed * 100 + fold` seeding scheme. Both sit below the earlier Stage 2 local run (`0.7052` mean fold AUC) due to fold-seeding differences (`42` vs `4200 + fold`) and small-sample variance ($N=14\text{–}15$ per fold). We establish `0.5440` pooled OOF ROC-AUC (`0.6200` mean fold ROC-AUC) as the fixed-budget A0 baseline for OV-Augment.

