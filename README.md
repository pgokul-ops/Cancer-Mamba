# OV-Augment — TCGA-OV Data Augmentation and Dataset Size Ablation

Precursor Honours study to **Cancer-Mamba**, investigating whether conventional 3D augmentation (`A1`), sample mixing (`A2`), and generative augmentation (`A3`–`A5`) improve downstream 5-year overall survival classification on TCGA-OV volumetric CT scans while holding the downstream `TinyCNN3D` classifier fixed.

## Repository Structure

- `configs/` — YAML experiment configurations (`baseline_a0.yaml`, `conventional_a1.yaml`, `smoke_fold0.yaml`)
- `src/data/` — Immutable manifest builder, dataset loader, and patient-level fold leakage guards
- `src/augmentation/` — Shared augmentation interface (`A0`, `A1`, `A2` + interfaces for `A3`–`A5`)
- `src/generators/` — Interfaces for `A3` (3D VAE), `A4` (Latent Diffusion), `A5` (Rectified Flow)
- `src/models/` — Fixed `TinyCNN3D` ported from Cancer-Mamba (`73,097` parameters)
- `src/training/` — Fixed-optimizer-update-budget trainer with AMP, grad accumulation, and resume support
- `src/evaluation/` — Patient-level mean-logit pooling, ROC-AUC, PR-AUC, Brier score, and bootstrap-ready outputs
- `src/utils/` — Deterministic seeding, git/manifest checksums, and system info logging
- `scripts/colab/` — Official `colab` CLI (`v0.7.4`) remote execution, staging, and cleanup scripts
- `scripts/experiments/` — Entry points for baseline/augmentation training and offline dataset export
- `tests/` — Unit tests and automated patient-level leakage checks
- `docs/` — Compatibility/dataset audit and methodology documentation

## Quick Start (Local)

```bash
pip install -e ".[dev]"
python -m pytest -q
```

See [docs/compatibility_and_dataset_audit.md](docs/compatibility_and_dataset_audit.md) for verified dataset statistics and Cancer-Mamba provenance.

