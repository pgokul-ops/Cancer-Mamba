# Phase 8B Report: Repeated-Generator-Seed Robustness & Canonical Protocol Completion

## 1. Canonical Protocol Correction (`A5_x{2,4,8}` at 480 Steps)

Phase 8A identified that Phase 7 `A5` runs used `fold_seed = seed + fold` instead of the canonical `fold_seed = seed * 100 + fold`. Reusing the exact Phase 7 `A5` latent datasets (`runs/phase7_flow/fold_{0..4}/latents_a5_fold_{f}.pt`) and frozen VAEs (`runs/phase5_vae/fold_{0..4}/vae_fold_{f}.pt`), we executed the 30 canonical `A5_x2` and `A5_x4` runs at `480` steps (`runs/phase8b_canon_a5/`) alongside the canonical `A5_x8` (`b=480`) runs from Phase 8A (`runs/phase8a_matrix/`):

| Config (Canonical `480` Steps) | Mean Fold AUC | Pooled OOF AUC (Mean ± SD) | PR-AUC | Brier | $\Delta$ vs `A4` (`95% CI`) | BH-FDR $q$ |
|---|---:|---:|---:|---:|---|---:|
| `A5_x2_canon_b480` | 0.5852 | 0.5324 ± 0.0341 | 0.6664 | 0.2822 | `-0.0092 [-0.0997, +0.0820]` | 0.8312 |
| `A5_x4_canon_b480` | 0.5027 | 0.4941 ± 0.0483 | 0.6182 | 0.2921 | `-0.0425 [-0.1169, +0.0371]` | 0.4110 |
| `A5_x8_canon_b480` | 0.5099 | 0.4722 ± 0.0277 | 0.5980 | 0.3100 | `-0.0927 [-0.1830, -0.0032]` | 0.1296 |

Historical Phase 7 results remain preserved in `runs/phase7_matrix/` and `runs/cumulative_summary.csv`; the corrected rows are appended as `A5_x{2,4,8}_canon_b480`.

---

## 2. Generator Replicates (`G0`, `G1`, `G2`) & Shared Training Protocol

Three independent end-to-end generative pipeline replicates were evaluated across all 5 patient-level folds:
- **`G0` (Existing Phases 5–7):** VAE `gen_seed = 3000 + fold`; A3 `aug_seed = 2000 + fold`; A4 & A5 `prior_seed = 4000 + fold`, `prior_aug_seed = 5000 + fold`.
- **`G1` (`rep_id=1`):** VAE `vae_seed = 13000 + fold`; A3 `aug_seed = 2000 + fold` (matched anchor/partner/$t$ policy); A4 & A5 `prior_seed = 14000 + fold`, `prior_aug_seed = 15000 + fold`.
- **`G2` (`rep_id=2`):** VAE `vae_seed = 23000 + fold`; A3 `aug_seed = 2000 + fold`; A4 & A5 `prior_seed = 24000 + fold`, `prior_aug_seed = 25000 + fold`.

For `G1` and `G2`, `run_phase8b_generators.py` trained 10 independent `SpatialVAE3D` (`485,681` params, `800` steps), 10 `LatentDiffusion3D` (`683,816` params, `4,000` steps, `DDIM-50`, `z0` clamp), and 10 `RectifiedFlow3D` (`683,816` params, `4,000` steps, `Euler-50`, `0` NaN steps) models strictly on each fold's eligible labelled training patients (`runs/phase8b_generators/G{1,2}/fold_{0..4}/`).

---

## 3. Five-Fold Generator Quality Assessment (`runs/phase8b/generator_quality_audit.csv`)

Mean across 5 folds for each replicate:

| Replicate | VAE MAE | VAE PSNR (dB) | VAE SSIM | `A5` `s2r_nn` | `A5` Near-Dup Rate | `A5` Class Sep |
|---|---:|---:|---:|---:|---:|---:|
| `G0` | 0.0992 | 16.9284 | 0.8414 | 111.2292 | 0.0000 | 8.9740 |
| `G1` | 0.0980 | 16.9996 | 0.8456 | 112.1850 | 0.0000 | 9.2033 |
| `G2` | 0.0971 | 17.0100 | 0.8474 | 111.8659 | 0.0000 | 9.2202 |

All three replicates exhibit closely matched reconstruction fidelity, zero near-duplicates, zero NaN/Inf values, and consistent class separation. Representative Fold-0 axial slices across `G0`, `G1`, and `G2` are saved in `runs/phase8b_generators/replicate_slices_fold0.{png,pdf}`.

---

## 4. Factorial Generator-by-Classifier Performance Matrices (`3 × 3`)

For `G1` and `G2`, `run_phase8b_classifier.py` executed **90** uninterrupted `1,920`-step `TinyCNN3D` trajectories (**180** evaluated checkpoints at `480` and `1,920` steps in `runs/phase8b_matrix/`), combined with `G0` from Phase 8A (`runs/phase8a_matrix/`):

### Pooled OOF ROC-AUC Summary (9 Cells: `G0, G1, G2` × `s42, s100, s200`)

| Method | Budget | 9-Cell Mean | Gen Rep SD | Cls Seed SD | Range `[min, max]` | Mean Fold AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `A3_x8` | 480 | 0.5389 | **0.0065** | 0.0203 | `[0.5136, 0.5728]` | 0.5568 | 0.6463 | 0.2903 |
| `A3_x8` | 1920 | **0.6211** | **0.0141** | 0.0291 | `[0.5572, 0.6580]` | 0.6401 | **0.7202** | 0.2857 |
| `A4_x8` | 480 | 0.5392 | **0.0520** | 0.0325 | `[0.4428, 0.6346]` | 0.5835 | 0.6531 | **0.2480** |
| `A4_x8` | 1920 | 0.6070 | 0.0168 | 0.0310 | `[0.5728, 0.6634]` | 0.6261 | 0.7046 | **0.2493** |
| `A5_x8` | 480 | 0.5170 | **0.0427** | 0.0301 | `[0.4412, 0.6239]` | 0.5394 | 0.6557 | 0.3011 |
| `A5_x8` | 1920 | 0.5847 | **0.0476** | 0.0247 | `[0.5012, 0.6477]` | 0.6020 | 0.6991 | 0.2913 |

**Key Finding:**
- `A3_x8` (same-class latent interpolation) is highly insensitive to generator seed (`gen_std = 0.0065–0.0141`), whereas learned priors (`A4_x8` at `b=480`: `gen_std = 0.0520`; `A5_x8`: `gen_std = 0.0427–0.0476`) exhibit **generator-replicate variance larger than classifier-seed variance (`0.0247–0.0325`) and larger than the differences between generative methods**.
- Notably, `G0` was an unusually low replicate for `A5_x8` (`0.4722` at `b=480`, `0.5298` at `b=1920`), whereas `G1` and `G2` both achieved `> 0.61` (`0.6125` and `0.6118`) at `b=1920` — demonstrating that single-generator-seed evaluations can invert method rankings.

---

## 5. Paired Statistical Comparisons ($B = 5{,}000$, $N = 72$, BH-FDR)

Pooling patient probabilities across all 9 `(G × S)` replicates (`runs/phase8b/phase8b_analysis_results.json`):
- **At `480` steps:** All generative methods (`A3_x8`, `A4_x8`, `A5_x8`) show near-zero or slightly negative deltas vs `A0_v2` (`-0.0188` to `-0.0411`), `A0-R_x8` (`-0.0194` to `+0.0029`), and `A1_x8` (`-0.0306` to `-0.0084`); all `BH-FDR q = 0.9576`.
- **At `1,920` steps:**
  - `A3_x8_G012 vs A0_v2`: $\Delta = +0.0791$, `95% CI [+0.0015, +0.1573]`, exploratory $p = 0.0444$, `BH-FDR q = 0.7992`.
  - `A4_x8_G012 vs A0_v2`: $\Delta = +0.0650$, `95% CI [-0.0110, +0.1390]`, exploratory $p = 0.0940$, `BH-FDR q = 0.8460`.
  - `A5_x8_G012 vs A0_v2`: $\Delta = +0.0427$, `95% CI [-0.0365, +0.1212]`, exploratory $p = 0.2852$, `BH-FDR q = 0.9576`.
  - **None** of the generative methods outperform `A1_x8` (`0.6469` at `b=1920`: $\Delta = -0.0258$ to $-0.0622$, all $q = 0.9576$) or `A0-R_x8` ($\Delta = +0.0096$ to $+0.0460$, all $q = 0.9576$) after multiplicity correction.

---

## 6. Compute Cost, Limitations & Deliverables

- **Compute:** Executed on **Tesla T4** (`14.56 GB` VRAM). Phase 8B balance: `191.05 -> 179.30` compute units (**`11.75` units** spent across 4 T4 sessions vs `15.0` unit budget). `colab --auth adc sessions` confirms **0 active sessions**.
- **Limitations:** Only 3 generator replicates (`G0, G1, G2`) and 3 classifier seeds per factor; $N = 72$ real patients limits statistical power; bootstrap intervals are conditional on the observed cohort and fitted pipelines.
- **Artifacts:** `scripts/experiments/{run_phase8b_canon_a5,run_phase8b_generators,run_phase8b_classifier,analyze_phase8b}.py`, `runs/phase8b/{phase8b_analysis_results.json,generator_quality_audit.csv}`, `runs/phase8b/figures/fig{1..5}_*.{png,pdf}`, `runs/phase8b_generators/replicate_slices_fold0.{png,pdf}`, and updated `runs/cumulative_summary.{csv,json}`.

