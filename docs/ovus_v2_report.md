# OV-Augment-US v2 Report: Leak-Controlled Matrix & `Full100` 2× VAE Interpolation Extension

**Manifest:** [`data/splits/manifest_us_v2.json`](../data/splits/manifest_us_v2.json) (`manifest_sha256 = 6dd958bcd747ca61db13b0416286449ce8645ddb4107778de55168413f605832`)  
**Scope:** Internal image-family benchmark (label-blind cross-class grouping of `2,284` unique images into `806` derived families); **not** independent patient validation. `v1` (`98defda` and `runs/full/*`), `OV-Augment`, and `Cancer-Mamba` remain completely unchanged.

---

## 1. `v2` Family Rebuild, Cross-Split Leakage Verification & Export

- **Cross-class label-blind clustering:** `dhash` (`Hamming <= 4`) + `64×64` interior scan-content shift-NCC (`>= 0.78`, or `>= 0.65` with `dhash <= 6`) grouped all `5` known `v1` cross-split leaks into single families (`v1_leak_regression_all_grouped = True`). One cross-class conflict (`v2_fam_0123`: `complex_cyst_0137/0357` + `simple_cyst_0158/0378`) was detected and kept intact in `train` without relabeling or discarding.
- **Partitions (`0` family overlap across `train / val / test`):**
  - `train_25pct`: `405` images (`110` families; `complex_cyst: 80, dominant_follicle: 75, healthy: 86, poly_cyst: 86, simple_cyst: 78`)
  - `train` (full): `1,588` images (`569` families)
  - `val`: `348` images (`112` families)
  - `test`: `348` images (`125` families)
- **Independent cross-split check (`96×96` interior dihedral NCC):** `train_vs_test max = 0.7710`, `train_vs_val max = 0.8017`, `val_vs_test max = 0.7405` (`runs/v2_audit/cross_split_nn20_v2.png`) — no residual cross-split leaks.
- **Predesignated `G0` Local Export (`runs/v2_export_g0/`):** Exported `1,588` real train + `1,588` same-class, different-family `A3` synthetic train (`PSNR = 32.37 dB`, `finite = True`, `exact_dup_frac = 0.0`, `nn_cos_max = 0.9924`), `348` real val, `348` real test, `provenance.csv`, `checksums.sha256`, `vae_full100_g0_ckpt.pt`, and `dataset_loader.py` (`include_synthetic=True/False`). Marked `ready_for_reuse = True`.

---

## 2. `v2` 162-Run Matrix Summary (`25%` Real = `405` Images + `Full100`)

*Note: `v1 → v2` score shifts reflect both removed cross-split near-duplicates and changed split composition; do not attribute the entire shift to leakage alone. `x2 / x4` results are `G0`-only.*

| Config | `TinyCNN2D` Macro-F1 (Mean ± SD) | `TinyCNN2D` Errs | `ResNet-18` Macro-F1 (Mean ± SD) | `ResNet-18` Errs |
|---|---:|---:|---:|---:|
| `A0` (25% real) | `0.9262 ± 0.0495` | `24.0` | `0.9706 ± 0.0059` | `10.0` |
| `A0-R x2 / x4 / x8` | `0.8630` / `0.8527` / `0.8504` | `38.0–47.0` | `0.9548` / `0.9634` / `0.9666` | `11.3–15.3` |
| `A1 x2 / x4 / x8` (`G0`) | `0.7937` / `0.8286` / `0.7655` | `50.7–71.0` | `0.9196` / `0.9276` / `0.9124` | `24.7–29.3` |
| `A2 a=0.1 / 0.2 / 0.5` | **`0.9430`** / `0.7326` / `0.7365` | `18.7–76.0` | `0.9706` / `0.9764` / **`0.9765`** | `8.0–10.0` |
| `A3-R x2` (`G0`) | `0.9377 ± 0.0094` | `21.3` | `0.9588 ± 0.0030` | `14.0` |
| `A3 x2 / x4` (`G0`-only) | `0.7363` / `0.7717` | `74.0 / 70.0` | `0.9715` / `0.9404` | `9.7 / 20.0` |
| `A3 x8` (`G0 / G1 / G2`) | `0.8893` / `0.7881` / `0.8113` | `36.0–61.0` | `0.9654` / `0.9627` / `0.9686` | `10.7–12.7` |
| `A4 x2 / x4` (`G0`-only) | `0.8030` / `0.8015` | `60.3 / 63.0` | `0.9448` / `0.9240` | `18.7 / 25.7` |
| `A4 x8` (`G0 / G1 / G2`) | `0.7117` / `0.6954` / `0.7991` | `66.3–91.3` | `0.8616` / `0.9363` / `0.8949` | `21.7–41.0` |
| `A5 x2 / x4` (`G0`-only) | `0.8043` / `0.8599` | `53.7 / 43.7` | `0.9499` / `0.8917` | `17.0 / 33.3` |
| `A5 x8` (`G0 / G1 / G2`) | `0.7564` / `0.7929` / `0.7685` | `57.3–68.0` | `0.9406` / `0.9243` / `0.9497` | `17.0–24.7` |
| `Full100` (100% real) | `0.8759 ± 0.1513` | `33.3` | `0.9875 ± 0.0118` | `4.3` |

---

## 3. Exploratory `Full100` `2×` VAE Interpolation Extension (`30` New Runs)

*(Exploratory follow-up: `A3` was chosen after viewing `v1` results, then frozen prior to `v2` test evaluation.)*

| Config | `TinyCNN2D` Macro-F1 (Seeds `42 / 100 / 200`) | `TinyCNN2D` Δ vs `Full100` (95% CI) | `ResNet-18` Macro-F1 (Seeds `42 / 100 / 200`) | `ResNet-18` Δ vs `Full100` (95% CI) |
|---|---|---|---|---|
| `Full100` (real only) | `0.8759 ± 0.1513` (`0.9706 / 0.9558 / 0.7015`) | — | `0.9875 ± 0.0118` (`0.9743 / 0.9971 / 0.9912`) | — |
| `Full100_A0R_x2` | `0.7981 ± 0.1419` (`0.7084 / 0.7242 / 0.9617`) | `-0.0778` (`[-0.0966, -0.0579]`) | `0.9882 ± 0.0059` (`0.9882 / 0.9941 / 0.9823`) | `+0.0007` (`[-0.0110, +0.0100]`) |
| `Full100_A1_x2` | `0.7360 ± 0.1295` (`0.8495 / 0.7634 / 0.5950`) | `-0.1400` (`[-0.1688, -0.1125]`) | `0.9872 ± 0.0045` (`0.9823 / 0.9882 / 0.9912`) | `-0.0003` (`[-0.0135, +0.0116]`) |
| `Full100_A3_x2_G0` | `0.8890 ± 0.0459` (`0.9378 / 0.8825 / 0.8467`) | `+0.0130` (`[-0.0210, +0.0425]`) | `0.9902 ± 0.0085` (`0.9853 / 0.9853 / 1.0000`) | `+0.0027` (`[-0.0073, +0.0112]`) |
| `Full100_A3_x2_G1` | `0.8999 ± 0.0320` (`0.8631 / 0.9206 / 0.9160`) | `+0.0240` (`[-0.0085, +0.0520]`) | `0.9797 ± 0.0131` (`0.9765 / 0.9686 / 0.9941`) | `-0.0078` (`[-0.0237, +0.0048]`) |
| `Full100_A3_x2_G2` | `0.8828 ± 0.0910` (`0.9339 / 0.9367 / 0.7778`) | `+0.0069` (`[-0.0188, +0.0319]`) | `0.9501 ± 0.0717` (`1.0000 / 0.8680 / 0.9823`) | `-0.0374` (`[-0.0543, -0.0215]`) |

---

## 4. Classifier-Specific Recommendations & Compute

1. **`TinyCNN2D`:** **Use the expanded `A3` `2×` dataset** if stabilizing against worst-seed drops (`Full100` seed `200` fell to `0.7015` vs `0.8467 / 0.9160 / 0.7778` for `A3_x2` `G0/G1/G2`), as `A3_x2` beats both exact replication `A0-R_x2` (`+0.0847` to `+0.1018`) and conventional `A1_x2` (`+0.1468` to `+0.1639`), though its mean gain over `Full100` real-only (`+0.0069` to `+0.0240`) has 95% CIs spanning zero.
2. **Pretrained `ResNet-18`:** **Use real-only (`Full100`, `0.9875 ± 0.0118`)**. `A3` `2×` does not reliably improve over `Full100` (`G0`: `+0.0027`, CI `[-0.0073, +0.0112]`; `G1`: `-0.0078`; `G2`: `-0.0374`), nor does conventional `A1_x2` (`0.9872`).
3. **Colab T4 Compute:** `ovus-v2-m162` (`2.11` CU logged; `2.22` CU net `167.97 → 165.75`) + `ovus-v2-f100` (`2.09` CU `165.75 → 163.66`) = **`4.31` CU total** (within the `5.00` CU hard cap; `0` active sessions).

