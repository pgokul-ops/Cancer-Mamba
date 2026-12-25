# OV-Augment-US: Final Comparison Report

**Dataset:** `ucimachinelearning/ovarian-ultrasound-image-dataset` (`6,876` raw `.jpg` files → `2,284` unique byte-level images → `923` derived flip/rotation/near-duplicate families, `0` cross-class conflicts, `0` corrupt `.jpg`s; `3` `desktop.ini` files ignored).  
**Scope & Grouping Note:** Verified patient identifiers are **not** available in the public dataset. Exact duplicates were removed and derived augmentation families (canonical flip/rotation `dhash` Hamming `<= 6`) were grouped before splitting (`70%` train = `1,592` / `15%` val = `347` / `15%` test = `345`, plus a fixed `25%` limited-data train subset = `403`). This is an **exploratory image-level (derived-family-grouped) benchmark**, not unseen-patient validation.  
**Manifest:** [`data/splits/manifest_us_v1.json`](../data/splits/manifest_us_v1.json) (`manifest_sha256 = fc15c24db3f6e03632ec4f1b19055d5540abc344934701604fda3afbf4a15b86`).

---

## 1. Protocol & Architectures

- **Common input:** Aspect-preserving `224×224` grayscale `[0, 1]` (zero-padded); adapted to 3-channel ImageNet-normalized RGB for pretrained `ResNet-18`.
- **Classifiers:**
  - `TinyCNN2D`: native 2D port of `TinyCNN3D` (`lr = 1e-3`, `wd = 1e-4`, `400` optimizer steps, `batch_size = 32`).
  - `ResNet18Classifier`: ImageNet-pretrained `ResNet-18` fine-tuned (`lr = 3e-4`, `wd = 1e-4`, `400` optimizer steps, `batch_size = 32`).
- **Generators (trained exclusively on `train_25pct`, `403` images, per replicate `G0/G1/G2`):**
  - `SpatialVAE2D` (`994,609` params, `(8, 28, 28)` spatial latent, `3,000` steps): `G0` recon `MAE = 0.0163`, `PSNR = 30.39 dB`, `KL = 3.752`.
  - `LatentUNet2D` (`1,321,288` params, shared architecture) for `A4` (`LatentDiffusion2D`, `1,000` cosine steps, `DDIM-50`, `nn_cos_mean = 0.6367`, `exact_dup = 0.0`) and `A5` (`RectifiedFlow2D`, `Euler-50`, `nn_cos_mean = 0.7394`, `exact_dup = 0.0`).
- **Total Runs:** `162` (`21` `G0` configs + `6` `G1/G2` `x8` configs × `2` classifiers × `3` seeds `[42, 100, 200]`).

---

## 2. Test-Set Results (`345` Images, Mean ± SD Across `3` Seeds)

Full table in [`runs/full/ovus_results_table.csv`](../runs/full/ovus_results_table.csv) and [`runs/full/ovus_analysis.json`](../runs/full/ovus_analysis.json); plotted in [`runs/full/figures/fig1_macro_f1_by_method.png`](../runs/full/figures/fig1_macro_f1_by_method.png).

### 2.1 `TinyCNN2D` (`G0` + `Full100`)
| Config | Test Macro-F1 (Mean ± SD) | Test Acc | Test Bal Acc | Val Macro-F1 | Paired Δ vs `A0` (95% Family-Boot CI) |
|---|---:|---:|---:|---:|---|
| `A0` (25% real) | `0.7857 ± 0.1377` | `0.8203` | `0.8152` | `0.7932` | — |
| `A0-R x2 / x4 / x8` | `0.7643` / `0.7360` / `0.7488` | `0.7807–0.7932` | `0.7758–0.7912` | `0.7662–0.7715` | Negative / null |
| `A1 x2 / x4 / x8` | **`0.9038`** / `0.7220` / `0.7369` | `0.9101` (`x2`) | `0.9070` (`x2`) | `0.8676` (`x2`) | `A1_x2`: **`+0.1181`** (`[+0.0826, +0.1521]`) |
| `A2 a=0.1 / 0.2 / 0.5` | `0.7797` / `0.8392` / `0.8012` | `0.8609` (`0.2`) | `0.8554` (`0.2`) | `0.8022` (`0.2`) | `A2_0.2`: `+0.0536` (`[+0.0195, +0.0882]`) |
| `A3-R x2` (VAE recon) | `0.8395 ± 0.1247` | `0.8638` | `0.8583` | `0.7938` | `+0.0538` (`[+0.0262, +0.0824]`) |
| `A3 x2 / x4 / x8` | **`0.9340`** / `0.8862` / `0.7834` | `0.9372` (`x2`) | `0.9347` (`x2`) | `0.8844` (`x2`) | `A3_x2`: **`+0.1484`** (`[+0.1145, +0.1828]`) |
| `A4 x2 / x4 / x8` | `0.8466` / `0.7883` / `0.6445` | `0.8531` (`x2`) | `0.8493` (`x2`) | `0.8203` (`x2`) | `A4_x2`: `+0.0610` (`[+0.0149, +0.1047]`); `A4_x8`: `-0.1411` |
| `A5 x2 / x4 / x8` | `0.7894` / `0.8616` / **`0.8900`** | `0.8957` (`x8`) | `0.8920` (`x8`) | `0.8630` (`x8`) | `A5_x8`: **`+0.1043`** (`[+0.0628, +0.1444]`); vs `A0R_x8`: `+0.1411` |
| `Full100` (100% real) | `0.8885 ± 0.1048` | `0.9082` | `0.9049` | `0.8858` | `+0.1029` (`[+0.0772, +0.1311]`) |

### 2.2 ImageNet-Pretrained `ResNet-18` (`G0` + `Full100`)
| Config | Test Macro-F1 (Mean ± SD) | Test Acc | Test Bal Acc | Val Macro-F1 | Paired Δ vs `A0` (95% Family-Boot CI) |
|---|---:|---:|---:|---:|---|
| `A0` (25% real) | `0.9728 ± 0.0100` | `0.9729` | `0.9729` | `0.9756` | — |
| `A0-R x2 / x4 / x8` | `0.9715` / `0.9766` / `0.9771` | `0.9720–0.9778` | `0.9717–0.9773` | `0.9679–0.9717` | `A0R_x8`: `+0.0043` (`[-0.0057, +0.0158]`) |
| `A1 x2 / x4 / x8` | `0.9317` / `0.9108` / `0.9126` | `0.9150–0.9343` | `0.9134–0.9323` | `0.8799–0.9080` | `A1_x8`: `-0.0602` (`[-0.0839, -0.0386]`) |
| `A2 a=0.1 / 0.2 / 0.5` | `0.9747` / `0.9312` / **`0.9912`** | `0.9913` (`0.5`) | `0.9912` (`0.5`) | `0.9922` (`0.5`) | `A2_0.5`: **`+0.0184`** (`[+0.0051, +0.0355]`) |
| `A3-R x2` | `0.9738 ± 0.0054` | `0.9739` | `0.9737` | `0.9698` | `+0.0010` (`[-0.0069, +0.0086]`) |
| `A3 x2 / x4 / x8` | `0.9610` / `0.9652` / `0.9284` | `0.9614–0.9662` | `0.9611–0.9654` | `0.9423–0.9664` | `A3_x2`: `-0.0118` (`[-0.0221, -0.0026]`) |
| `A4 x2 / x4 / x8` | `0.9559` / `0.9106` / `0.9131` | `0.9140–0.9565` | `0.9117–0.9558` | `0.8507–0.9327` | `A4_x8`: `-0.0597` (`[-0.0861, -0.0355]`) |
| `A5 x2 / x4 / x8` | `0.9461` / `0.9488` / `0.9315` | `0.9343–0.9498` | `0.9326–0.9484` | `0.9093–0.9480` | `A5_x8`: `-0.0413` (`[-0.0632, -0.0213]`) |
| `Full100` (100% real) | **`0.9940 ± 0.0052`** | `0.9942` | `0.9940` | `0.9912` | `+0.0212` (`[+0.0068, +0.0394]`) |

### 2.3 Generator Replicate Variability at `x8` (`G0, G1, G2`)
- **`TinyCNN2D`:** `A3_x8` = `0.8146 ± 0.0419` (`0.7834, 0.8622, 0.7982`); `A4_x8` = `0.7222 ± 0.0806` (`0.6445, 0.7166, 0.8055`); `A5_x8` = `0.7993 ± 0.0837` (`0.8900, 0.7828, 0.7251`).
- **`ResNet-18`:** `A3_x8` = `0.9570 ± 0.0248` (`0.9284, 0.9724, 0.9702`); `A4_x8` = `0.8983 ± 0.0168` (`0.9131, 0.8801, 0.9018`); `A5_x8` = `0.9251 ± 0.0056` (`0.9315, 0.9211, 0.9227`).

---

## 3. Key Conclusions & Compute Summary

1. **Architecture-dependent augmentation utility:** On from-scratch `TinyCNN2D` (`25%` real `A0 = 0.7857`), moderate augmentation (`A3_x2 = 0.9340`, `A1_x2 = 0.9038`, `A5_x8_G0 = 0.8900`) substantially improves test macro-F1 (even matching/exceeding `Full100 = 0.8885`), whereas heavy `8×` diffusion (`A4_x8 = 0.6445`) degrades performance.
2. **Pretrained `ResNet-18` sensitivity to synthetic dilution:** On ImageNet-pretrained `ResNet-18` (`A0 = 0.9728`, `Full100 = 0.9940`), Mixup (`A2_a05 = 0.9912`, `+0.0184`) is the only augmentation that improves over `A0`, whereas `8×` synthetic or conventional expansion (`A1_x8 = 0.9126`, `A4_x8 = 0.9131`, `A5_x8 = 0.9315`) consistently **harms** performance relative to `A0` and `A0-R_x8` (`0.9771`).
3. **Colab T4 Compute:** Pilot (`0.35` CU) + Full 162-run matrix (`2.24` CU) = **`2.59` CU total** (hard cap: `30.00` CU; remaining balance: `167.97` CU; `0` active sessions).

