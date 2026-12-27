# OV-Augment-US: Final Comparison Report (Provisional — Cross-Split Near-Duplicate Audit)

> [!WARNING]
> **PROVISIONAL RESULTS FLAG:** While the `923` derived `dhash` families (`Hamming <= 6`) have **zero overlap** across `train / val / test`, the independent label-blind `32×32` dihedral cosine nearest-neighbour check found **convincing cross-split near-duplicates** among the top-20 `train`–`test` pairs (e.g., `poly_cyst_0223` vs `poly_cyst_0460` at `cos = 0.9998`, plus shifted/tilted `healthy` and `poly_cyst` scans at `cos = 0.916–0.975`). Per protocol, no images were removed and no reruns were launched; **all absolute test-set accuracies and winners must be treated as provisional and exploratory, not independently confirmed**.

**Repository Commit Base:** `7790317` (`/home/gokul-p/Project/OV-Augment-US`)  
**Dataset:** `ucimachinelearning/ovarian-ultrasound-image-dataset` (`6,876` raw `.jpg` → `2,284` unique byte-level images → `923` derived families; `0` corrupt `.jpg`s; patient IDs unavailable — **exploratory image-level benchmark**, not unseen-patient validation).

---

## 1. Partition, Family & 162-Run Verification

Verified from [`data/splits/manifest_us_v1.json`](../data/splits/manifest_us_v1.json) and `runs/full/ovus_final_audit.json`:
- **Partitions & families (`0` family overlap across `train / val / test`):**
  - `train_25pct`: **`403` images** (`103` families) — used exclusively for limited-data classifiers and `G0/G1/G2` generators.
  - `train` (full): **`1,592` images** (`647` families).
  - `val`: **`347` images** (`138` families).
  - `test`: **`345` images** (`138` families) — evaluated once per run after training; never used for model selection or generator training.
- **Near-duplicate grouping note:** Derived-family clustering (`dhash Hamming <= 6`) was restricted **within each class**. The independent label-blind `32×32` dihedral cosine check (`runs/full/cross_split_nn20_review.png`) flagged residual cross-split near-duplicates (`cos = 0.916–0.9998`, all 20 top pairs same-class).
- **162-run matrix verification:** `162 / 162` run JSONs verified (`0` bad `optimizer_steps != 400`, `0` bad `train_size`, `0` bad `val=347 / test=345` counts). Generated datasets (`conv_a1_x8.pt`, `vae_recons.pt`, `synth_a3/a4/a5.pt`) were created once per method/replicate and reused identically across both classifiers and all 3 seeds. *Unverifiable locally:* `runs/full/checkpoints/*.pt` (`11` GB) were excluded from download, so local checkpoint re-inference was not performed.

---

## 2. Full Comparison Table (`21` `G0` Configs + `Full100` + `G1/G2` at `x8`)

Note: **`x2` and `x4` results are `G0`-only**; `x8` for `A3, A4, A5` was also run with `G1` and `G2`.

### 2.1 `TinyCNN2D` (`Test Macro-F1` Mean ± SD across seeds `[42, 100, 200]`)
| Config | Scope | Test Macro-F1 (Mean ± SD) | Test Acc | Test Bal Acc | Val Macro-F1 | Family-Boot Δ vs `A0` (95% CI) |
|---|---|---:|---:|---:|---:|---|
| `A0` (25% real) | `G0` | `0.7857 ± 0.1377` | `0.8203` | `0.8152` | `0.7932` | — |
| `A0-R x2 / x4 / x8` | `G0` | `0.7643` / `0.7360` / `0.7488` | `0.7807–0.7932` | `0.7758–0.7912` | `0.7662–0.7715` | `-0.0214` / `-0.0497` / `-0.0369` |
| `A1 x2 / x4 / x8` | `G0`-only | `0.9038` / `0.7220` / `0.7369` | `0.9101` (`x2`) | `0.9070` (`x2`) | `0.8676` (`x2`) | `x2`: `+0.1181` (`[+0.0826, +0.1521]`) |
| `A2 a=0.1 / 0.2 / 0.5` | `G0` | `0.7797` / `0.8392` / `0.8012` | `0.8609` (`0.2`) | `0.8554` (`0.2`) | `0.8022` (`0.2`) | `0.2`: `+0.0536` (`[+0.0195, +0.0882]`) |
| `A3-R x2` (VAE recon) | `G0` | `0.8395 ± 0.1247` | `0.8638` | `0.8583` | `0.7938` | `+0.0538` (`[+0.0262, +0.0824]`) |
| `A3 x2 / x4` | **`G0`-only** | `0.9340` / `0.8862` | `0.9372` / `0.8976` | `0.9347` / `0.8940` | `0.8844` / `0.8310` | `x2`: `+0.1484` (`[+0.1145, +0.1828]`) |
| `A3 x8` (`G0 / G1 / G2`) | `G0–G2` | `0.7834` / `0.8622` / `0.7982` | `0.8271–0.8870` | `0.8231–0.8850` | `0.7618–0.8429` | Across-gen: `0.8146 ± 0.0419` |
| `A4 x2 / x4` | **`G0`-only** | `0.8466` / `0.7883` | `0.8531` / `0.7981` | `0.8493` / `0.7920` | `0.8203` / `0.7768` | `x2`: `+0.0610` (`[+0.0149, +0.1047]`) |
| `A4 x8` (`G0 / G1 / G2`) | `G0–G2` | `0.6445` / `0.7166` / `0.8055` | `0.6705–0.8116` | `0.6631–0.8066` | `0.6829–0.7984` | Across-gen: `0.7222 ± 0.0806` |
| `A5 x2 / x4` | **`G0`-only** | `0.7894` / `0.8616` | `0.8280` / `0.8676` | `0.8221` / `0.8650` | `0.7614` / `0.8464` | `x4`: `+0.0759` |
| `A5 x8` (`G0 / G1 / G2`) | `G0–G2` | `0.8900` / `0.7828` / `0.7251` | `0.7652–0.8957` | `0.7646–0.8920` | `0.7085–0.8630` | Across-gen: `0.7993 ± 0.0837` |
| `Full100` (100% real) | Ref | `0.8885 ± 0.1048` | `0.9082` | `0.9049` | `0.8858` | `+0.1029` (`[+0.0772, +0.1311]`) |

### 2.2 `ResNet-18` (`Test Macro-F1` Mean ± SD across seeds `[42, 100, 200]`)
| Config | Scope | Test Macro-F1 (Mean ± SD) | Test Acc | Test Bal Acc | Val Macro-F1 | Family-Boot Δ vs `A0` (95% CI) |
|---|---|---:|---:|---:|---:|---|
| `A0` (25% real) | `G0` | `0.9728 ± 0.0100` | `0.9729` | `0.9729` | `0.9756` | — |
| `A0-R x2 / x4 / x8` | `G0` | `0.9715` / `0.9766` / `0.9771` | `0.9720–0.9778` | `0.9717–0.9773` | `0.9679–0.9717` | `x8`: `+0.0043` (`[-0.0057, +0.0158]`) |
| `A1 x2 / x4 / x8` | `G0`-only | `0.9317` / `0.9108` / `0.9126` | `0.9150–0.9343` | `0.9134–0.9323` | `0.8799–0.9080` | `x8`: `-0.0602` (`[-0.0839, -0.0386]`) |
| `A2 a=0.1 / 0.2 / 0.5` | `G0` | `0.9747` / `0.9312` / `0.9912` | `0.9913` (`0.5`) | `0.9912` (`0.5`) | `0.9922` (`0.5`) | `0.5`: `+0.0184` (`[+0.0051, +0.0355]`) |
| `A3-R x2` (VAE recon) | `G0` | `0.9738 ± 0.0054` | `0.9739` | `0.9737` | `0.9698` | `+0.0010` (`[-0.0069, +0.0086]`) |
| `A3 x2 / x4` | **`G0`-only** | `0.9610` / `0.9652` | `0.9614` / `0.9662` | `0.9611` / `0.9654` | `0.9661` / `0.9664` | `x2`: `-0.0118` (`[-0.0221, -0.0026]`) |
| `A3 x8` (`G0 / G1 / G2`) | `G0–G2` | `0.9284` / `0.9724` / `0.9702` | `0.9333–0.9729` | `0.9325–0.9726` | `0.9423–0.9775` | Across-gen: `0.9570 ± 0.0248` |
| `A4 x2 / x4` | **`G0`-only** | `0.9559` / `0.9106` | `0.9565` / `0.9140` | `0.9558` / `0.9117` | `0.9327` / `0.8507` | `x4`: `-0.0622` |
| `A4 x8` (`G0 / G1 / G2`) | `G0–G2` | `0.9131` / `0.8801` / `0.9018` | `0.8889–0.9159` | `0.8867–0.9140` | `0.8578–0.8920` | Across-gen: `0.8983 ± 0.0168` |
| `A5 x2 / x4` | **`G0`-only** | `0.9461` / `0.9488` | `0.9478` / `0.9498` | `0.9465` / `0.9484` | `0.9480` / `0.9093` | `x4`: `-0.0240` |
| `A5 x8` (`G0 / G1 / G2`) | `G0–G2` | `0.9315` / `0.9211` / `0.9227` | `0.9227–0.9343` | `0.9210–0.9326` | `0.9222–0.9426` | Across-gen: `0.9251 ± 0.0056` |
| `Full100` (100% real) | Ref | `0.9940 ± 0.0052` | `0.9942` | `0.9940` | `0.9912` | `+0.0212` (`[+0.0068, +0.0394]`) |

---

## 3. Paired Classifier-Seed Deltas & All Nine `x8` Generator/Classifier Cells

### 3.1 Paired Classifier-Seed Deltas (`s42`, `s100`, `s200`)
- **`TinyCNN2D` `A3_x2_G0 - A0`:** `s42 = +0.0193`, `s100 = +0.1501`, `s200 = +0.2757`
- **`TinyCNN2D` `A3_x2_G0 - A1_x2_G0`:** `s42 = +0.0901`, `s100 = -0.0115`, `s200 = +0.0120`
- **`TinyCNN2D` `A1_x2_G0 - A0`:** `s42 = -0.0708`, `s100 = +0.1616`, `s200 = +0.2636`
- **`ResNet-18` `A2_a05_G0 - A0`:** `s42 = +0.0088`, `s100 = +0.0316`, `s200 = +0.0149`

### 3.2 All Nine `x8` Cells (`G0, G1, G2 × [42, 100, 200]`)
| Classifier | Method (`x8`) | `G0` (`s42 / s100 / s200`) | `G1` (`s42 / s100 / s200`) | `G2` (`s42 / s100 / s200`) |
|---|---|---|---|---|
| `TinyCNN2D` | `A3` | `0.9251 / 0.7183 / 0.7067` | `0.9070 / 0.9612 / 0.7183` | `0.7204 / 0.9485 / 0.7257` |
| `TinyCNN2D` | `A4` | `0.7496 / 0.6660 / 0.5179` | `0.8127 / 0.7401 / 0.5970` | `0.7845 / 0.8257 / 0.8062` |
| `TinyCNN2D` | `A5` | `0.9006 / 0.8804 / 0.8888` | `0.7550 / 0.8157 / 0.7777` | `0.7832 / 0.8678 / 0.5243` |
| `ResNet-18` | `A3` | `0.9647 / 0.8674 / 0.9532` | `0.9588 / 0.9790 / 0.9794` | `0.9605 / 0.9819 / 0.9683` |
| `ResNet-18` | `A4` | `0.8751 / 0.9440 / 0.9203` | `0.8952 / 0.9031 / 0.8420` | `0.9315 / 0.9023 / 0.8715` |
| `ResNet-18` | `A5` | `0.9240 / 0.9121 / 0.9583` | `0.9167 / 0.9024 / 0.9441` | `0.9077 / 0.9318 / 0.9286` |

### 3.3 Uncertainty Sources & Figures
- **Family-bootstrap uncertainty** (`±0.004–0.030` SE on `test` macro-F1 deltas) measures test-set sampling variability conditional on the fixed trained models. **Training randomness** is much larger on `TinyCNN2D` (across-seed SD up to `0.2339`; across-generator SD `0.0419–0.0837` at `x8`), whereas `ResNet-18` is more stable across seeds (`0.0015–0.0773`) and generators (`0.0056–0.0248`).
- Figures: `runs/full/figures/fig1_macro_f1_by_method.png` (`.pdf`) and `runs/full/figures/fig2_gen_variability_x8.png` (`.pdf`).

---

## 4. Conclusion
In this provisional, image-level benchmark (`2.59` CU spent on T4, `0` active sessions), augmentation utility depends strongly on classifier capacity and pretraining: moderate augmentation (`A3_x2`, `A1_x2`) helps from-scratch `TinyCNN2D`, while `8×` synthetic expansion (`A4`, `A5`, `A1_x8`) degrades ImageNet-pretrained `ResNet-18` (`A2_a05` Mixup is the only gain over `A0`). Because residual cross-split near-duplicates were detected (`cos = 0.916–0.9998`), all test-set winners remain provisional pending stricter label-blind cross-split deduplication.
