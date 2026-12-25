# HierarchicalMamba2D on OV-Augment-US v2: Architecture Port & `Full100` Augmentation Report

**Branch:** `feat/hierarchical-mamba-2d` (`/home/gokul-p/Project/OV-Augment-US`)  
**Source Architecture:** `/home/gokul-p/Project/Cancer-Mamba` (commit `f0403a700062955cf5f3240049e8fa20d31c8902`, `configs/hierarchical_mamba.yaml`, `pure_pytorch` backend).  
**Manifest:** [`data/splits/manifest_us_v2.json`](../data/splits/manifest_us_v2.json) (`manifest_sha256 = 6dd958bcd747ca61db13b0416286449ce8645ddb4107778de55168413f605832`; `1,588` real `train`, `348` real `val`, `348` real `test`).  
**Evaluation Scope:** Exploratory image-family-separated testing (`806` derived families), **not** unseen-patient validation.

---

## 1. Architecture Verification & 3D → 2D Port Documentation

[`src/models/hierarchical_mamba_2d.py`](../src/models/hierarchical_mamba_2d.py) (`584,453` trainable parameters, trained from scratch, no CT weights):
- **Preserved verbatim from `Cancer-Mamba`:** `SelectiveScanFn` (pure PyTorch S6 selective scan with FP32 accumulation, `clamp(-500, 500)`, analytical adjoint backward), `S6SelectiveSSM` (`d_model=128`, `d_state=16`, `expand=1.5`, `d_conv=4`), `MambaBlock` (Pre-LayerNorm + residual + `dropout=0.2`), `local_layers=2`, `global_layers=2`, `token_reduction="learned_proj"`, `GlobalMamba` (`pos_embed` trunc_normal `std=0.02`, `LayerNorm`), `[mean, max]` sequence pooling (`256`-dim), and 2-layer `GELU` MLP head.
- **Adapted for native 2D (`[B, 1, 224, 224]`):**
  - `PatchEmbedding2D`: `Conv2d(1, 128, kernel_size=8, stride=8)` → `28×28` grid (`784` tokens, y-major raster scan order).
  - `window_partition2d` / `window_reverse2d` (`w=2`): `14×14 = 196` local `2×2` windows of `4` tokens (`w^2 = 4` vs `w^3 = 8` in 3D).
  - `TokenReduction2D`: `Linear(4 * 128, 128) -> LayerNorm -> GELU` → `196` regional tokens (vs `125` in 3D).
  - Classifier head output: `5` logits with `CrossEntropyLoss` (vs `1` logit `BCEWithLogitsLoss`).
- **Training protocol:** `AdamW(lr=0.001, weight_decay=0.0001)`, `batch_size=32`, `400` optimizer steps, AMP enabled, matched initial weights per seed (`[42, 100, 200]`), reusing the exact `v2` `Full100` `full100_conv_x2.pt` and `G0/G1/G2` `full100_a3_x2.pt` datasets.

---

## 2. Results (`18` Fits on Colab T4, `2,121.35 MB` Peak VRAM, `~170s` / Fit)

Full metrics in [`runs/v2_mamba2d/mamba2d_v2_analysis.json`](../runs/v2_mamba2d/mamba2d_v2_analysis.json) and [`runs/v2_mamba2d/mamba2d_v2_table.csv`](../runs/v2_mamba2d/mamba2d_v2_table.csv).

| Config | Test Macro-F1 (Mean ± SD) | Test Acc | Test Bal Acc | Val Macro-F1 | Mean Errs (`/348`) | Per-Class Recall (`comp / domi / heal / poly / simp`) |
|---|---:|---:|---:|---:|---:|---|
| **`Full100_G0`** (Real only) | **`0.9823 ± 0.0000`** | `0.9828` | `0.9829` | `0.9931` | `6.00` | `0.9143 / 1.000 / 1.000 / 1.000 / 1.000` |
| `Full100_A0R_x2_G0` (Rep 2×) | `0.9814 ± 0.0017` | `0.9818` | `0.9819` | `0.9902` | `6.33` | `0.9095 / 1.000 / 1.000 / 1.000 / 1.000` |
| `Full100_A1_x2_G0` (Conv 2×) | `0.9705 ± 0.0090` | `0.9713` | `0.9711` | `0.9883` | `10.00` | `0.8810 / 0.990 / 1.000 / 1.000 / 0.985` |
| `Full100_A3_x2_G0` (VAE `G0`) | `0.9794 ± 0.0029` | `0.9799` | `0.9800` | `0.9902` | `7.00` | `0.9000 / 1.000 / 1.000 / 1.000 / 1.000` |
| `Full100_A3_x2_G1` (VAE `G1`) | `0.9784 ± 0.0045` | `0.9789` | `0.9790` | `0.9884` | `7.33` | `0.9000 / 1.000 / 1.000 / 1.000 / 0.995` |
| `Full100_A3_x2_G2` (VAE `G2`) | `0.9774 ± 0.0017` | `0.9780` | `0.9780` | `0.9942` | `7.67` | `0.8952 / 1.000 / 1.000 / 1.000 / 0.995` |

- **All `9` `A3` cells (`G0 / G1 / G2 × s42, s100, s200`):**
  - `G0`: `0.9794, 0.9765, 0.9823`
  - `G1`: `0.9735, 0.9794, 0.9823`
  - `G2`: `0.9764, 0.9765, 0.9793`
- **Summed confusion matrix (`Full100_G0`, 3 seeds):** `[[192, 0, 0, 0, 18], [0, 198, 0, 0, 0], [0, 0, 222, 0, 0], [0, 0, 0, 216, 0], [0, 0, 0, 0, 198]]` (all errors are `complex_cyst` predicted as `simple_cyst`).
- **Paired family-grouped bootstrap differences (95% CI):**
  - `A3_x2_G0 / G1 / G2` vs `Full100`: `-0.0029 [-0.0093, +0.0000]` / `-0.0039 [-0.0114, +0.0000]` / `-0.0049 [-0.0148, +0.0011]`
  - `A3_x2_G0 / G1 / G2` vs `A0-R_x2`: `-0.0020 [-0.0062, +0.0000]` / `-0.0029 [-0.0081, +0.0000]` / `-0.0040 [-0.0118, +0.0011]`
  - `A3_x2_G0 / G1 / G2` vs `A1_x2`: `+0.0089 [-0.0008, +0.0214]` / `+0.0080 [-0.0020, +0.0206]` / `+0.0069 [-0.0010, +0.0175]`

---

## 3. Descriptive Comparison Across `v2` Models & Compute

- **From-scratch `HierarchicalMamba2D` (`584,453` params, `Full100 = 0.9823 ± 0.0000`)** substantially outperforms **from-scratch `TinyCNN2D` (`Full100 = 0.8759 ± 0.1513`)** and approaches **ImageNet-pretrained `ResNet-18` (`Full100 = 0.9875 ± 0.0118`)**.
- Like pretrained `ResNet-18` (and unlike `TinyCNN2D`), `HierarchicalMamba2D` performs best on **`Full100` real-only (`0.9823`)**; neither `A3` `2×` (`0.9774–0.9794`) nor `A1` `2×` (`0.9705`) improves over `100%` real training data.
- **Colab T4 Compute:** Smoke (`0.09` CU) + `18` fits (`1.19` CU) = **`1.28` CU total** (within the `2.00` CU cap; balance `162.38` CU; `0` active sessions).
