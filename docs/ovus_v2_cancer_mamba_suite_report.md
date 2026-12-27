# OV-Augment-US v2: Complete Cancer-Mamba Architecture & Masked-Pretraining Suite

## 1. Source-to-Ultrasound Inventory (`Cancer-Mamba` `f0403a7` → `OV-Augment-US` v2)

All 2D ports preserve the original sequence blocks (`MambaBlock`, `S6SelectiveSSM` pure-PyTorch FP32-accumulated scan, `d_state=16`, `expand=1.5`, `d_conv=4`, `dropout=0.2`), `[mean, max]` pooling head, `AdamW(lr=0.001, weight_decay=0.0001)`, `AMP=True`, and `400`-step `Full100` training protocol (`batch_size=32`, seeds `[42, 100, 200]`) on the frozen `manifest_us_v2.json` split (`SHA-256: 6dd958bcd747ca61db13b0416286449ce8645ddb4107778de55168413f605832`, 1,588 train / 348 val / 348 test, zero source-family overlap).

| Cancer-Mamba Source (`f0403a7`) | OV-Augment-US v2 Counterpart | Status | Notes |
| :--- | :--- | :--- | :--- |
| `HierarchicalMamba3D` (`w=2, p=8, d=128`) | `hier_w2` (`HierarchicalMamba2D`) | **Reused (18 fits)** | Archived in `runs/v2_mamba2d/runs/` |
| `FlatMamba3D` (`4` layers, raster tokens) | `flat_mamba` (`FlatMamba2D`, `L=784`) | **Run (18 fits)** | `src/models/flat_mamba_2d.py` |
| `window_w1` (`w=1`) | `hier_w1` (`784` global tokens) | **Run (18 fits)** | `src/models/hierarchical_mamba_2d.py` |
| `window_w5` (`w=5`) | `hier_w5` (mask-aware partial edge windows) | **Run (18 fits)** | `28×28` grid, no pixel discard/pad leakage |
| `window_w10` (`w=10`) | `hier_w10` (mask-aware partial edge windows) | **Run (18 fits)** | `28×28` grid, no pixel discard/pad leakage |
| `patch_p4` (`p=4`) | `hier_p4` (`56×56` grid, `784` windows) | **Run (18 fits)** | `src/models/hierarchical_mamba_2d.py` |
| `patch_p16` (`p=16`) | `hier_p16` (`14×14` grid, `49` windows) | **Run (18 fits)** | `src/models/hierarchical_mamba_2d.py` |
| `dmodel_d64` (`d=64`) | `hier_d64` | **Run (18 fits)** | `src/models/hierarchical_mamba_2d.py` |
| `dmodel_d96` (`d=96`) | `hier_d96` | **Run (18 fits)** | `src/models/hierarchical_mamba_2d.py` |
| `tokenred_meanpool` | `hier_meanpool` | **Run (18 fits)** | Valid-token mean reduction |
| `HierarchicalMambaMAE` (`mask_ratio=0.45`, hybrid) | `mamba_mae` + `hier_mae_pretrain` | **Run (3 pretrain + 18 fits)** | Pretrained on 1,588 real `TRAIN` only |
| `TinyCNN3DAutoencoder` | `cnn_ae` + `cnn_ae_pretrain` | **Run (3 pretrain + 18 fits)** | Matched to `TinyCNN2D` (`16/32/64/64`) |
| `TinyCNN3D` / `ResNet-18` | `tiny_cnn_2d` / `resnet18` | **Reused (18+18 fits)** | Archived in `runs/v2_full/runs/` |
| `PatientMamba` / `patient_aggregators.py` | — | **Inapplicable** | No verified patient sequences or survival labels |

**Totals executed in this suite:** `198` unique new classifier fits (`9 × 18 + 2 × 18`) + `6` masked pretraining jobs (`2,000` steps each), verified in `runs/v2_mamba_suite/suite_manifest.json`.

---

## 2. Primary Comparison: `HierarchicalMamba2D` (`hier_w2`) vs `FlatMamba2D` (`flat_mamba`)

Matched same-T4 benchmark (`batch_size=32` train / `64` eval, `AMP=True`, `pure_pytorch` backend, 10-step warmup, 400 optimizer steps):

| Model | Params | Macro-F1 (`Full100_G0`) | Accuracy | Train Time (s) | Peak VRAM (MB) | Inference (img/s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **`hier_w2` (Default)** | 584,453 | **0.9823 ± 0.0000** | 0.9828 | **170.67** | **2,121.35** | **399.31** |
| **`flat_mamba` (`L=784`)** | 493,189 | 0.9750 ± 0.0033 | 0.9751 | 711.44 (**4.17× slower**) | 3,451.84 (**1.63× higher**) | 186.55 (**2.14× slower**) |

- **Paired 5,000-resample family bootstrap (`flat_mamba − hier_w2`):**
  - `Full100_G0` (real-only): Δ = **−0.0074** (`95% CI [-0.0191, 0.0000]`)
  - `Full100_A0R_x2_G0`: Δ = **−0.0085** (`95% CI [-0.0172, -0.0025]`)
  - `Full100_A1_x2_G0`: Δ = **+0.0012** (`95% CI [-0.0083, +0.0101]`)
  - `Full100_A3_x2` (pooled G0/G1/G2): Δ = **−0.0032** (`95% CI [-0.0076, -0.0001]`)

Hierarchical windowing (`w=2`) delivers **4.17× faster training**, **38.5% lower peak VRAM**, **2.14× faster inference**, and equal-or-higher macro-F1 across real-only, replication, and generative augmentation.

---

## 3. Full Architecture Axis Ablation (Real-Only `Full100_G0`, 3 Seeds)

| Model | Init | Params | Macro-F1 (Mean ± SD) | Acc | Δ vs `hier_w2` [95% CI] | Train Time (s) | Peak VRAM (MB) |
| :--- | :---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `hier_w5` | Scratch | 908,037 | **0.9843 ± 0.0028** | 0.9847 | +0.0020 [-0.0036, +0.0091] | **107.76** | 1,719.45 |
| `hier_w2` (ref) | Scratch | 584,453 | 0.9823 ± 0.0000 | 0.9828 | 0.0000 (ref) | 172.39 | 2,121.31 |
| `hier_p16` | Scratch | 514,949 | 0.9823 ± 0.0000 | 0.9828 | 0.0000 [0.0000, 0.0000] | **44.11** | **555.76** |
| `hier_w10` | Scratch | 2,133,381 | 0.9804 ± 0.0037 | 0.9808 | −0.0019 [-0.0136, +0.0101] | 165.08 | 1,670.38 |
| `hier_d64` | Scratch | 190,853 | 0.9794 ± 0.0024 | 0.9799 | −0.0030 [-0.0064, 0.0000] | 128.37 | 1,083.21 |
| `hier_d96` | Scratch | 362,309 | 0.9794 ± 0.0024 | 0.9799 | −0.0030 [-0.0081, 0.0000] | 148.05 | 1,602.63 |
| `hier_meanpool` | Scratch | 518,533 | 0.9794 ± 0.0000 | 0.9799 | −0.0029 [-0.0081, 0.0000] | 168.70 | 2,120.54 |
| `flat_mamba` | Scratch | 493,189 | 0.9750 ± 0.0033 | 0.9751 | −0.0074 [-0.0191, 0.0000] | 709.52 | 3,451.84 |
| `hier_w1` | Scratch | 610,565 | 0.9739 ± 0.0062 | 0.9741 | −0.0084 [-0.0224, +0.0027] | 446.35 | 3,563.37 |
| `hier_p4` | Scratch | 954,629 | 0.9719 ± 0.0088 | 0.9722 | −0.0105 [-0.0235, -0.0019] | 696.19 | 8,384.19 |
| `tiny_cnn_2d` | Scratch | 60,901 | 0.8759 ± 0.1235 | 0.9042 | — | 10.62 | 392.34 |
| `resnet18` | ImageNet | 11,179,077 | **0.9875 ± 0.0096** | 0.9875 | — | 26.41 | 600.62 |

- **U-shaped window-size runtime curve confirmed:** `w=1` (`446.35s`, 784 global steps) → `w=2` (`172.39s`) → `w=5` (**`107.76s`**, minimum) → `w=10` (`165.08s`, 100-token local windows).
- **Coarse patching (`hier_p16`):** Matches `hier_w2` accuracy (**0.9823**) in **44.11s** (**3.9× faster**) and **555.76 MB** VRAM (**3.8× lower memory**), whereas fine patching (`hier_p4`) uses **8,384 MB** VRAM and **696.19s** with lower accuracy (`0.9719`).

---

## 4. Self-Supervised Masked Pretraining (`mamba_mae` & `cnn_ae`)

Pretraining on `1,588` real `TRAIN` images (`2,000` steps, `mask_ratio=0.45`, hybrid):
- `mamba_mae`: `631,621` params, `875.3s` mean (`0.73 hr` total for 3 seeds), `2,159.8 MB` peak VRAM, final masked Smooth-L1 loss `0.0287–0.0313`.
- `cnn_ae`: `105,846` params, `114.7s` mean (`0.10 hr` total for 3 seeds), `558.3 MB` peak VRAM, final masked Smooth-L1 loss `0.0249–0.0279`.

Downstream comparison vs. random initialization (keep distinct from ImageNet-pretrained `resnet18` = `0.9875`):
- **`cnn_ae_pretrain` vs `tiny_cnn_2d` (scratch):**
  - `Full100_G0`: **0.9290 ± 0.0159** vs **0.8759 ± 0.1235** (**Δ = +0.0530**, `95% CI [+0.0318, +0.0710]`) — masked pretraining substantially stabilizes `TinyCNN2D` and eliminates its class-4 recall collapse (`0.6161 → 0.8232`).
  - `A0R_x2`: **0.8682** vs **0.7981** (**Δ = +0.0701**, `[+0.0505, +0.0867]`).
  - `A1_x2`: **0.8690** vs **0.7360** (**Δ = +0.1330**, `[+0.1091, +0.1572]`).
  - `A3_x2` (pooled): **0.8142** vs **0.8906** (Δ = −0.0764, `[-0.0967, -0.0569]`).
- **`hier_mae_pretrain` vs `hier_w2` (scratch):**
  - `Full100_G0`: **0.9674 ± 0.0049** vs **0.9823 ± 0.0000** (Δ = −0.0150, `[-0.0335, -0.0011]`).
  - `A0R_x2`: **0.9814** vs **0.9814** (Δ = 0.0000, `[-0.0164, +0.0175]`).
  - `A1_x2`: **0.9688** vs **0.9705** (Δ = −0.0016, `[-0.0144, +0.0110]`).
  - `A3_x2` (pooled): **0.9817** vs **0.9784** (Δ = +0.0033, `[0.0000, +0.0082]`).

---

## 5. Augmentation Effects Within Each Architecture (Test Macro-F1 Mean)

| Model | Real-Only (`G0`) | `A0R 2×` | `A1 Conv 2×` | `A3 VAE 2×` (Pooled G0–G2) | `A3 − Real` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hier_w5` | 0.9843 | **0.9892** | 0.9705 | 0.9808 | −0.0036 [-0.0098, +0.0023] |
| `hier_w2` | 0.9823 | 0.9814 | 0.9705 | 0.9784 | −0.0039 [-0.0116, +0.0003] |
| `hier_p16` | 0.9823 | 0.9833 | 0.9707 | 0.9766 | −0.0058 [-0.0125, -0.0007] |
| `hier_w10` | 0.9804 | 0.9813 | 0.9595 | 0.9807 | +0.0003 [-0.0078, +0.0097] |
| `hier_d64` | 0.9794 | 0.9794 | 0.9607 | 0.9768 | −0.0026 [-0.0104, +0.0030] |
| `hier_d96` | 0.9794 | 0.9813 | 0.9627 | 0.9710 | −0.0084 [-0.0154, -0.0024] |
| `hier_meanpool` | 0.9794 | 0.9795 | 0.9687 | 0.9674 | −0.0120 [-0.0218, -0.0031] |
| `flat_mamba` | 0.9750 | 0.9729 | 0.9717 | 0.9752 | +0.0002 [-0.0110, +0.0123] |
| `hier_w1` | 0.9739 | 0.9709 | 0.9677 | 0.9732 | −0.0008 [-0.0115, +0.0120] |
| `hier_p4` | 0.9719 | 0.9708 | 0.9595 | 0.9745 | +0.0026 [-0.0037, +0.0106] |
| `hier_mae_pretrain` | 0.9674 | 0.9814 | 0.9688 | 0.9817 | **+0.0143** [+0.0035, +0.0285] |
| `cnn_ae_pretrain` | 0.9290 | 0.8682 | 0.8690 | 0.8142 | −0.1148 [-0.1413, -0.0898] |
| `tiny_cnn_2d` | 0.8759 | 0.7981 | 0.7360 | 0.8906 | +0.0146 [-0.0143, +0.0400] |
| `resnet18` | 0.9875 | 0.9882 | 0.9872 | 0.9733 | −0.0142 [-0.0255, -0.0043] |

Across `Full100` from-scratch Mamba architectures, conventional augmentation (`A1 2×`) consistently degrades macro-F1 slightly (`−0.003` to `−0.021`), while `A3 2×` is neutral to mildly negative (`−0.012` to `+0.003`), except when starting from the under-fitting `hier_mae_pretrain` initialization (`+0.0143`).

---

## 6. Compute Units & Figures

- **Total Colab T4 CU Spend:** **23.42 CU** (`162.38 → 138.96 CU`, including the `1.07 CU` pilot, retries, and all 6 execution batches; well under the `30 CU` checkpoint and `35 CU` hard cap). Active sessions: **0**.
- **Generated Figures (local `runs/v2_mamba_suite/figures/`, excluded from Git):**
  - [accuracy_vs_runtime.png](file:///home/gokul-p/Project/OV-Augment-US/runs/v2_mamba_suite/figures/accuracy_vs_runtime.png)
  - [accuracy_vs_vram.png](file:///home/gokul-p/Project/OV-Augment-US/runs/v2_mamba_suite/figures/accuracy_vs_vram.png)
  - [suite_results_table.csv](file:///home/gokul-p/Project/OV-Augment-US/runs/v2_mamba_suite/suite_results_table.csv)
  - [suite_analysis.json](file:///home/gokul-p/Project/OV-Augment-US/runs/v2_mamba_suite/suite_analysis.json)

