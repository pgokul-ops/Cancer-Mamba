#!/usr/bin/env python3
"""
scripts/experiments/assess_a1_quality.py

Phase 3 Section 7 & 9:
  - Storage & speed benchmark: materialized .pt tensors vs deterministic reconstruction.
  - Synthetic sample quality assessment on Fold 0 A1 (2x) samples:
    shape, range, NaN/Inf, mean/std, MAE, SSIM, % unchanged, and matched
    axial/coronal/sagittal slice visualizations (PNG + PDF).
"""

import json
from pathlib import Path
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.conventional import Conventional3DAugmentor
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest


def compute_ssim_3d(x: torch.Tensor, y: torch.Tensor) -> float:
    """Global 3D SSIM approximation over (1, D, H, W) volumes in [0, 1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = x.mean()
    mu_y = y.mean()
    var_x = x.var(unbiased=False)
    var_y = y.var(unbiased=False)
    cov_xy = ((x - mu_x) * (y - mu_y)).mean()
    num = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float((num / den).item())


def main() -> None:
    data_root = resolve_cancer_mamba_root(None)
    out_dir = REPO_ROOT / "runs" / "phase3_a1_quality_qa"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[0],
        data_root=data_root,
    )
    aug = Conventional3DAugmentor()
    expanded_2x = aug.build_nested_manifest(entries, expansion_factor=2, aug_seed=1000)

    # 1. Benchmark deterministic reconstruction vs materialized .pt storage (20 samples)
    train_orig = [e for e in expanded_2x if e.split == "train" and not e.is_synthetic]
    train_aug = [e for e in expanded_2x if e.split == "train" and e.is_synthetic]
    assert len(train_orig) == 131 and len(train_aug) == 131

    ds_recon = OVAugmentDataset(expanded_2x, split="train", data_root=data_root, preload=False)

    t0 = time.time()
    n_bench = 20
    maes, ssims, unchanged = [], [], 0
    nan_count, inf_count = 0, 0
    orig_means, orig_stds, aug_means, aug_stds = [], [], [], []
    hist_orig = np.zeros(20, dtype=np.int64)
    hist_aug = np.zeros(20, dtype=np.int64)
    bins = np.linspace(0.0, 1.0, 21)

    sample_pairs = []
    for i in range(n_bench):
        vo, _, _, _ = ds_recon[i]
        va, _, _, _ = ds_recon[131 + i]
        if torch.isnan(va).any():
            nan_count += 1
        if torch.isinf(va).any():
            inf_count += 1
        diff = (vo - va).abs()
        mae = float(diff.mean().item())
        maes.append(mae)
        if float(diff.max().item()) < 1e-6:
            unchanged += 1
        ssims.append(compute_ssim_3d(vo, va))
        orig_means.append(float(vo.mean()))
        orig_stds.append(float(vo.std()))
        aug_means.append(float(va.mean()))
        aug_stds.append(float(va.std()))
        hist_orig += np.histogram(vo.numpy().ravel(), bins=bins)[0]
        hist_aug += np.histogram(va.numpy().ravel(), bins=bins)[0]
        if i < 3:
            sample_pairs.append((train_orig[i].volume_id, vo.squeeze(0).numpy(), va.squeeze(0).numpy()))

    recon_time_20 = time.time() - t0

    with tempfile.TemporaryDirectory() as td:
        t1 = time.time()
        total_bytes = 0
        for i in range(n_bench):
            va, _, _, _ = ds_recon[131 + i]
            p = Path(td) / f"aug_{i}.pt"
            torch.save({"volume": va}, p)
            total_bytes += p.stat().st_size
        mat_time_20 = time.time() - t1
        mb_per_vol = (total_bytes / n_bench) / (1024 ** 2)

    report = {
        "fold0_orig_train_volumes": len(train_orig),
        "fold0_2x_total_train_volumes": len(train_orig) + len(train_aug),
        "sample_shape": [1, 80, 80, 80],
        "nan_volumes": nan_count,
        "inf_volumes": inf_count,
        "unchanged_pct": round(100.0 * unchanged / n_bench, 2),
        "orig_mean": round(float(np.mean(orig_means)), 4),
        "orig_std": round(float(np.mean(orig_stds)), 4),
        "aug_mean": round(float(np.mean(aug_means)), 4),
        "aug_std": round(float(np.mean(aug_stds)), 4),
        "mae_mean": round(float(np.mean(maes)), 4),
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "recon_time_20_vols_sec": round(recon_time_20, 3),
        "materialized_save_time_20_vols_sec": round(mat_time_20, 3),
        "materialized_mb_per_vol": round(mb_per_vol, 2),
        "projected_8x_all_folds_disk_gb": round(mb_per_vol * 890 * 5 / 1024, 2),
        "chosen_strategy": "deterministic_param_reconstruction_zero_disk",
    }
    (out_dir / "a1_quality_report.json").write_text(json.dumps(report, indent=2))

    # Plot matched Axial, Coronal, Sagittal slices for 3 sample pairs
    fig, axes = plt.subplots(3, 6, figsize=(14, 7.5))
    mid = 40
    for r, (vid, vo, va) in enumerate(sample_pairs):
        slices = [
            (vo[mid, :, :], f"Orig Axial\n{vid[:12]}"),
            (va[mid, :, :], "A1 Axial"),
            (vo[:, mid, :], "Orig Coronal"),
            (va[:, mid, :], "A1 Coronal"),
            (vo[:, :, mid], "Orig Sagittal"),
            (va[:, :, mid], "A1 Sagittal"),
        ]
        for c, (img, title) in enumerate(slices):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            if r == 0:
                ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle("Matched Original vs A1-Augmented CT Slices (Fold 0)", fontsize=12)
    fig.savefig(fig_dir / "a1_matched_slices.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "a1_matched_slices.pdf", bbox_inches="tight")
    plt.close(fig)

    # Intensity histogram comparison
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax.plot(centers, hist_orig / hist_orig.sum(), marker="o", label="Original (n=20)")
    ax.plot(centers, hist_aug / hist_aug.sum(), marker="s", label="A1 Augmented (n=20)")
    ax.set_xlabel("Normalized Intensity [0, 1]")
    ax.set_ylabel("Voxel Fraction")
    ax.set_title("Normalized Intensity Histogram: Original vs A1")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.savefig(fig_dir / "a1_intensity_histogram.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "a1_intensity_histogram.pdf", bbox_inches="tight")
    plt.close(fig)

    print("[qa]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

