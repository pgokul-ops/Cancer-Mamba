#!/usr/bin/env python3
"""
scripts/experiments/plot_mixup_slices.py

Generates a panel of matched original and Mixup-interpolated axial, coronal, and
sagittal CT slices (PNG + PDF), explicitly labeled as synthetic training
interpolations rather than newly acquired clinical CT scans.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.mixup import Mixup3D
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest


def main() -> None:
    data_root = resolve_cancer_mamba_root(None)
    out_dir = REPO_ROOT / "runs" / "phase4_mixup" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[0],
        data_root=data_root,
    )
    ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=False)
    xs, ys = [], []
    for i in range(4):
        v, y, _, _ = ds[i]
        xs.append(v)
        ys.append(y.view(1))
    xb = torch.stack(xs, dim=0)
    yb = torch.stack(ys, dim=0)

    mixup = Mixup3D(alpha=0.2, seed=4200)
    mx, my = mixup(xb, yb)
    lam = mixup.lambdas[0]

    fig, axes = plt.subplots(2, 6, figsize=(14, 5.5))
    mid = 40
    for r in range(2):
        vo = xb[r, 0].numpy()
        vm = mx[r, 0].numpy()
        panels = [
            (vo[mid, :, :], f"Orig A (y={float(yb[r]):.0f}) Axial"),
            (vm[mid, :, :], f"Mixed (y={float(my[r]):.2f}) Axial"),
            (vo[:, mid, :], "Orig Coronal"),
            (vm[:, mid, :], "Mixed Coronal"),
            (vo[:, :, mid], "Orig Sagittal"),
            (vm[:, :, mid], "Mixed Sagittal"),
        ]
        for c, (img, title) in enumerate(panels):
            axes[r, c].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            if r == 0:
                axes[r, c].set_title(title, fontsize=9)
            else:
                axes[r, c].set_title(f"y={float(my[r]):.2f}" if "Mixed" in title else "", fontsize=8)
            axes[r, c].axis("off")

    fig.suptitle(
        f"3D Mixup (alpha=0.2, lambda={lam:.3f}): Synthetic Training Interpolations (Not Realistic Clinical CT Scans)",
        fontsize=11,
    )
    fig.savefig(out_dir / "mixup_matched_slices.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "mixup_matched_slices.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[mixup-slices] Saved PNG+PDF in {out_dir}")


if __name__ == "__main__":
    main()

