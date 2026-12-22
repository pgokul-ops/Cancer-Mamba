#!/usr/bin/env python3
"""
scripts/experiments/run_vae_pilot.py

Phase 5 Section 5 & 6:
  - Fold 0 inner patient-level train/val split (from Fold 0 training patients ONLY).
  - Trains SpatialVAE3D(latent_channels=8) for 800 steps on T4.
  - Evaluates MAE, MSE, PSNR, SSIM, KL, per-channel variance, throughput, VRAM.
  - Generates matched Axial/Coronal/Sagittal original vs reconstructed slices,
    error maps, and convergence curves (PNG + PDF).
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import ManifestEntry, build_fold_manifest
from src.generators.vae3d import SpatialVAE3D
from src.generators.vae_trainer import VAETrainer
from src.utils.reproducibility import set_deterministic_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Fold 0 Inner-Split VAE Pilot")
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--kl-weight", type=float, default=0.01)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase5_vae/pilot"))
    args = parser.parse_args()

    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root(None)

    base_entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[0],
        data_root=data_root,
    )
    train_only = [e for e in base_entries if e.split == "train"]
    outer_val_pids = {e.patient_id for e in base_entries if e.split == "val"}

    # Inner patient-level split (45 inner train / 12 inner val) from Fold 0 train patients
    train_pids = sorted({e.patient_id for e in train_only if e.patient_id is not None})
    rng = np.random.default_rng(42)
    perm_pids = rng.permutation(train_pids).tolist()
    inner_val_pids = set(perm_pids[:12])
    inner_train_pids = set(perm_pids[12:])
    assert not (inner_val_pids & outer_val_pids) and not (inner_train_pids & outer_val_pids)

    inner_entries = []
    for e in train_only:
        sp = "val" if e.patient_id in inner_val_pids else "train"
        inner_entries.append(ManifestEntry(**{**e.to_dict(), "split": sp}))

    ds_tr = OVAugmentDataset(inner_entries, split="train", data_root=data_root, preload=True)
    ds_va = OVAugmentDataset(inner_entries, split="val", data_root=data_root, preload=True)
    dl_tr = DataLoader(ds_tr, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42))
    dl_va = DataLoader(ds_va, batch_size=4, shuffle=False)

    vae = SpatialVAE3D(in_channels=1, latent_channels=args.latent_channels)
    trainer = VAETrainer(
        vae,
        device=device,
        learning_rate=3e-4,
        kl_weight=args.kl_weight,
        kl_warmup_steps=min(200, args.max_steps // 2),
        use_amp=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_stats = trainer.fit(dl_tr, max_steps=args.max_steps, checkpoint_path=args.out_dir / "pilot_vae.pt", resume=False)
    eval_stats = trainer.evaluate_reconstruction(dl_va)

    report = {
        "model_config": vae.get_config(),
        "inner_train_patients": len(inner_train_pids),
        "inner_val_patients": len(inner_val_pids),
        "inner_train_volumes": len(ds_tr),
        "inner_val_volumes": len(ds_va),
        "train_stats": {k: v for k, v in train_stats.items() if k != "history"},
        "eval_stats": eval_stats,
    }
    (args.out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2))
    (args.out_dir / "pilot_history.json").write_text(json.dumps(train_stats["history"], indent=2))

    # Plots: 1) Training loss curves
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    hist = train_stats["history"]
    steps = [h["step"] for h in hist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(steps, [h["recon_loss"] for h in hist], label="L1 Recon Loss")
    ax1.plot(steps, [h["total_loss"] for h in hist], linestyle="--", label="Total Loss")
    ax1.set_xlabel("Step"); ax1.set_ylabel("Loss"); ax1.set_title("VAE Pilot Reconstruction Loss")
    ax1.legend(frameon=False); ax1.grid(alpha=0.25)

    ax2.plot(steps, [h["kl_loss"] for h in hist], color="#d62728", label="KL / element")
    ax2.set_xlabel("Step"); ax2.set_ylabel("KL"); ax2.set_title("VAE Pilot KL Divergence")
    ax2.legend(frameon=False); ax2.grid(alpha=0.25)
    fig.savefig(fig_dir / "vae_pilot_loss.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "vae_pilot_loss.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2) Matched Axial/Coronal/Sagittal + Error maps for 2 inner-val volumes
    vae.eval()
    fig, axes = plt.subplots(2, 9, figsize=(16, 4.5))
    mid = 40
    with torch.no_grad():
        for r in range(2):
            v, _, pid, _ = ds_va[r]
            xh = vae.reconstruct(v.unsqueeze(0).to(device)).squeeze(0).cpu()
            err = (v - xh).abs()
            vo, vr, er = v.squeeze(0).numpy(), xh.squeeze(0).numpy(), err.squeeze(0).numpy()
            panels = [
                (vo[mid], f"{pid}\nOrig Ax"), (vr[mid], "Recon Ax"), (er[mid], "|Err| Ax"),
                (vo[:, mid], "Orig Cor"), (vr[:, mid], "Recon Cor"), (er[:, mid], "|Err| Cor"),
                (vo[:, :, mid], "Orig Sag"), (vr[:, :, mid], "Recon Sag"), (er[:, :, mid], "|Err| Sag"),
            ]
            for c, (img, ttl) in enumerate(panels):
                cmap = "hot" if "|Err|" in ttl else "gray"
                axes[r, c].imshow(img, cmap=cmap, vmin=0.0, vmax=(0.4 if "|Err|" in ttl else 1.0))
                if r == 0:
                    axes[r, c].set_title(ttl, fontsize=8)
                axes[r, c].axis("off")
    fig.suptitle(f"Fold-0 Inner-Val SpatialVAE3D (C={args.latent_channels}) | MAE={eval_stats['mae']:.4f}, SSIM={eval_stats['ssim']:.4f}, PSNR={eval_stats['psnr_db']:.2f}dB", fontsize=10)
    fig.savefig(fig_dir / "vae_pilot_reconstructions.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "vae_pilot_reconstructions.pdf", bbox_inches="tight")
    plt.close(fig)

    print("[vae-pilot]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

