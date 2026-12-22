#!/usr/bin/env python3
"""
scripts/experiments/run_phase6_pilot.py

Phase 6 Section 6: Fold-0 Inner-Split Diffusion Pilot on T4:
  - Uses Fold 0 inner patient-level train/val split (45 train / 12 val patients).
  - Benchmarks 2,000, 4,000, and 8,000 optimizer steps (batch_size=16, EMA=0.999).
  - Verifies DDIM (50 steps, eta=0) sampling + VAE denormalization/decoding throughput.
  - Verifies interrupted-training checkpoint recovery.
"""

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generators.latent_dataset import LatentNormalizer, load_frozen_vae
from src.generators.latent_diffusion import LatentDiffusion3D
from src.generators.latent_unet3d import LatentUNet3D
from src.training.diffusion_trainer import DiffusionTrainer
from src.utils.reproducibility import set_deterministic_seed


def main() -> None:
    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_dir = REPO_ROOT / "runs/phase5_vae/fold_0"
    out_dir = REPO_ROOT / "runs/phase6_diffusion/pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    lat_payload = torch.load(vae_dir / "latents_fold_0.pt", map_location="cpu", weights_only=False)
    latents = lat_payload["latents"].float()
    labels = lat_payload["labels"]
    pids = lat_payload["patient_ids"]
    vids = lat_payload["volume_ids"]

    # Same inner patient-level split as Phase 5 pilot
    unique_pids = sorted(set(pids))
    rng = np.random.default_rng(42)
    perm_pids = rng.permutation(unique_pids).tolist()
    inner_val_pids = set(perm_pids[:12])

    tr_idx = [i for i, p in enumerate(pids) if p not in inner_val_pids]
    va_idx = [i for i, p in enumerate(pids) if p in inner_val_pids]

    # Normalize strictly using inner-train latents
    inner_norm = LatentNormalizer.from_latents(latents[tr_idx])
    z_tr = inner_norm.normalize(latents[tr_idx])
    z_va = inner_norm.normalize(latents[va_idx])
    y_tr = torch.tensor([labels[i] for i in tr_idx], dtype=torch.float32)
    y_va = torch.tensor([labels[i] for i in va_idx], dtype=torch.float32)

    ds_tr = TensorDataset(z_tr, y_tr, torch.arange(len(tr_idx)), torch.arange(len(tr_idx)))
    ds_va = TensorDataset(z_va, y_va, torch.arange(len(va_idx)), torch.arange(len(va_idx)))
    dl_tr = DataLoader(ds_tr, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(42))
    dl_va = DataLoader(ds_va, batch_size=16, shuffle=False)

    # Train up to 8,000 steps and log val_loss_ema every 500 steps (covers 2k, 4k, 8k!)
    unet = LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2))
    diff = LatentDiffusion3D(unet, num_timesteps=1000)
    trainer = DiffusionTrainer(diff, device=device, learning_rate=1e-4, weight_decay=1e-4, ema_decay=0.999, use_amp=True)

    stats = trainer.fit(
        dl_tr,
        max_steps=8000,
        val_loader=dl_va,
        eval_every=500,
        checkpoint_path=out_dir / "pilot_diff_8k.pt",
        resume=False,
    )

    # Extract 2k, 4k, 8k checkpoints/metrics from history
    hist = stats["history"]
    milestones = {h["step"]: h for h in hist if h["step"] in (2000, 4000, 6000, 8000)}

    # DDIM 50-step sampling + VAE decoding throughput benchmark (8 samples)
    vae = load_frozen_vae(vae_dir / "vae_fold_0.pt", device)
    diff.backbone = trainer.ema_backbone
    t0 = time.time()
    gen = torch.Generator(device=device).manual_seed(5000)
    y_samp = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device)
    z_samp_norm = diff.ddim_sample(8, y_samp, num_steps=50, eta=0.0, generator=gen)
    z_samp = inner_norm.denormalize(z_samp_norm)
    x_dec = vae.decode(z_samp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_sec = time.time() - t0

    # Checkpoint recovery check (100 steps vs 50+50)
    set_deterministic_seed(77)
    d1 = LatentDiffusion3D(LatentUNet3D(), num_timesteps=1000)
    t1 = DiffusionTrainer(d1, device=device, use_amp=True)
    t1.fit(DataLoader(ds_tr, batch_size=16, shuffle=False), max_steps=100, resume=False)

    set_deterministic_seed(77)
    d2 = LatentDiffusion3D(LatentUNet3D(), num_timesteps=1000)
    t2 = DiffusionTrainer(d2, device=device, use_amp=True)
    ck = out_dir / "rec_ckpt.pt"
    t2.fit(DataLoader(ds_tr, batch_size=16, shuffle=False), max_steps=50, checkpoint_path=ck, resume=False)
    t2.fit(DataLoader(ds_tr, batch_size=16, shuffle=False), max_steps=100, checkpoint_path=ck, resume=True)
    rec_diff = max(float((p1.cpu() - p2.cpu()).abs().max().item()) for p1, p2 in zip(d1.backbone.parameters(), d2.backbone.parameters()))

    report = {
        "backbone_config": unet.get_config(),
        "inner_train_vols": len(tr_idx),
        "inner_val_vols": len(va_idx),
        "train_duration_8k_sec": stats["train_duration_sec"],
        "throughput_samples_per_sec": stats["throughput_samples_per_sec"],
        "peak_vram_mb": stats["peak_vram_mb"],
        "milestones": milestones,
        "ddim_50_8vols_sec": round(gen_sec, 3),
        "latency_per_vol_sec": round(gen_sec / 8.0, 4),
        "decoded_shape": list(x_dec.shape),
        "decoded_range": [round(float(x_dec.min()), 4), round(float(x_dec.max()), 4)],
        "recovery_max_weight_diff": rec_diff,
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "pilot_history.json").write_text(json.dumps(hist, indent=2))

    # Plot train vs val MSE loss
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot([h["step"] for h in hist], [h["train_loss"] for h in hist], label="Inner-Train MSE")
    ax.plot([h["step"] for h in hist], [h["val_loss_ema"] for h in hist], label="Inner-Val EMA MSE")
    ax.set_xlabel("Optimizer Step"); ax.set_ylabel("Epsilon-Prediction MSE")
    ax.set_title("Phase 6 Diffusion Pilot (Fold 0 Inner Split, Batch=16)")
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    fig.savefig(out_dir / "pilot_loss_curve.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "pilot_loss_curve.pdf", bbox_inches="tight")
    plt.close(fig)

    print("[p6-pilot]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

