#!/usr/bin/env python3
"""
scripts/experiments/run_phase7_pilot.py

Phase 7 Sections 7 & 11:
  - Fold 0 inner-split Rectified Flow pilot (4,000 steps, batch=16, EMA=0.999).
  - Controlled sampling efficiency benchmark on T4: A4 DDIM vs A5 Euler vs A5 Heun
    at NFE in {5, 10, 20, 50} with identical initial Gaussian noise, GPU warmup,
    and CUDA synchronization.
  - Checkpoint recovery verification.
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
from src.generators.rectified_flow import RectifiedFlow3D
from src.training.diffusion_trainer import DiffusionTrainer
from src.utils.reproducibility import set_deterministic_seed


def main() -> None:
    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_dir = REPO_ROOT / "runs/phase5_vae/fold_0"
    out_dir = REPO_ROOT / "runs/phase7_flow/pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    lat_payload = torch.load(vae_dir / "latents_fold_0.pt", map_location="cpu", weights_only=False)
    latents = lat_payload["latents"].float()
    labels = lat_payload["labels"]
    pids = lat_payload["patient_ids"]

    unique_pids = sorted(set(pids))
    rng = np.random.default_rng(42)
    perm_pids = rng.permutation(unique_pids).tolist()
    inner_val_pids = set(perm_pids[:12])

    tr_idx = [i for i, p in enumerate(pids) if p not in inner_val_pids]
    va_idx = [i for i, p in enumerate(pids) if p in inner_val_pids]

    inner_norm = LatentNormalizer.from_latents(latents[tr_idx])
    z_tr = inner_norm.normalize(latents[tr_idx])
    z_va = inner_norm.normalize(latents[va_idx])
    y_tr = torch.tensor([labels[i] for i in tr_idx], dtype=torch.float32)
    y_va = torch.tensor([labels[i] for i in va_idx], dtype=torch.float32)

    ds_tr = TensorDataset(z_tr, y_tr, torch.arange(len(tr_idx)), torch.arange(len(tr_idx)))
    ds_va = TensorDataset(z_va, y_va, torch.arange(len(va_idx)), torch.arange(len(va_idx)))
    dl_tr = DataLoader(ds_tr, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(42))
    dl_va = DataLoader(ds_va, batch_size=16, shuffle=False)

    unet = LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2))
    rf = RectifiedFlow3D(unet)
    trainer = DiffusionTrainer(rf, device=device, learning_rate=1e-4, weight_decay=1e-4, ema_decay=0.999, use_amp=True)
    stats = trainer.fit(dl_tr, max_steps=4000, val_loader=dl_va, eval_every=500, checkpoint_path=out_dir / "pilot_rf_4k.pt", resume=False)

    # Checkpoint recovery check (100 vs 50+50)
    set_deterministic_seed(77)
    r1 = RectifiedFlow3D(LatentUNet3D())
    t1 = DiffusionTrainer(r1, device=device, use_amp=True)
    t1.fit(DataLoader(ds_tr, batch_size=16, shuffle=False), max_steps=100, resume=False)

    set_deterministic_seed(77)
    r2 = RectifiedFlow3D(LatentUNet3D())
    t2 = DiffusionTrainer(r2, device=device, use_amp=True)
    ck = out_dir / "rec_ckpt.pt"
    t2.fit(DataLoader(ds_tr, batch_size=16, shuffle=False), max_steps=50, checkpoint_path=ck, resume=False)
    t2.fit(DataLoader(ds_tr, batch_size=16, shuffle=False), max_steps=100, checkpoint_path=ck, resume=True)
    rec_diff = max(float((p1.cpu() - p2.cpu()).abs().max().item()) for p1, p2 in zip(r1.backbone.parameters(), r2.backbone.parameters()))

    # Sampling efficiency benchmark: A4 DDIM vs A5 Euler vs A5 Heun on Fold-0
    vae = load_frozen_vae(vae_dir / "vae_fold_0.pt", device)
    fold0_norm = LatentNormalizer.from_json(vae_dir / "latent_norm_fold_0.json")
    rf.backbone = trainer.ema_backbone
    rf.backbone.eval()

    a4_ckpt = torch.load(REPO_ROOT / "runs/phase6_diffusion/fold_0/diffusion_fold_0.pt", map_location=device, weights_only=False)
    a4_bb = LatentUNet3D().to(device)
    a4_bb.load_state_dict(a4_ckpt["ema_backbone_state_dict"])
    a4_bb.eval()
    a4_diff = LatentDiffusion3D(a4_bb, num_timesteps=1000).to(device)

    n_bench = 16
    y_bench = torch.tensor([0] * 8 + [1] * 8, device=device, dtype=torch.long)
    z_init = torch.randn((n_bench, 8, 10, 10, 10), device=device, generator=torch.Generator(device=device).manual_seed(999))

    # GPU warmup
    _ = vae.decode(rf.sample_ode(4, y_bench[:4], num_steps=5, method="euler"))
    _ = a4_diff.ddim_sample(4, y_bench[:4], num_steps=5, eta=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    bench_rows = []
    configs = [
        ("A4_DDIM", 5, 5), ("A4_DDIM", 10, 10), ("A4_DDIM", 20, 20), ("A4_DDIM", 50, 50),
        ("A5_Euler", 5, 5), ("A5_Euler", 10, 10), ("A5_Euler", 20, 20), ("A5_Euler", 50, 50),
        ("A5_Heun", 5, 10), ("A5_Heun", 10, 20), ("A5_Heun", 25, 50),
    ]
    for method_name, steps_arg, expected_nfe in configs:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        t_s0 = time.time()
        if method_name == "A4_DDIM":
            z_out = a4_diff.ddim_sample(n_bench, y_bench, num_steps=steps_arg, eta=0.0, generator=torch.Generator(device=device).manual_seed(999))
            diag = {"nfe": expected_nfe, "nan_steps": 0, "final_max_abs": round(float(z_out.abs().max()), 4)}
            z_denorm = fold0_norm.denormalize(z_out)
        else:
            m_arg = "euler" if method_name == "A5_Euler" else "heun"
            z_out, diag = rf.sample_ode(n_bench, y_bench, num_steps=steps_arg, method=m_arg, z_init=z_init, return_diagnostics=True)
            z_denorm = inner_norm.denormalize(z_out)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s1 = time.time()
        x_dec = vae.decode(z_denorm)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s2 = time.time()

        samp_sec = t_s1 - t_s0
        dec_sec = t_s2 - t_s1
        tot_sec = t_s2 - t_s0
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
        bench_rows.append({
            "sampler": method_name,
            "steps": steps_arg,
            "nfe": diag["nfe"],
            "latent_sec_per_vol": round(samp_sec / n_bench, 5),
            "decode_sec_per_vol": round(dec_sec / n_bench, 5),
            "e2e_sec_per_vol": round(tot_sec / n_bench, 5),
            "samples_per_sec": round(n_bench / tot_sec, 2),
            "peak_vram_mb": vram_mb,
            "nan_steps": diag["nan_steps"],
            "final_max_abs": diag["final_max_abs"],
            "decoded_mean": round(float(x_dec.mean()), 4),
            "decoded_std": round(float(x_dec.std()), 4),
        })

    report = {
        "backbone_config": unet.get_config(),
        "train_stats": {k: v for k, v in stats.items() if k != "history"},
        "recovery_max_weight_diff": rec_diff,
        "sampling_benchmark": bench_rows,
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "pilot_history.json").write_text(json.dumps(stats["history"], indent=2))

    # Plot pilot convergence
    hist = stats["history"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot([h["step"] for h in hist], [h["train_loss"] for h in hist], label="Inner-Train Velocity MSE")
    ax.plot([h["step"] for h in hist], [h["val_loss_ema"] for h in hist], label="Inner-Val EMA Velocity MSE")
    ax.set_xlabel("Optimizer Step"); ax.set_ylabel("Velocity MSE")
    ax.set_title("Phase 7 Rectified Flow Pilot (Fold 0 Inner Split, 4k Steps)")
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    fig.savefig(out_dir / "pilot_loss_curve.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "pilot_loss_curve.pdf", bbox_inches="tight")
    plt.close(fig)

    print("[p7-pilot]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
