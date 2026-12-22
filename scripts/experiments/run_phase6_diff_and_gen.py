#!/usr/bin/env python3
"""
scripts/experiments/run_phase6_diff_and_gen.py

Phase 6 Sections 7, 8, 9, 12:
  - Trains 5 independent fold-specific LatentDiffusion3D models (4,000 steps, batch=16, EMA=0.999).
  - Generates nested A4 (2x, 4x, 8x) class-conditioned latent datasets (50-step DDIM, eta=0).
  - Saves compact float16 latent tensors + portable manifests with hashes/checksums.
  - Runs all-5-fold quality, class-conditioning, and memorization audits.
"""

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.conventional import tensor_sha256
from src.data.dataset import resolve_cancer_mamba_root
from src.data.manifest import ManifestEntry, build_fold_manifest, save_manifest, verify_no_leakage
from src.generators.latent_dataset import LatentNormalizer, load_frozen_vae
from src.generators.latent_diffusion import LatentDiffusion3D
from src.generators.latent_unet3d import LatentUNet3D
from src.training.diffusion_trainer import DiffusionTrainer
from src.utils.reproducibility import set_deterministic_seed, sha256_file


@torch.no_grad()
def audit_fold_a4(
    fold: int,
    entries_real_train: List[ManifestEntry],
    z_a4_denorm: torch.Tensor,
    y_a4: List[int],
    z_real_denorm: torch.Tensor,
    y_real: List[int],
    vae,
    device: torch.device,
    data_root: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    # Decode A4 latents in batches (benchmarking decode throughput)
    t_dec0 = time.time()
    n_check = min(131, z_a4_denorm.size(0))
    synth_vols = []
    for start in range(0, n_check, 16):
        zb = z_a4_denorm[start:start + 16].to(device)
        xb = vae.decode(zb).cpu().float()
        synth_vols.append(xb)
    synth_t = torch.cat(synth_vols, dim=0)
    decode_sec = time.time() - t_dec0

    real_vols = []
    for e in entries_real_train:
        p = Path(e.file_path)
        if not p.exists() and not p.is_absolute():
            p = data_root / p
        pl = torch.load(p, map_location="cpu", weights_only=False)
        v = (pl["volume"] if isinstance(pl, dict) else pl).float()
        if v.ndim == 3:
            v = v.unsqueeze(0)
        real_vols.append(v)
    real_t = torch.stack(real_vols, dim=0)

    nan_cnt = int(torch.isnan(synth_t).sum().item())
    inf_cnt = int(torch.isinf(synth_t).sum().item())

    r_flat = torch.nn.functional.avg_pool3d(real_t, 4).view(real_t.size(0), -1)
    s_flat = torch.nn.functional.avg_pool3d(synth_t, 4).view(synth_t.size(0), -1)
    d_sr = torch.cdist(s_flat, r_flat, p=1) / r_flat.size(1)
    d_rr = torch.cdist(r_flat, r_flat, p=1) / r_flat.size(1)
    d_rr.fill_diagonal_(1e9)
    d_ss = torch.cdist(s_flat, s_flat, p=1) / s_flat.size(1)
    d_ss.fill_diagonal_(1e9)

    # Class-conditioning diagnostics (class 0 vs class 1 in latent & voxel space)
    y_a4_t = torch.tensor(y_a4[:n_check])
    z_sub = z_a4_denorm[:n_check]
    z_c0 = z_sub[y_a4_t == 0]
    z_c1 = z_sub[y_a4_t == 1]
    latent_c0_c1_l2 = float((z_c0.mean(dim=0) - z_c1.mean(dim=0)).pow(2).mean().sqrt().item()) if (len(z_c0) > 0 and len(z_c1) > 0) else 0.0

    y_real_t = torch.tensor(y_real)
    zr_c0 = z_real_denorm[y_real_t == 0]
    zr_c1 = z_real_denorm[y_real_t == 1]
    real_latent_c0_c1_l2 = float((zr_c0.mean(dim=0) - zr_c1.mean(dim=0)).pow(2).mean().sqrt().item())

    if fold == 0:
        fig, axes = plt.subplots(2, 6, figsize=(13, 4.5))
        mid = 40
        idx0 = int((y_a4_t == 0).nonzero(as_tuple=True)[0][0].item())
        idx1 = int((y_a4_t == 1).nonzero(as_tuple=True)[0][0].item())
        for r, (idx, cls_lbl) in enumerate([(idx0, 0), (idx1, 1)]):
            vs = synth_t[idx, 0].numpy()
            panels = [
                (vs[mid], f"A4 Class {cls_lbl} Axial"),
                (vs[:, mid], f"A4 Class {cls_lbl} Coronal"),
                (vs[:, :, mid], f"A4 Class {cls_lbl} Sagittal"),
                (real_t[r, 0, mid].numpy(), f"Real Sample {r} Axial"),
                (real_t[r, 0, :, mid].numpy(), "Real Coronal"),
                (real_t[r, 0, :, :, mid].numpy(), "Real Sagittal"),
            ]
            for c, (img, ttl) in enumerate(panels):
                axes[r, c].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
                if r == 0:
                    axes[r, c].set_title(ttl, fontsize=8.5)
                axes[r, c].axis("off")
        fig.suptitle("Phase 6 A4 Class-Conditional Diffusion Samples vs Real CT (Fold 0)", fontsize=10)
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "a4_class_slices_fold0.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / "a4_class_slices_fold0.pdf", bbox_inches="tight")
        plt.close(fig)

    return {
        "fold": fold,
        "n_audited": n_check,
        "decode_sec": round(decode_sec, 3),
        "nan_voxels": nan_cnt,
        "inf_voxels": inf_cnt,
        "real_mean": round(float(real_t.mean()), 4),
        "real_std": round(float(real_t.std()), 4),
        "a4_mean": round(float(synth_t.mean()), 4),
        "a4_std": round(float(synth_t.std()), 4),
        "synth_to_real_nn_l1_mean": round(float(d_sr.min(dim=1).values.mean()), 4),
        "synth_to_real_nn_l1_min": round(float(d_sr.min(dim=1).values.min()), 4),
        "real_to_real_nn_l1_mean": round(float(d_rr.min(dim=1).values.mean()), 4),
        "synth_to_synth_nn_l1_min": round(float(d_ss.min(dim=1).values.min()), 4),
        "near_duplicates_lt_1e-3": int((d_ss.min(dim=1).values < 1e-3).sum().item()),
        "a4_latent_c0_c1_rmse": round(latent_c0_c1_l2, 4),
        "real_latent_c0_c1_rmse": round(real_latent_c0_c1_l2, 4),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root(None)
    vae_root = REPO_ROOT / "runs/phase5_vae"
    out_root = REPO_ROOT / "runs/phase6_diffusion"
    out_root.mkdir(parents=True, exist_ok=True)

    patient_index_path = data_root / "data/processed/patient_index.json"
    splits_path = data_root / "data/splits/folds_v1.json"

    fold_reports = []
    for val_fold in range(5):
        fdir = out_root / f"fold_{val_fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        gen_seed = 4000 + val_fold
        aug_seed = 5000 + val_fold
        set_deterministic_seed(gen_seed)

        vdir = vae_root / f"fold_{val_fold}"
        vae_ckpt_path = vdir / f"vae_fold_{val_fold}.pt"
        vae_hash = sha256_file(vae_ckpt_path)
        lat_payload = torch.load(vdir / f"latents_fold_{val_fold}.pt", map_location="cpu", weights_only=False)
        norm = LatentNormalizer.from_json(vdir / f"latent_norm_fold_{val_fold}.json")

        z_norm = norm.normalize(lat_payload["latents"].float())
        y_real = lat_payload["labels"]
        ds_lat = TensorDataset(z_norm, torch.tensor(y_real, dtype=torch.float32), torch.arange(len(y_real)), torch.arange(len(y_real)))
        dl_lat = DataLoader(ds_lat, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(gen_seed))

        unet = LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2))
        diff = LatentDiffusion3D(unet, num_timesteps=1000)
        trainer = DiffusionTrainer(diff, device=device, learning_rate=1e-4, weight_decay=1e-4, ema_decay=0.999, use_amp=True)

        diff_ckpt = fdir / f"diffusion_fold_{val_fold}.pt"
        if not diff_ckpt.exists():
            t_stats = trainer.fit(dl_lat, max_steps=4000, checkpoint_path=diff_ckpt, resume=True)
        else:
            trainer.load_checkpoint(diff_ckpt)
            t_stats = {"steps": 4000, "resumed": True}
        diff_hash = sha256_file(diff_ckpt)

        # Build class-balanced nested synthetic latents (2x, 4x, 8x) via 50-step DDIM (eta=0)
        entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[val_fold], data_root=data_root)
        train_entries = [e for e in entries if e.split == "train"]
        eval_entries = [e for e in entries if e.split != "train"]
        n_orig = len(train_entries)
        p_pos = sum(1 for e in train_entries if int(round(e.label)) == 1) / float(n_orig)

        # Generate in blocks of n_orig (block 0 -> 2x, blocks 0..2 -> 4x, blocks 0..6 -> 8x)
        # so every expansion level preserves exact class proportions and nesting!
        diff.backbone = trainer.ema_backbone
        samp_gen = torch.Generator(device=device).manual_seed(aug_seed)
        t_samp0 = time.time()
        all_z_denorm, all_y = [], []
        for blk in range(7):
            n_pos_b = int(round(n_orig * p_pos))
            n_neg_b = n_orig - n_pos_b
            yb = torch.tensor([0] * n_neg_b + [1] * n_pos_b, dtype=torch.long)
            perm = torch.randperm(n_orig, generator=torch.Generator().manual_seed(aug_seed + blk))
            yb = yb[perm]
            z_b_norm = diff.ddim_sample(n_orig, yb, num_steps=50, eta=0.0, generator=samp_gen)
            z_b_denorm = norm.denormalize(z_b_norm).cpu().half()
            all_z_denorm.append(z_b_denorm)
            all_y.extend(yb.tolist())
        samp_sec = round(time.time() - t_samp0, 3)

        z_a4_cat = torch.cat(all_z_denorm, dim=0)  # (7 * n_orig, 8, 10, 10, 10) float16
        lat_a4_path = fdir / f"latents_a4_fold_{val_fold}.pt"
        torch.save({"latents": z_a4_cat, "labels": all_y, "aug_seed": aug_seed, "ddim_steps": 50}, lat_a4_path)

        synth_entries: List[ManifestEntry] = []
        for k in range(7 * n_orig):
            l_chk = tensor_sha256(z_a4_cat[k])[:16]
            synth_entries.append(
                ManifestEntry(
                    volume_id=f"SYNTH_A4_f{val_fold}_s{aug_seed}_{k:04d}",
                    patient_id=None,
                    source_volume_ids=[],
                    fold=val_fold,
                    split="train",
                    label=float(all_y[k]),
                    is_synthetic=True,
                    augmentation_method="A4",
                    augmentation_params={
                        "synth_idx": k,
                        "sampling": "DDIM",
                        "ddim_steps": 50,
                        "eta": 0.0,
                        "vae_ckpt_sha256": vae_hash[:12],
                        "latent_sha256": l_chk,
                    },
                    seed=aug_seed,
                    generator_checkpoint_id=diff_hash[:12],
                    file_path=str(lat_a4_path),
                )
            )

        manifest_hashes = {}
        for exp in (2, 4, 8):
            comb = list(train_entries) + synth_entries[: (exp - 1) * n_orig] + list(eval_entries)
            verify_no_leakage(comb, val_folds=[val_fold])
            m = save_manifest(comb, fdir, stem=f"manifest_a4_x{exp}")
            manifest_hashes[str(exp)] = m["checksum"]

        vae = load_frozen_vae(vae_ckpt_path, device)
        audit = audit_fold_a4(
            val_fold, train_entries, z_a4_cat.float(), all_y,
            lat_payload["latents"].float(), y_real, vae, device, data_root, out_root,
        )

        frep = {
            "fold": val_fold,
            "n_orig_train": n_orig,
            "diffusion_checkpoint_sha256": diff_hash,
            "vae_checkpoint_sha256": vae_hash,
            "train_stats": {k: v for k, v in t_stats.items() if k != "history"},
            "sampling_7blocks_sec": samp_sec,
            "latency_per_latent_sec": round(samp_sec / (7 * n_orig), 4),
            "manifest_hashes": manifest_hashes,
            "audit": audit,
        }
        (fdir / "diffusion_fold_report.json").write_text(json.dumps(frep, indent=2))
        fold_reports.append(frep)
        print(f"[p6-diff] Fold {val_fold} | samp={samp_sec}s | nn_sr={audit['synth_to_real_nn_l1_mean']} | c0_c1_rmse={audit['a4_latent_c0_c1_rmse']}")

        del vae, diff, trainer, unet, z_a4_cat
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_root / "all_folds_diffusion_summary.json").write_text(json.dumps(fold_reports, indent=2))


if __name__ == "__main__":
    main()

