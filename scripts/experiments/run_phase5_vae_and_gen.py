#!/usr/bin/env python3
"""
scripts/experiments/run_phase5_vae_and_gen.py

Phase 5 Sections 4, 7, 8, 9, 10, 13:
  - Trains 5 fold-specific SpatialVAE3D(latent_channels=8) models (800 steps each).
  - Exports frozen VAE checkpoints, fold-specific latents, and training-only normalizers
    for Phases 6-7 (Diffusion / Rectified Flow).
  - Generates A3-R (2x) and nested A3 (2x, 4x, 8x) datasets & manifests.
  - Runs synthetic quality & memorization audit on Fold 0.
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
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, save_manifest
from src.generators.latent_dataset import LatentNormalizer
from src.generators.latent_interpolation import (
    build_a3_nested_interpolation,
    build_a3r_reconstruction_manifest,
)
from src.generators.vae3d import SpatialVAE3D
from src.generators.vae_trainer import VAETrainer
from src.utils.reproducibility import set_deterministic_seed, sha256_file


@torch.no_grad()
def encode_train_latents(vae: SpatialVAE3D, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    vae.eval()
    mus, labels, pids, vids = [], [], [], []
    for x, y, p, v in loader:
        mu, _ = vae.encode(x.to(device))
        mus.append(mu.cpu().float())
        labels.extend([int(round(float(yi))) for yi in y.tolist()])
        pids.extend(list(p))
        vids.extend(list(v))
    return {
        "latents": torch.cat(mus, dim=0),
        "labels": labels,
        "patient_ids": pids,
        "volume_ids": vids,
    }


def run_memorization_and_quality_audit(
    fold0_entries_a3: List[Any],
    latents_mu: torch.Tensor,
    data_root: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    train_real = [e for e in fold0_entries_a3 if e.split == "train" and not e.is_synthetic]
    train_synth = [e for e in fold0_entries_a3 if e.split == "train" and e.is_synthetic]

    real_vols = []
    for e in train_real:
        p = Path(e.file_path)
        if not p.exists() and not p.is_absolute():
            p = data_root / p
        pl = torch.load(p, map_location="cpu", weights_only=False)
        v = (pl["volume"] if isinstance(pl, dict) else pl).float()
        if v.ndim == 3:
            v = v.unsqueeze(0)
        real_vols.append(v)
    real_t = torch.stack(real_vols, dim=0)  # (131, 1, 80, 80, 80)

    # Audit first 50 synthetic samples (or all 131 in 2x)
    n_audit = min(131, len(train_synth))
    synth_vols = []
    nan_cnt, inf_cnt = 0, 0
    for e in train_synth[:n_audit]:
        pl = torch.load(e.file_path, map_location="cpu", weights_only=False)
        v = pl["volume"].float()
        if torch.isnan(v).any():
            nan_cnt += 1
        if torch.isinf(v).any():
            inf_cnt += 1
        synth_vols.append(v)
    synth_t = torch.stack(synth_vols, dim=0)

    # Nearest-neighbour L1 distance (flattened 4x downsampled for fast exact comparison)
    r_flat = torch.nn.functional.avg_pool3d(real_t, 4).view(real_t.size(0), -1)
    s_flat = torch.nn.functional.avg_pool3d(synth_t, 4).view(synth_t.size(0), -1)
    d_sr = torch.cdist(s_flat, r_flat, p=1) / r_flat.size(1)
    nn_sr = d_sr.min(dim=1).values

    d_rr = torch.cdist(r_flat, r_flat, p=1) / r_flat.size(1)
    d_rr.fill_diagonal_(1e9)
    nn_rr = d_rr.min(dim=1).values

    # Pairwise synthetic-to-synthetic min distance (duplicate check)
    d_ss = torch.cdist(s_flat, s_flat, p=1) / s_flat.size(1)
    d_ss.fill_diagonal_(1e9)
    nn_ss = d_ss.min(dim=1).values

    # Anchor/partner slice panel for first 2 synthetic volumes
    fig, axes = plt.subplots(2, 9, figsize=(16, 4.5))
    mid = 40
    real_map = {e.volume_id: real_vols[i].squeeze(0).numpy() for i, e in enumerate(train_real)}
    for r in range(2):
        se = train_synth[r]
        anc_id, part_id = se.source_volume_ids[0], se.source_volume_ids[1]
        va, vp, vs = real_map[anc_id], real_map[part_id], synth_vols[r].squeeze(0).numpy()
        panels = [
            (va[mid], "Anchor Ax"), (vs[mid], f"Synth (t={se.augmentation_params['t']:.2f}) Ax"), (vp[mid], "Partner Ax"),
            (va[:, mid], "Anchor Cor"), (vs[:, mid], "Synth Cor"), (vp[:, mid], "Partner Cor"),
            (va[:, :, mid], "Anchor Sag"), (vs[:, :, mid], "Synth Sag"), (vp[:, :, mid], "Partner Sag"),
        ]
        for c, (img, ttl) in enumerate(panels):
            axes[r, c].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            if r == 0:
                axes[r, c].set_title(ttl, fontsize=8)
            axes[r, c].axis("off")
    fig.suptitle("Phase 5 A3 Latent Interpolation: Anchor, Synthetic, and Partner CT Slices (Fold 0)", fontsize=10)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "a3_synthetic_slices.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "a3_synthetic_slices.pdf", bbox_inches="tight")
    plt.close(fig)

    audit = {
        "n_audited": n_audit,
        "nan_volumes": nan_cnt,
        "inf_volumes": inf_cnt,
        "real_intensity_mean": round(float(real_t.mean()), 4),
        "real_intensity_std": round(float(real_t.std()), 4),
        "synth_intensity_mean": round(float(synth_t.mean()), 4),
        "synth_intensity_std": round(float(synth_t.std()), 4),
        "synth_to_real_nn_l1_mean": round(float(nn_sr.mean()), 4),
        "synth_to_real_nn_l1_min": round(float(nn_sr.min()), 4),
        "real_to_real_nn_l1_mean": round(float(nn_rr.mean()), 4),
        "synth_to_synth_nn_l1_min": round(float(nn_ss.min()), 4),
        "near_duplicates_lt_1e-3": int((nn_ss < 1e-3).sum().item()),
    }
    (out_dir / "a3_memorization_audit.json").write_text(json.dumps(audit, indent=2))
    print("[audit]", json.dumps(audit, indent=2))
    return audit


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root(None)
    out_root = Path("runs/phase5_vae")
    out_root.mkdir(parents=True, exist_ok=True)

    patient_index_path = data_root / "data/processed/patient_index.json"
    splits_path = data_root / "data/splits/folds_v1.json"

    fold_reports = []
    for val_fold in range(5):
        fdir = out_root / f"fold_{val_fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        gen_seed = 3000 + val_fold
        aug_seed = 2000 + val_fold
        set_deterministic_seed(gen_seed)

        entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[val_fold], data_root=data_root)
        ds_tr = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
        dl_tr_shuf = DataLoader(ds_tr, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(gen_seed))
        dl_tr_seq = DataLoader(ds_tr, batch_size=4, shuffle=False)

        ckpt_path = fdir / f"vae_fold_{val_fold}.pt"
        vae = SpatialVAE3D(in_channels=1, latent_channels=8)
        trainer = VAETrainer(vae, device=device, learning_rate=3e-4, kl_weight=0.01, kl_warmup_steps=200, use_amp=True)

        if not ckpt_path.exists():
            train_stats = trainer.fit(dl_tr_shuf, max_steps=800, checkpoint_path=ckpt_path, resume=True)
        else:
            trainer.load_checkpoint(ckpt_path)
            train_stats = {"steps": 800, "resumed": True}

        ckpt_hash = sha256_file(ckpt_path)
        eval_tr = trainer.evaluate_reconstruction(dl_tr_seq)

        # Export fold-specific latents & training-only normalizer (for Phases 6-7)
        lat_payload = encode_train_latents(vae, dl_tr_seq, device)
        lat_path = fdir / f"latents_fold_{val_fold}.pt"
        torch.save(lat_payload, lat_path)
        norm = LatentNormalizer.from_latents(lat_payload["latents"])
        norm_path = fdir / f"latent_norm_fold_{val_fold}.json"
        norm_path.write_text(json.dumps(norm.to_dict(), indent=2))

        # Generate A3-R (2x) and nested A3 (2x, 4x, 8x) manifests (decode to /tmp only for Fold 0 audit)
        t_g0 = time.time()
        a3r_entries = build_a3r_reconstruction_manifest(
            entries, vae, device, fdir / "a3r_volumes", ckpt_hash[:12], data_root, save_tensors=False
        )
        a3r_meta = save_manifest(a3r_entries, fdir, stem="manifest_a3r_x2")

        nested_a3 = build_a3_nested_interpolation(
            entries, lat_payload["latents"], vae, device, Path("/tmp/phase5_audit"), ckpt_hash[:12],
            aug_seed=aug_seed, max_expansion=8, save_tensors=(val_fold == 0),
        )
        a3_metas = {exp: save_manifest(ents, fdir, stem=f"manifest_a3_x{exp}") for exp, ents in nested_a3.items()}
        gen_sec = round(time.time() - t_g0, 2)

        if val_fold == 0:
            run_memorization_and_quality_audit(nested_a3[2], lat_payload["latents"], data_root, out_root)
            import shutil
            shutil.rmtree("/tmp/phase5_audit", ignore_errors=True)

        frep = {
            "fold": val_fold,
            "n_train_volumes": len(ds_tr),
            "vae_checkpoint_sha256": ckpt_hash,
            "train_stats": {k: v for k, v in train_stats.items() if k != "history"},
            "train_recon_eval": eval_tr,
            "latent_norm": norm.to_dict(),
            "a3r_x2_checksum": a3r_meta["checksum"],
            "a3_checksums": {str(k): v["checksum"] for k, v in a3_metas.items()},
            "generation_sec": gen_sec,
        }
        (fdir / "vae_fold_report.json").write_text(json.dumps(frep, indent=2))
        fold_reports.append(frep)
        print(f"[vae-gen] Fold {val_fold} | MAE={eval_tr['mae']:.4f} | SSIM={eval_tr['ssim']:.4f} | gen={gen_sec}s")

        del ds_tr, dl_tr_shuf, dl_tr_seq, vae, trainer, lat_payload
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_root / "all_folds_vae_summary.json").write_text(json.dumps(fold_reports, indent=2))


if __name__ == "__main__":
    main()

