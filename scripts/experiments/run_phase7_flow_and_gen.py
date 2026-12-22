#!/usr/bin/env python3
"""Phase 7: Train 5 fold-specific RectifiedFlow3D generators and generate nested A5 datasets (2x, 4x, 8x)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.generators.latent_dataset import LatentNormalizer, load_frozen_vae
from src.generators.latent_unet3d import LatentUNet3D
from src.generators.rectified_flow import RectifiedFlow3D
from src.training.diffusion_trainer import DiffusionTrainer
from src.utils.reproducibility import set_deterministic_seed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pairwise_l2_nn(query: np.ndarray, ref: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Compute nearest-neighbor L2 distance from each row of query to ref."""
    q_flat = query.reshape(len(query), -1).astype(np.float32)
    r_flat = ref.reshape(len(ref), -1).astype(np.float32)
    q_sq = np.sum(q_flat ** 2, axis=1, keepdims=True)
    r_sq = np.sum(r_flat ** 2, axis=1, keepdims=True).T
    dists_sq = np.maximum(q_sq + r_sq - 2.0 * (q_flat @ r_flat.T), 0.0)
    dists = np.sqrt(dists_sq)
    if exclude_self and len(query) == len(ref):
        np.fill_diagonal(dists, np.inf)
    return np.min(dists, axis=1)


def audit_fold_a5(
    fold: int,
    real_latents_norm: torch.Tensor,
    real_labels: List[int],
    synth_latents_denorm: torch.Tensor,
    synth_labels: List[int],
    normalizer: LatentNormalizer,
    vae: torch.nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """Run quality, class-conditioning, and memorization audit on generated A5 samples."""
    synth_norm = normalizer.normalize(synth_latents_denorm).cpu().numpy()
    real_norm = real_latents_norm.cpu().numpy()
    r_lbl = np.array(real_labels, dtype=np.int64)
    s_lbl = np.array(synth_labels, dtype=np.int64)

    nan_count = int(np.isnan(synth_norm).sum())
    inf_count = int(np.isinf(synth_norm).sum())

    # Nearest-neighbor distances in normalized latent space
    r2r_nn = _pairwise_l2_nn(real_norm, real_norm, exclude_self=True)
    s2r_nn = _pairwise_l2_nn(synth_norm, real_norm, exclude_self=False)
    s2s_nn = _pairwise_l2_nn(synth_norm, synth_norm, exclude_self=True)

    near_dup_thresh = 0.05 * float(np.median(r2r_nn))
    near_dup_rate = float(np.mean(s2r_nn < near_dup_thresh))

    # Class separation (L2 between class-0 and class-1 mean latents)
    r_c0 = real_norm[r_lbl == 0]
    r_c1 = real_norm[r_lbl == 1]
    s_c0 = synth_norm[s_lbl == 0]
    s_c1 = synth_norm[s_lbl == 1]

    real_class_sep = float(np.linalg.norm(r_c0.mean(axis=0) - r_c1.mean(axis=0)))
    synth_class_sep = float(np.linalg.norm(s_c0.mean(axis=0) - s_c1.mean(axis=0)))

    # Per-class diversity (mean L2 distance to class centroid)
    def _div(arr: np.ndarray) -> float:
        diff = (arr - arr.mean(axis=0, keepdims=True)).reshape(len(arr), -1)
        return float(np.mean(np.linalg.norm(diff, axis=1)))

    real_div_c0 = _div(r_c0)
    real_div_c1 = _div(r_c1)
    synth_div_c0 = _div(s_c0)
    synth_div_c1 = _div(s_c1)

    # Decode a subset (up to 64 volumes) to inspect voxel intensity distribution
    n_dec = min(64, len(synth_latents_denorm))
    dec_means, dec_stds = [], []
    dec_nan, dec_inf = 0, 0
    dec_min, dec_max = 1.0, 0.0
    vae.eval()
    with torch.no_grad():
        for i in range(0, n_dec, 8):
            z_b = synth_latents_denorm[i : i + 8].to(device)
            x_b = vae.decode(z_b).cpu()
            dec_nan += int(torch.isnan(x_b).sum().item())
            dec_inf += int(torch.isinf(x_b).sum().item())
            dec_min = min(dec_min, float(x_b.min().item()))
            dec_max = max(dec_max, float(x_b.max().item()))
            dec_means.append(float(x_b.mean().item()))
            dec_stds.append(float(x_b.std().item()))

    return {
        "fold": fold,
        "n_real": int(len(real_norm)),
        "n_synth": int(len(synth_norm)),
        "latent_nan": nan_count,
        "latent_inf": inf_count,
        "latent_mean": float(synth_norm.mean()),
        "latent_std": float(synth_norm.std()),
        "real_latent_mean": float(real_norm.mean()),
        "real_latent_std": float(real_norm.std()),
        "r2r_nn_mean": float(r2r_nn.mean()),
        "r2r_nn_std": float(r2r_nn.std()),
        "s2r_nn_mean": float(s2r_nn.mean()),
        "s2r_nn_std": float(s2r_nn.std()),
        "s2s_nn_mean": float(s2s_nn.mean()),
        "s2s_nn_std": float(s2s_nn.std()),
        "near_dup_rate": near_dup_rate,
        "real_class_sep": real_class_sep,
        "synth_class_sep": synth_class_sep,
        "real_div_c0": real_div_c0,
        "real_div_c1": real_div_c1,
        "synth_div_c0": synth_div_c0,
        "synth_div_c1": synth_div_c1,
        "decoded_nan": dec_nan,
        "decoded_inf": dec_inf,
        "decoded_min": dec_min,
        "decoded_max": dec_max,
        "decoded_mean": float(np.mean(dec_means)),
        "decoded_std": float(np.mean(dec_stds)),
    }


def save_fold0_slice_panel(
    synth_latents_denorm: torch.Tensor,
    synth_labels: List[int],
    vae: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
) -> None:
    """Decode one Class-0 and one Class-1 sample from Fold 0 and plot axial/coronal/sagittal slices."""
    idx0 = synth_labels.index(0)
    idx1 = synth_labels.index(1)
    vae.eval()
    with torch.no_grad():
        z_pair = torch.stack([synth_latents_denorm[idx0], synth_latents_denorm[idx1]]).to(device)
        vols = vae.decode(z_pair).squeeze(1).cpu().numpy()  # (2, 80, 80, 80)

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    mid = 40
    titles = ["Axial (z=40)", "Coronal (y=40)", "Sagittal (x=40)"]
    for row, (vol, cls_name) in enumerate([(vols[0], "Class 0 (Surv <= 5y)"), (vols[1], "Class 1 (Surv > 5y)")]):
        slices = [vol[mid, :, :], vol[:, mid, :], vol[:, :, mid]]
        for col, (sl, t) in enumerate(zip(slices, titles)):
            ax = axes[row, col]
            ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
            if row == 0:
                ax.set_title(t, fontsize=10)
            if col == 0:
                ax.set_ylabel(cls_name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Phase 7 A5 Rectified Flow (Euler-50) — Fold 0 Representative Slices", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "a5_class_slices_fold0.png", dpi=200)
    fig.savefig(out_dir / "a5_class_slices_fold0.pdf")
    plt.close(fig)


def run_fold(
    fold: int,
    max_steps: int,
    batch_size: int,
    num_steps_ode: int,
    device: torch.device,
    out_root: Path,
) -> Dict[str, Any]:
    fold_dir = out_root / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    vae_dir = REPO_ROOT / "runs" / "phase5_vae" / f"fold_{fold}"
    vae_ckpt = vae_dir / f"vae_fold_{fold}.pt"
    latents_path = vae_dir / f"latents_fold_{fold}.pt"
    norm_path = vae_dir / f"latent_norm_fold_{fold}.json"

    vae_sha = sha256_file(vae_ckpt)
    norm_sha = sha256_file(norm_path)
    latents_sha = sha256_file(latents_path)

    # Verify patient-level leakage against splits
    data_root = resolve_cancer_mamba_root()
    entries = build_fold_manifest(
        patient_index_path=data_root / "data" / "processed" / "patient_index.json",
        splits_path=data_root / "data" / "splits" / "folds_v1.json",
        val_folds=[fold],
        data_root=data_root,
    )
    verify_no_leakage(entries, val_folds=[fold])
    latent_data = torch.load(latents_path, map_location="cpu", weights_only=False)
    train_pids = set(latent_data["patient_ids"])
    eval_pids = {e.patient_id for e in entries if e.split == "val"}
    assert not (train_pids & eval_pids), f"LEAKAGE in Phase7 Flow Fold {fold}: {train_pids & eval_pids}"

    normalizer = LatentNormalizer.from_json(norm_path)
    raw_latents = latent_data["latents"].float()
    norm_latents = normalizer.normalize(raw_latents)
    labels = [int(x) for x in latent_data["labels"]]
    labels_t = torch.tensor(labels, dtype=torch.long)

    gen_seed = 4000 + fold
    aug_seed = 5000 + fold
    set_deterministic_seed(gen_seed)

    backbone = LatentUNet3D(
        latent_channels=8,
        base_channels=32,
        channel_mults=(1, 2),
        num_classes=2,
        cond_dim=128,
    )
    param_count = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    rf_model = RectifiedFlow3D(backbone)

    class _Latent4TupleDataset(Dataset):
        def __init__(self, z, y, pids, vids):
            self.z, self.y, self.pids, self.vids = z, y, pids, vids
        def __len__(self):
            return len(self.z)
        def __getitem__(self, idx):
            return self.z[idx], self.y[idx], self.pids[idx], self.vids[idx]

    dataset = _Latent4TupleDataset(norm_latents, labels_t, latent_data["patient_ids"], latent_data["volume_ids"])
    dl_gen = torch.Generator().manual_seed(gen_seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False, generator=dl_gen)

    trainer = DiffusionTrainer(
        rf_model,
        device=device,
        learning_rate=1e-4,
        weight_decay=1e-4,
        ema_decay=0.999,
        use_amp=True,
        max_grad_norm=1.0,
    )

    ckpt_path = fold_dir / f"flow_fold_{fold}.pt"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    history = trainer.fit(
        loader,
        max_steps=max_steps,
        val_loader=None,
        eval_every=500,
        checkpoint_path=ckpt_path,
        resume=True,
    )
    train_sec = time.time() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    # Load EMA backbone weights into rf_model for deterministic generation
    ckpt_loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
    rf_model.backbone.load_state_dict(ckpt_loaded["ema_backbone_state_dict"])
    rf_model.to(device).eval()
    flow_sha = sha256_file(ckpt_path)

    with open(fold_dir / f"flow_history_fold_{fold}.json", "w") as f:
        json.dump(history["history"], f, indent=2)

    # Generate 7 nested blocks matching original class counts (n_0, n_1) -> 2x, 4x, 8x
    n_orig = len(labels)
    n_0 = sum(1 for y in labels if y == 0)
    n_1 = sum(1 for y in labels if y == 1)

    gen_rng = torch.Generator(device=device).manual_seed(aug_seed)
    all_synth_denorm = []
    all_synth_labels: List[int] = []
    all_block_ids: List[int] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_gen0 = time.time()
    for block_idx in range(1, 8):
        block_y = torch.tensor([0] * n_0 + [1] * n_1, dtype=torch.long, device=device)
        z_norm_gen, diag = rf_model.sample_ode(
            num_samples=n_orig,
            y=block_y,
            latent_shape=(8, 10, 10, 10),
            num_steps=num_steps_ode,
            method="euler",
            generator=gen_rng,
            return_diagnostics=True,
        )
        assert diag["nan_steps"] == 0, f"NaN encountered during Fold {fold} block {block_idx} sampling!"
        z_denorm = normalizer.denormalize(z_norm_gen.cpu())
        all_synth_denorm.append(z_denorm)
        all_synth_labels.extend(block_y.cpu().tolist())
        all_block_ids.extend([block_idx] * n_orig)
    gen_sec = time.time() - t_gen0
    gen_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    synth_latents_cat = torch.cat(all_synth_denorm, dim=0)  # (7 * n_orig, 8, 10, 10, 10)
    synth_pt_path = fold_dir / f"latents_a5_fold_{fold}.pt"
    torch.save(
        {
            "latents": synth_latents_cat.half(),
            "labels": all_synth_labels,
            "block_ids": all_block_ids,
            "fold": fold,
            "aug_seed": aug_seed,
            "gen_seed": gen_seed,
            "sampler": "euler",
            "num_steps": num_steps_ode,
            "flow_checkpoint_sha256": flow_sha,
            "vae_checkpoint_sha256": vae_sha,
            "latent_norm_sha256": norm_sha,
        },
        synth_pt_path,
    )
    synth_sha = sha256_file(synth_pt_path)

    # Save nested manifests for x2 (block 1), x4 (blocks 1..3), x8 (blocks 1..7)
    exp_blocks = {"x2": 1, "x4": 3, "x8": 7}
    manifest_counts = {}
    for exp_name, max_blk in exp_blocks.items():
        rows = []
        for i in range(n_orig):
            rows.append(
                {
                    "sample_id": f"real_f{fold}_{latent_data['volume_ids'][i]}",
                    "fold": fold,
                    "split": "train",
                    "patient_id": latent_data["patient_ids"][i],
                    "volume_id": latent_data["volume_ids"][i],
                    "label": labels[i],
                    "is_synthetic": False,
                    "method": "A0",
                    "block_id": 0,
                    "seed": gen_seed,
                    "checkpoint_sha256": latents_sha,
                }
            )
        n_synth_exp = max_blk * n_orig
        for j in range(n_synth_exp):
            rows.append(
                {
                    "sample_id": f"a5_f{fold}_b{all_block_ids[j]}_{j}",
                    "fold": fold,
                    "split": "train",
                    "patient_id": f"SYNTH_A5_F{fold}_{j}",
                    "volume_id": f"SYNTH_A5_F{fold}_{j}",
                    "label": all_synth_labels[j],
                    "is_synthetic": True,
                    "method": "A5_rectified_flow",
                    "block_id": all_block_ids[j],
                    "seed": aug_seed,
                    "checkpoint_sha256": flow_sha,
                }
            )
        manifest_counts[exp_name] = len(rows)
        m_json = fold_dir / f"manifest_a5_{exp_name}.json"
        m_csv = fold_dir / f"manifest_a5_{exp_name}.csv"
        with open(m_json, "w") as f:
            json.dump(
                {
                    "fold": fold,
                    "expansion": exp_name,
                    "n_real": n_orig,
                    "n_synth": n_synth_exp,
                    "n_total": len(rows),
                    "synth_latents_sha256": synth_sha,
                    "rows": rows,
                },
                f,
                indent=2,
            )
        with open(m_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    vae = load_frozen_vae(vae_ckpt, device)
    audit = audit_fold_a5(
        fold=fold,
        real_latents_norm=norm_latents,
        real_labels=labels,
        synth_latents_denorm=synth_latents_cat.float(),
        synth_labels=all_synth_labels,
        normalizer=normalizer,
        vae=vae,
        device=device,
    )
    if fold == 0:
        save_fold0_slice_panel(synth_latents_cat.float(), all_synth_labels, vae, device, out_root)

    return {
        "fold": fold,
        "param_count": param_count,
        "gen_seed": gen_seed,
        "aug_seed": aug_seed,
        "max_steps": max_steps,
        "train_duration_sec": round(train_sec, 2),
        "train_peak_vram_mb": round(peak_vram_mb, 2),
        "gen_duration_sec": round(gen_sec, 2),
        "gen_peak_vram_mb": round(gen_vram_mb, 2),
        "final_train_loss": round(float(history["history"][-1]["train_loss"]), 6) if history.get("history") else None,
        "manifest_counts": manifest_counts,
        "flow_checkpoint_sha256": flow_sha,
        "synth_latents_sha256": synth_sha,
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: 5-fold RectifiedFlow3D training and A5 generation")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ode-steps", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = REPO_ROOT / "runs" / "phase7_flow"
    out_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for f in args.folds:
        print(f"=== Phase 7 Rectified Flow: Fold {f} (device={device}) ===", flush=True)
        res = run_fold(
            fold=f,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            num_steps_ode=args.ode_steps,
            device=device,
            out_root=out_root,
        )
        summaries.append(res)
        print(
            f"Fold {f} done: train={res['train_duration_sec']}s, gen={res['gen_duration_sec']}s, "
            f"s2r_nn={res['audit']['s2r_nn_mean']:.3f}, class_sep={res['audit']['synth_class_sep']:.3f}",
            flush=True,
        )

    summary_path = out_root / "all_folds_flow_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"folds": summaries}, f, indent=2)
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
