#!/usr/bin/env python3
"""Phase 7: Canonical TinyCNN3D downstream matrix for A5 rectified flow (x2, x4, x8 x 3 seeds x 5 folds)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase5_classifier import PreloadedTensorDataset
from src.data.dataset import build_datasets_for_fold, resolve_cancer_mamba_root
from src.data.manifest import verify_no_leakage
from src.evaluation.metrics import evaluate_predictions
from src.generators.latent_dataset import load_frozen_vae
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


def decode_a5_latents(
    fold: int,
    n_synth: int,
    device: torch.device,
) -> tuple[torch.Tensor, List[int], List[str], List[str]]:
    """Decode first n_synth nested A5 latents for fold using frozen SpatialVAE3D."""
    vae_ckpt = REPO_ROOT / "runs" / "phase5_vae" / f"fold_{fold}" / f"vae_fold_{fold}.pt"
    latents_pt = REPO_ROOT / "runs" / "phase7_flow" / f"fold_{fold}" / f"latents_a5_fold_{fold}.pt"
    data = torch.load(latents_pt, map_location="cpu", weights_only=False)

    z_all = data["latents"][:n_synth].float()
    labels = [int(y) for y in data["labels"][:n_synth]]
    pids = [f"SYNTH_A5_F{fold}_{i}" for i in range(n_synth)]
    vids = [f"SYNTH_A5_F{fold}_{i}" for i in range(n_synth)]

    vae = load_frozen_vae(vae_ckpt, device)
    vae.eval()
    decoded_chunks = []
    with torch.no_grad():
        for i in range(0, n_synth, 16):
            z_b = z_all[i : i + 16].to(device)
            x_b = vae.decode(z_b).cpu()
            decoded_chunks.append(x_b)
    decoded_vols = torch.cat(decoded_chunks, dim=0)  # (n_synth, 1, 80, 80, 80)
    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return decoded_vols, labels, pids, vids


def run_single(
    exp_tag: str,
    expansion_factor: int,
    fold: int,
    seed: int,
    out_root: Path,
    device: torch.device,
    data_root: Path,
) -> Dict[str, Any]:
    run_dir = out_root / f"{exp_tag}_s{seed}" / f"fold_{fold}"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)

    run_dir.mkdir(parents=True, exist_ok=True)
    fold_seed = seed + fold
    set_deterministic_seed(fold_seed)

    train_ds, val_ds, entries = build_datasets_for_fold(
        patient_index_path=data_root / "data" / "processed" / "patient_index.json",
        splits_path=data_root / "data" / "splits" / "folds_v1.json",
        val_fold=fold,
        data_root=data_root,
        preload=True,
    )
    verify_no_leakage(entries, val_folds=[fold])

    # Extract preloaded real training tensors
    real_vols = torch.stack([train_ds[i][0] for i in range(len(train_ds))], dim=0)
    real_labels = [int(train_ds[i][1]) for i in range(len(train_ds))]
    real_pids = [train_ds[i][2] for i in range(len(train_ds))]
    real_vids = [train_ds[i][3] for i in range(len(train_ds))]

    n_orig = len(real_vols)
    n_synth = (expansion_factor - 1) * n_orig
    synth_vols, synth_labels, synth_pids, synth_vids = decode_a5_latents(fold, n_synth, device)

    combined_vols = torch.cat([real_vols, synth_vols], dim=0)
    combined_labels = real_labels + synth_labels
    combined_pids = real_pids + synth_pids
    combined_vids = real_vids + synth_vids

    aug_train_ds = PreloadedTensorDataset(combined_vols, combined_labels, combined_pids, combined_vids)
    sampler = ResumableShuffleSampler(len(aug_train_ds), base_seed=fold_seed)
    train_loader = DataLoader(aug_train_ds, batch_size=4, sampler=sampler, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, drop_last=False)

    model = TinyCNN3D(in_channels=1, num_classes=1)
    param_count = get_model_param_count(model)
    assert param_count == 73097, f"Unexpected param_count={param_count}"

    trainer = OVTrainer(
        model=model,
        device=device,
        learning_rate=1e-3,
        weight_decay=1e-4,
        pos_weight=0.6,
        use_amp=True,
        grad_accum_steps=1,
        max_grad_norm=1.0,
    )

    t0 = time.time()
    fit_stats = trainer.fit(
        train_loader=train_loader,
        max_optimizer_steps=480,
        checkpoint_path=run_dir / "checkpoint.pt",
        resume=True,
    )
    train_sec = time.time() - t0

    eval_res = trainer.evaluate(val_loader, threshold=0.5)

    for fname, rows in [
        ("patient_predictions.csv", eval_res["patient_table"]),
        ("volume_predictions.csv", eval_res["volume_table"]),
    ]:
        if rows:
            with open(run_dir / fname, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    result = {
        "experiment": exp_tag,
        "expansion_factor": expansion_factor,
        "fold": fold,
        "seed": seed,
        "fold_seed": fold_seed,
        "param_count": param_count,
        "n_train_real": n_orig,
        "n_train_synth": n_synth,
        "n_train_total": len(aug_train_ds),
        "n_val_volumes": len(val_ds),
        "optimizer_steps": fit_stats["optimizer_steps"],
        "train_duration_sec": round(train_sec, 2),
        "peak_vram_mb": round(fit_stats["peak_vram_mb"], 2),
        "patient_level": eval_res["patient_level"],
        "volume_level": eval_res["volume_level"],
    }
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: TinyCNN3D downstream matrix for A5")
    parser.add_argument("--smoke", action="store_true", help="Run Fold 0 A5_x2 seed 42 in runs/phase7_matrix/smoke")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 200])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root()

    if args.smoke:
        out_root = REPO_ROOT / "runs" / "phase7_matrix" / "smoke"
        res = run_single("A5_x2", 2, 0, 42, out_root, device, data_root)
        print(
            f"[SMOKE] A5_x2 f0 s42: steps={res['optimizer_steps']}, "
            f"n_total={res['n_train_total']}, roc_auc={res['patient_level']['roc_auc']:.4f}",
            flush=True,
        )
        return

    out_root = REPO_ROOT / "runs" / "phase7_matrix"
    configs = [("A5_x2", 2), ("A5_x4", 4), ("A5_x8", 8)]
    total = len(configs) * len(args.seeds) * len(args.folds)
    done = 0
    for exp_tag, factor in configs:
        for seed in args.seeds:
            for fold in args.folds:
                res = run_single(exp_tag, factor, fold, seed, out_root, device, data_root)
                done += 1
                print(
                    f"[{done}/{total}] {exp_tag}_s{seed} f{fold}: "
                    f"AUC={res['patient_level']['roc_auc']:.4f}, "
                    f"time={res['train_duration_sec']}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()

