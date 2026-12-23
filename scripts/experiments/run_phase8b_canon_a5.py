#!/usr/bin/env python3
"""Phase 8B Step 1: Complete canonical protocol correction for A5_x2 and A5_x4 at 480 steps (30 runs)."""

from __future__ import annotations

import argparse
import csv
import gc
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
from scripts.experiments.run_phase8_budget_ablation import _decode_latent_file
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


def run_single(
    exp_tag: str,
    expansion_factor: int,
    seed: int,
    fold: int,
    out_root: Path,
    device: torch.device,
    data_root: Path,
) -> Dict[str, Any]:
    run_dir = out_root / f"{exp_tag}_b480_s{seed}" / f"fold_{fold}"
    m_path = run_dir / "metrics.json"
    if m_path.exists():
        return json.loads(m_path.read_text())

    run_dir.mkdir(parents=True, exist_ok=True)
    fold_seed = seed * 100 + fold
    set_deterministic_seed(fold_seed)

    entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[fold],
        data_root=data_root,
    )
    verify_no_leakage(entries, val_folds=[fold])
    real_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
    val_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)

    real_vols = torch.stack([real_ds[i][0] for i in range(len(real_ds))], dim=0)
    real_labels = [float(real_ds[i][1]) for i in range(len(real_ds))]
    real_pids = [real_ds[i][2] for i in range(len(real_ds))]
    real_vids = [real_ds[i][3] for i in range(len(real_ds))]

    n_orig = len(real_vols)
    n_synth = (expansion_factor - 1) * n_orig
    vae_ckpt = REPO_ROOT / "runs" / "phase5_vae" / f"fold_{fold}" / f"vae_fold_{fold}.pt"
    lat_pt = REPO_ROOT / "runs" / "phase7_flow" / f"fold_{fold}" / f"latents_a5_fold_{fold}.pt"

    synth_vols, synth_labels, synth_pids, synth_vids = _decode_latent_file(
        lat_pt, vae_ckpt, n_synth, "SYNTH_A5", fold, device
    )
    train_ds = PreloadedTensorDataset(
        torch.cat([real_vols, synth_vols], dim=0),
        real_labels + synth_labels,
        real_pids + synth_pids,
        real_vids + synth_vids,
    )
    sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        sampler=sampler,
        shuffle=False,
        generator=torch.Generator().manual_seed(fold_seed),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

    model = TinyCNN3D(in_channels=1, num_classes=1)
    assert get_model_param_count(model) == 73097
    trainer = OVTrainer(
        model=model,
        device=device,
        learning_rate=0.001,
        weight_decay=0.0001,
        pos_weight=0.6,
        use_amp=True,
        grad_accum_steps=1,
        max_grad_norm=1.0,
    )
    t0 = time.time()
    fit_stats = trainer.fit(train_loader, max_optimizer_steps=480, checkpoint_path=run_dir / "checkpoint.pt", resume=True)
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

    res = {
        "experiment": exp_tag,
        "expansion_factor": expansion_factor,
        "budget_steps": 480,
        "fold": fold,
        "seed": seed,
        "fold_seed": fold_seed,
        "param_count": 73097,
        "n_train_real": n_orig,
        "n_train_total": len(train_ds),
        "optimizer_steps": fit_stats["optimizer_steps"],
        "train_duration_sec": round(train_sec, 2),
        "peak_vram_mb": round(fit_stats["peak_vram_mb"], 2),
        "patient_level": eval_res["patient_level"],
        "volume_level": eval_res["volume_level"],
    }
    m_path.write_text(json.dumps(res, indent=2))
    del train_ds, val_ds, model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 200])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root()
    out_root = REPO_ROOT / "runs" / "phase8b_canon_a5"

    total = 2 * len(args.seeds) * len(args.folds)
    done = 0
    for tag, factor in [("A5_x2", 2), ("A5_x4", 4)]:
        for seed in args.seeds:
            for fold in args.folds:
                res = run_single(tag, factor, seed, fold, out_root, device, data_root)
                done += 1
                print(
                    f"[{done}/{total}] {tag}_b480_s{seed} f{fold} (fold_seed={res['fold_seed']}): "
                    f"AUC={res['patient_level']['roc_auc']:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()

