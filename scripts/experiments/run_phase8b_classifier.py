#!/usr/bin/env python3
"""Phase 8B Step 9: Downstream TinyCNN3D matrix for G1 and G2 (3 methods x 2 reps x 3 seeds x 5 folds = 90 trajectories at budgets [480, 1920])."""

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

from scripts.experiments.run_phase5_classifier import PreloadedTensorDataset, build_fold_tensors
from scripts.experiments.run_phase8_budget_ablation import (
    _decode_latent_file,
    _restore_rng_state,
    _save_rng_state,
)
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


METHODS = ["A3_x8", "A4_x8", "A5_x8"]
BUDGETS = [480, 1920]


def run_replicate_trajectory(
    rep_id: int,
    method: str,
    seed: int,
    fold: int,
    budgets: List[int],
    out_root: Path,
    device: torch.device,
    data_root: Path,
) -> List[Dict[str, Any]]:
    done_all = all(
        (out_root / f"G{rep_id}_{method}_b{b}_s{seed}" / f"fold_{fold}" / "metrics.json").exists()
        for b in budgets
    )
    if done_all:
        return [
            json.loads((out_root / f"G{rep_id}_{method}_b{b}_s{seed}" / f"fold_{fold}" / "metrics.json").read_text())
            for b in budgets
        ]

    fold_seed = seed * 100 + fold
    set_deterministic_seed(fold_seed)

    entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[fold],
        data_root=data_root,
    )
    verify_no_leakage(entries, val_folds=[fold])
    val_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)

    rep_fold_dir = REPO_ROOT / "runs" / "phase8b_generators" / f"G{rep_id}" / f"fold_{fold}"
    if method == "A3_x8":
        train_ds = build_fold_tensors(
            rep_fold_dir / "manifest_a3_x8.json", rep_fold_dir, fold, data_root, device
        )
        n_real = sum(1 for e in entries if e.split == "train")
    else:
        real_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
        real_vols = torch.stack([real_ds[i][0] for i in range(len(real_ds))], dim=0)
        real_labels = [float(real_ds[i][1]) for i in range(len(real_ds))]
        real_pids = [real_ds[i][2] for i in range(len(real_ds))]
        real_vids = [real_ds[i][3] for i in range(len(real_ds))]
        n_real = len(real_vols)
        n_synth = 7 * n_real
        lat_name = f"latents_a4_fold_{fold}.pt" if method == "A4_x8" else f"latents_a5_fold_{fold}.pt"
        prefix = f"SYNTH_G{rep_id}_{method[:2]}"
        synth_vols, synth_labels, synth_pids, synth_vids = _decode_latent_file(
            rep_fold_dir / lat_name, rep_fold_dir / f"vae_fold_{fold}.pt", n_synth, prefix, fold, device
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

    traj_dir = out_root / "trajectories" / f"G{rep_id}_{method}_s{seed}" / f"fold_{fold}"
    traj_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = traj_dir / "checkpoint_last.pt"

    results = []
    cum_sec = 0.0
    max_vram = 0.0
    for b in sorted(budgets):
        b_dir = out_root / f"G{rep_id}_{method}_b{b}_s{seed}" / f"fold_{fold}"
        b_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        fit_stats = trainer.fit(
            train_loader=train_loader,
            max_optimizer_steps=max(budgets),
            checkpoint_path=ckpt_path,
            resume=True,
            stop_after_steps=b,
        )
        cum_sec += time.time() - t0
        max_vram = max(max_vram, float(fit_stats["peak_vram_mb"]))

        snap = _save_rng_state()
        eval_res = trainer.evaluate(val_loader, threshold=0.5)
        trainer.model.train()
        _restore_rng_state(snap)

        for fname, rows in [
            ("patient_predictions.csv", eval_res["patient_table"]),
            ("volume_predictions.csv", eval_res["volume_table"]),
        ]:
            if rows:
                with open(b_dir / fname, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

        m_out = {
            "replicate": f"G{rep_id}",
            "method": method,
            "budget_steps": b,
            "fold": fold,
            "seed": seed,
            "fold_seed": fold_seed,
            "param_count": 73097,
            "n_train_real": n_real,
            "n_train_total": len(train_ds),
            "optimizer_steps": fit_stats["optimizer_steps"],
            "cumulative_train_duration_sec": round(cum_sec, 2),
            "peak_vram_mb": round(max_vram, 2),
            "patient_level": eval_res["patient_level"],
            "volume_level": eval_res["volume_level"],
        }
        (b_dir / "metrics.json").write_text(json.dumps(m_out, indent=2))
        results.append(m_out)

    del train_ds, val_ds, model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replicates", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 200])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root()

    if args.smoke:
        out_root = REPO_ROOT / "runs" / "phase8b_matrix" / "smoke"
        res = run_replicate_trajectory(1, "A5_x8", 42, 0, BUDGETS, out_root, device, data_root)
        print("[SMOKE] G1 A5_x8 f0 s42:", [(r["budget_steps"], r["patient_level"]["roc_auc"]) for r in res], flush=True)
        return

    out_root = REPO_ROOT / "runs" / "phase8b_matrix"
    total = len(args.replicates) * len(args.methods) * len(args.seeds) * len(args.folds)
    done = 0
    for rep_id in args.replicates:
        for method in args.methods:
            for seed in args.seeds:
                for fold in args.folds:
                    res = run_replicate_trajectory(rep_id, method, seed, fold, BUDGETS, out_root, device, data_root)
                    done += 1
                    aucs = ", ".join(f"b{r['budget_steps']}={r['patient_level']['roc_auc']:.4f}" for r in res)
                    print(f"[{done}/{total}] G{rep_id}_{method}_s{seed} f{fold}: {aucs}", flush=True)


if __name__ == "__main__":
    main()

