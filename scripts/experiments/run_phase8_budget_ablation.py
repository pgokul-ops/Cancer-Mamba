#!/usr/bin/env python3
"""Phase 8A: Controlled Classifier Training-Budget Ablation (480, 960, 1920 steps) across 7 methods x 3 seeds x 5 folds."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase5_classifier import PreloadedTensorDataset, build_fold_tensors
from src.augmentation.conventional import Conventional3DAugmentor, ReplicationControlAugmentor
from src.augmentation.mixup import Mixup3D
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.generators.latent_dataset import load_frozen_vae
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


ALL_METHODS = ["A0_v2", "A0-R_x8", "A1_x8", "A2_alpha02", "A3_x8", "A4_x8", "A5_x8"]
BUDGETS = [480, 960, 1920]


def verify_all_artifacts(data_root: Path) -> None:
    """Verify all required manifests, VAE checkpoints, and latent files exist."""
    assert (data_root / "data/processed/patient_index.json").exists(), "Missing patient_index.json"
    assert (data_root / "data/splits/folds_v1.json").exists(), "Missing folds_v1.json"
    for f in range(5):
        vae_dir = REPO_ROOT / "runs" / "phase5_vae" / f"fold_{f}"
        diff_dir = REPO_ROOT / "runs" / "phase6_diffusion" / f"fold_{f}"
        flow_dir = REPO_ROOT / "runs" / "phase7_flow" / f"fold_{f}"
        for p in [
            vae_dir / f"vae_fold_{f}.pt",
            vae_dir / f"latents_fold_{f}.pt",
            vae_dir / f"manifest_a3_x8.json",
            diff_dir / f"latents_a4_fold_{f}.pt",
            flow_dir / f"latents_a5_fold_{f}.pt",
        ]:
            assert p.exists(), f"Missing required artifact: {p}"
    print("[verify] All Phase 5/6/7 artifacts and manifests verified.")


def _decode_latent_file(
    latents_pt: Path,
    vae_ckpt: Path,
    n_synth: int,
    prefix: str,
    fold: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[float], List[str], List[str]]:
    data = torch.load(latents_pt, map_location="cpu", weights_only=False)
    z_all = data["latents"][:n_synth].float()
    labels = [float(y) for y in data["labels"][:n_synth]]
    pids = [f"{prefix}_F{fold}_{i}" for i in range(n_synth)]
    vids = [f"{prefix}_F{fold}_{i}" for i in range(n_synth)]

    vae = load_frozen_vae(vae_ckpt, device)
    vae.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, n_synth, 16):
            x_b = vae.decode(z_all[i : i + 16].to(device)).cpu()
            chunks.append(x_b)
    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0), labels, pids, vids


def build_method_datasets(
    method: str,
    fold: int,
    data_root: Path,
    device: torch.device,
) -> Tuple[Any, OVAugmentDataset, int, int]:
    """Build canonical (train_ds, val_ds, n_real, n_total) for the given method and fold."""
    patient_index_path = data_root / "data/processed/patient_index.json"
    splits_path = data_root / "data/splits/folds_v1.json"
    entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[fold], data_root=data_root)
    verify_no_leakage(entries, val_folds=[fold])
    n_real = sum(1 for e in entries if e.split == "train")
    val_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)

    if method in ("A0_v2", "A2_alpha02"):
        train_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
        return train_ds, val_ds, n_real, len(train_ds)

    if method == "A0-R_x8":
        exp_entries = ReplicationControlAugmentor().expand_manifest_zero_copy(entries, expansion_factor=8)
        verify_no_leakage(exp_entries, val_folds=[fold])
        train_ds = OVAugmentDataset(exp_entries, split="train", data_root=data_root, preload=True)
        return train_ds, val_ds, n_real, len(train_ds)

    if method == "A1_x8":
        exp_entries = Conventional3DAugmentor().build_nested_manifest(
            entries, expansion_factor=8, aug_seed=1000 + fold
        )
        verify_no_leakage(exp_entries, val_folds=[fold])
        train_ds = OVAugmentDataset(exp_entries, split="train", data_root=data_root, preload=True)
        return train_ds, val_ds, n_real, len(train_ds)

    vae_dir = REPO_ROOT / "runs" / "phase5_vae" / f"fold_{fold}"
    if method == "A3_x8":
        train_ds = build_fold_tensors(
            vae_dir / f"manifest_a3_x8.json", vae_dir, fold, data_root, device
        )
        return train_ds, val_ds, n_real, len(train_ds)

    if method in ("A4_x8", "A5_x8"):
        real_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
        real_vols = torch.stack([real_ds[i][0] for i in range(len(real_ds))], dim=0)
        real_labels = [float(real_ds[i][1]) for i in range(len(real_ds))]
        real_pids = [real_ds[i][2] for i in range(len(real_ds))]
        real_vids = [real_ds[i][3] for i in range(len(real_ds))]

        n_synth = 7 * n_real
        if method == "A4_x8":
            lat_pt = REPO_ROOT / "runs" / "phase6_diffusion" / f"fold_{fold}" / f"latents_a4_fold_{fold}.pt"
            prefix = "SYNTH_A4"
        else:
            lat_pt = REPO_ROOT / "runs" / "phase7_flow" / f"fold_{fold}" / f"latents_a5_fold_{fold}.pt"
            prefix = "SYNTH_A5"

        synth_vols, synth_labels, synth_pids, synth_vids = _decode_latent_file(
            lat_pt, vae_dir / f"vae_fold_{fold}.pt", n_synth, prefix, fold, device
        )
        train_ds = PreloadedTensorDataset(
            torch.cat([real_vols, synth_vols], dim=0),
            real_labels + synth_labels,
            real_pids + synth_pids,
            real_vids + synth_vids,
        )
        return train_ds, val_ds, n_real, len(train_ds)

    raise ValueError(f"Unknown method: {method}")


def _save_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(st: Dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def run_trajectory(
    method: str,
    seed: int,
    fold: int,
    budgets: List[int],
    out_root: Path,
    device: torch.device,
    data_root: Path,
) -> List[Dict[str, Any]]:
    # Check if all budgets already completed
    done_all = all((out_root / f"{method}_b{b}_s{seed}" / f"fold_{fold}" / "metrics.json").exists() for b in budgets)
    if done_all:
        res = []
        for b in budgets:
            res.append(json.loads((out_root / f"{method}_b{b}_s{seed}" / f"fold_{fold}" / "metrics.json").read_text()))
        return res

    fold_seed = seed * 100 + fold
    set_deterministic_seed(fold_seed)

    train_ds, val_ds, n_real, n_total = build_method_datasets(method, fold, data_root, device)
    train_sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        sampler=train_sampler,
        shuffle=False,
        generator=torch.Generator().manual_seed(fold_seed),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

    mixup = Mixup3D(alpha=0.2, seed=fold_seed) if method == "A2_alpha02" else None
    model = TinyCNN3D(in_channels=1, num_classes=1)
    param_count = get_model_param_count(model)
    assert param_count == 73097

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

    traj_dir = out_root / "trajectories" / f"{method}_s{seed}" / f"fold_{fold}"
    traj_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = traj_dir / "checkpoint_last.pt"

    results = []
    cum_train_sec = 0.0
    max_vram_mb = 0.0

    for b in sorted(budgets):
        b_dir = out_root / f"{method}_b{b}_s{seed}" / f"fold_{fold}"
        b_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        fit_stats = trainer.fit(
            train_loader=train_loader,
            max_optimizer_steps=max(budgets),
            checkpoint_path=ckpt_path,
            resume=True,
            stop_after_steps=b,
            batch_transform=mixup,
        )
        cum_train_sec += time.time() - t0
        max_vram_mb = max(max_vram_mb, float(fit_stats["peak_vram_mb"]))

        # Evaluate without perturbing training RNG or model mode
        rng_snap = _save_rng_state()
        eval_res = trainer.evaluate(val_loader, threshold=0.5)
        trainer.model.train()
        _restore_rng_state(rng_snap)

        for fname, rows in [
            ("patient_predictions.csv", eval_res["patient_table"]),
            ("volume_predictions.csv", eval_res["volume_table"]),
        ]:
            if rows:
                with open(b_dir / fname, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

        eff_passes = round((b * 4) / max(1, n_total), 3)
        m_out = {
            "method": method,
            "budget_steps": b,
            "fold": fold,
            "seed": seed,
            "fold_seed": fold_seed,
            "param_count": param_count,
            "n_train_real": n_real,
            "n_train_total": n_total,
            "effective_passes": eff_passes,
            "optimizer_steps": fit_stats["optimizer_steps"],
            "cumulative_train_duration_sec": round(cum_train_sec, 2),
            "peak_vram_mb": round(max_vram_mb, 2),
            "final_train_loss": fit_stats["history"][-1]["mean_loss"] if fit_stats.get("history") else None,
            "history_len": len(fit_stats.get("history", [])),
            "patient_level": eval_res["patient_level"],
            "volume_level": eval_res["volume_level"],
        }
        (b_dir / "metrics.json").write_text(json.dumps(m_out, indent=2))
        if b == max(budgets) and fit_stats.get("history"):
            (traj_dir / "history.json").write_text(json.dumps(fit_stats["history"], indent=2))
        results.append(m_out)

    del train_ds, val_ds, model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8A: Training-Budget Ablation (480, 960, 1920)")
    parser.add_argument("--verify-artifacts", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run Fold 0 A5_x8 seed 42 in runs/phase8a_matrix/smoke")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 200])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    args = parser.parse_args()

    data_root = resolve_cancer_mamba_root()
    verify_all_artifacts(data_root)
    if args.verify_artifacts:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        out_root = REPO_ROOT / "runs" / "phase8a_matrix" / "smoke"
        res = run_trajectory("A5_x8", 42, 0, args.budgets, out_root, device, data_root)
        for r in res:
            print(
                f"[SMOKE] A5_x8 b{r['budget_steps']} f0 s42: steps={r['optimizer_steps']}, "
                f"AUC={r['patient_level']['roc_auc']:.4f}, time={r['cumulative_train_duration_sec']}s",
                flush=True,
            )
        return

    out_root = REPO_ROOT / "runs" / "phase8a_matrix"
    total = len(args.methods) * len(args.seeds) * len(args.folds)
    done = 0
    for method in args.methods:
        for seed in args.seeds:
            for fold in args.folds:
                res = run_trajectory(method, seed, fold, args.budgets, out_root, device, data_root)
                done += 1
                aucs = ", ".join(f"b{r['budget_steps']}={r['patient_level']['roc_auc']:.4f}" for r in res)
                print(
                    f"[{done}/{total}] {method}_s{seed} f{fold}: {aucs} "
                    f"(time={res[-1]['cumulative_train_duration_sec']}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()

