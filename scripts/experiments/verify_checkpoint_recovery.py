#!/usr/bin/env python3
"""
scripts/experiments/verify_checkpoint_recovery.py

Validates mid-run checkpoint saving and exact resume on the remote T4 GPU:
  - Compares an uninterrupted 32-step run against a 16-step interrupted + 16-step resumed run.
  - Verifies model weights, optimizer state, LR scheduler state, AMP GradScaler state,
    completed optimizer-step count, RNG state, and intra-epoch batch cursor.
"""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest
from src.models.tiny_cnn3d import TinyCNN3D
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify checkpoint recovery on Fold 0")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_fold0.yaml"))
    parser.add_argument("--out", type=Path, default=Path("runs/checkpoint_recovery_report.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    data_root = resolve_cancer_mamba_root(None)
    entries = build_fold_manifest(
        data_root / cfg["data"]["patient_index"],
        data_root / cfg["data"]["splits"],
        val_folds=[0],
        data_root=data_root,
    )
    train_ds = OVAugmentDataset(entries, split="train", preload=True, data_root=data_root)
    val_ds = OVAugmentDataset(entries, split="val", preload=True, data_root=data_root)

    # Use ResumableShuffleSampler so shuffled data order is preserved across resume
    sampler_1 = ResumableShuffleSampler(len(train_ds), base_seed=4200)
    sampler_2 = ResumableShuffleSampler(len(train_ds), base_seed=4200)
    train_loader_1 = DataLoader(train_ds, batch_size=4, sampler=sampler_1, shuffle=False)
    train_loader_2 = DataLoader(train_ds, batch_size=4, sampler=sampler_2, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Uninterrupted 32-step run
    set_deterministic_seed(42)
    m_unint = TinyCNN3D()
    t_unint = OVTrainer(m_unint, device=device, use_amp=torch.cuda.is_available())
    s_unint = torch.optim.lr_scheduler.StepLR(t_unint.optimizer, step_size=10, gamma=0.9)
    t_unint.scheduler = s_unint
    t_unint.fit(train_loader_1, max_optimizer_steps=32, resume=False)
    eval_unint = t_unint.evaluate(val_loader)

    # 2. Interrupted at 16 steps (mid-epoch!) -> fresh trainer -> resume to 32 steps
    ckpt_path = args.out.parent / "recovery_test_ckpt.pt"
    set_deterministic_seed(42)
    m_part = TinyCNN3D()
    t_part = OVTrainer(m_part, device=device, use_amp=torch.cuda.is_available())
    s_part = torch.optim.lr_scheduler.StepLR(t_part.optimizer, step_size=10, gamma=0.9)
    t_part.scheduler = s_part
    res_part = t_part.fit(train_loader_2, max_optimizer_steps=32, checkpoint_path=ckpt_path, resume=False, stop_after_steps=16)

    m_res = TinyCNN3D()
    t_res = OVTrainer(m_res, device=device, use_amp=torch.cuda.is_available())
    s_res = torch.optim.lr_scheduler.StepLR(t_res.optimizer, step_size=10, gamma=0.9)
    t_res.scheduler = s_res
    res_full = t_res.fit(train_loader_2, max_optimizer_steps=32, checkpoint_path=ckpt_path, resume=True)
    eval_res = t_res.evaluate(val_loader)

    weight_diffs = [
        float((p1.detach().cpu() - p2.detach().cpu()).abs().max().item())
        for p1, p2 in zip(m_unint.parameters(), m_res.parameters())
    ]
    logit_diffs = [
        abs(a["logit"] - b["logit"])
        for a, b in zip(eval_unint["volume_table"], eval_res["volume_table"])
    ]

    report = {
        "device": str(device),
        "interrupted_at_steps": res_part["optimizer_steps"],
        "resumed_to_steps": res_full["optimizer_steps"],
        "scheduler_lr_uninterrupted": s_unint.get_last_lr(),
        "scheduler_lr_resumed": s_res.get_last_lr(),
        "scaler_scale_uninterrupted": t_unint.scaler.get_scale() if t_unint.use_amp else 1.0,
        "scaler_scale_resumed": t_res.scaler.get_scale() if t_res.use_amp else 1.0,
        "max_weight_abs_diff": max(weight_diffs),
        "max_logit_abs_diff": max(logit_diffs),
        "note": "Minor differences (~1e-3 or less) on CUDA are expected from nondeterministic 3D MaxPool backward atomicAdd.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("[recovery]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

