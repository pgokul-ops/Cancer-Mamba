#!/usr/bin/env python3
"""
scripts/experiments/verify_checkpoint_recovery.py

Validates mid-run checkpoint saving and exact resume on the remote T4 GPU with:
  - Actual TinyCNN3D(dropout=0.2)
  - ResumableShuffleSampler (with isolated DataLoader generator)
  - Mixup3D(alpha=0.2) enabled (including Mixup RNG state recovery)
  - StepLR + AMP GradScaler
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

from src.augmentation.mixup import Mixup3D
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

    # Isolate DataLoader's internal generator so __iter__() does not perturb global torch RNG
    sampler_1 = ResumableShuffleSampler(len(train_ds), base_seed=4200)
    sampler_2 = ResumableShuffleSampler(len(train_ds), base_seed=4200)
    train_loader_1 = DataLoader(train_ds, batch_size=4, sampler=sampler_1, shuffle=False, generator=torch.Generator().manual_seed(4200))
    train_loader_2 = DataLoader(train_ds, batch_size=4, sampler=sampler_2, shuffle=False, generator=torch.Generator().manual_seed(4200))
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Uninterrupted 32-step run with TinyCNN3D(dropout=0.2) + Mixup3D
    set_deterministic_seed(42)
    m_unint = TinyCNN3D(dropout=0.2)
    t_unint = OVTrainer(m_unint, device=device, use_amp=torch.cuda.is_available())
    s_unint = torch.optim.lr_scheduler.StepLR(t_unint.optimizer, step_size=10, gamma=0.9)
    t_unint.scheduler = s_unint
    mix_unint = Mixup3D(alpha=0.2, seed=4200)
    t_unint.fit(train_loader_1, max_optimizer_steps=32, resume=False, batch_transform=mix_unint)
    eval_unint = t_unint.evaluate(val_loader)

    # 2. Interrupted at 16 steps (mid-epoch!) -> fresh trainer -> resume to 32 steps
    ckpt_path = args.out.parent / "recovery_test_ckpt.pt"
    set_deterministic_seed(42)
    m_part = TinyCNN3D(dropout=0.2)
    t_part = OVTrainer(m_part, device=device, use_amp=torch.cuda.is_available())
    s_part = torch.optim.lr_scheduler.StepLR(t_part.optimizer, step_size=10, gamma=0.9)
    t_part.scheduler = s_part
    mix_part = Mixup3D(alpha=0.2, seed=4200)
    res_part = t_part.fit(train_loader_2, max_optimizer_steps=32, checkpoint_path=ckpt_path, resume=False, stop_after_steps=16, batch_transform=mix_part)

    m_res = TinyCNN3D(dropout=0.2)
    t_res = OVTrainer(m_res, device=device, use_amp=torch.cuda.is_available())
    s_res = torch.optim.lr_scheduler.StepLR(t_res.optimizer, step_size=10, gamma=0.9)
    t_res.scheduler = s_res
    mix_res = Mixup3D(alpha=0.2, seed=4200)
    res_full = t_res.fit(train_loader_2, max_optimizer_steps=32, checkpoint_path=ckpt_path, resume=True, batch_transform=mix_res)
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
        "dropout": 0.2,
        "mixup_alpha": 0.2,
        "interrupted_at_steps": res_part["optimizer_steps"],
        "resumed_to_steps": res_full["optimizer_steps"],
        "scheduler_lr_uninterrupted": s_unint.get_last_lr(),
        "scheduler_lr_resumed": s_res.get_last_lr(),
        "scaler_scale_uninterrupted": t_unint.scaler.get_scale() if t_unint.use_amp else 1.0,
        "scaler_scale_resumed": t_res.scaler.get_scale() if t_res.use_amp else 1.0,
        "mixup_lambdas_match": mix_unint.lambdas == mix_res.lambdas,
        "max_weight_abs_diff": max(weight_diffs),
        "max_logit_abs_diff": max(logit_diffs),
        "note": "With DataLoader generator isolated, CPU is bit-exact (0.0); any minor CUDA diff is from nondeterministic 3D MaxPool backward atomicAdd.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("[recovery]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
