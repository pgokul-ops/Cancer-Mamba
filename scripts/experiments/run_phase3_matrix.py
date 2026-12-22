#!/usr/bin/env python3
"""
scripts/experiments/run_phase3_matrix.py

Phase 3 Experiment Matrix Runner:
  - A0 (1x): seeds [100, 200] (reuses existing seed 42 baseline_a0_5fold)
  - A0-R (2x, 4x, 8x): seeds [42, 100, 200]
  - A1 (2x, 4x, 8x): seeds [42, 100, 200] (with aug_seed = 1000 + fold, nested 2x < 4x < 8x)

Supports --pilot (A1 fold 0, 2x, seed 42) before launching the full sweep.
"""

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.conventional import Conventional3DAugmentor, ReplicationControlAugmentor
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, save_manifest
from src.evaluation.metrics import evaluate_predictions
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.registry import append_registry_record, compute_config_hash
from src.utils.reproducibility import collect_system_info, get_git_commit_hash, set_deterministic_seed


def run_single_config_seed(
    method: str,
    expansion: int,
    seed: int,
    folds: List[int],
    out_root: Path,
    runs_dir: Path,
    data_root: Path,
    max_steps: int = 480,
) -> Dict[str, Any]:
    cfg_key = f"{method}_x{expansion}_s{seed}"
    run_dir = out_root / cfg_key
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"[matrix] {cfg_key} already completed; skipping.")
        return json.loads(summary_path.read_text())

    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_hash = get_git_commit_hash(REPO_ROOT)

    cfg = {
        "method": method,
        "expansion_factor": expansion,
        "seed": seed,
        "folds": folds,
        "max_optimizer_steps": max_steps,
        "batch_size": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "pos_weight": 0.6,
        "amp": True,
        "aug_seed_base": 1000,
    }
    config_hash = compute_config_hash(cfg)
    (run_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))

    ref_model = TinyCNN3D()
    sys_info = collect_system_info(device, ref_model, extra={"git_commit_hash": git_hash, "seed": seed})
    (run_dir / "system_info.json").write_text(json.dumps(sys_info, indent=2))

    patient_index_path = data_root / "data/processed/patient_index.json"
    splits_path = data_root / "data/splits/folds_v1.json"

    rep_aug = ReplicationControlAugmentor()
    a1_aug = Conventional3DAugmentor()

    oof_predictions: List[Dict[str, Any]] = []
    fold_summaries: List[Dict[str, Any]] = []

    for val_fold in folds:
        fold_dir = run_dir / f"fold_{val_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        done_marker = fold_dir / "metrics.json"

        if done_marker.exists():
            fold_res = json.loads(done_marker.read_text())
            fold_summaries.append(fold_res["summary"])
            vol_df = pd.read_csv(fold_dir / "predictions_volume.csv")
            for row in vol_df.to_dict(orient="records"):
                oof_predictions.append({
                    "patient_id": row["patient_id"],
                    "volume_id": row["volume_id"],
                    "logit": float(row["logit"]),
                    "label": int(row["true_label"]),
                })
            continue

        fold_seed = seed * 100 + val_fold
        aug_seed = 1000 + val_fold
        set_deterministic_seed(fold_seed)

        entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[val_fold], data_root=data_root)
        t_gen0 = time.time()
        if method == "A0-R" and expansion > 1:
            entries = rep_aug.expand_manifest_zero_copy(entries, expansion_factor=expansion)
        elif method == "A1" and expansion > 1:
            entries = a1_aug.build_nested_manifest(entries, expansion_factor=expansion, aug_seed=aug_seed)
        gen_time = round(time.time() - t_gen0, 3)

        manifest_meta = save_manifest(entries, fold_dir, stem="manifest")
        train_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
        val_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)

        train_sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=4,
            sampler=train_sampler,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

        model = TinyCNN3D()
        trainer = OVTrainer(model, device=device, learning_rate=0.001, weight_decay=0.0001, pos_weight=0.6, use_amp=True)
        train_stats = trainer.fit(
            train_loader=train_loader,
            max_optimizer_steps=max_steps,
            checkpoint_path=fold_dir / "checkpoint_last.pt",
            resume=True,
        )
        eval_res = trainer.evaluate(val_loader)

        pd.DataFrame(eval_res["volume_table"]).to_csv(fold_dir / "predictions_volume.csv", index=False)
        pd.DataFrame(eval_res["patient_table"]).to_csv(fold_dir / "predictions_patient.csv", index=False)

        train_patients = len({e.patient_id for e in entries if e.split == "train" and not e.is_synthetic})
        val_patients = len({e.patient_id for e in entries if e.split == "val"})

        fold_summary = {
            "fold": val_fold,
            "manifest_checksum": manifest_meta["checksum"],
            "n_train_patients": train_patients,
            "n_val_patients": val_patients,
            "n_train_volumes": len(train_ds),
            "n_val_volumes": len(val_ds),
            "aug_gen_sec": gen_time,
            "optimizer_steps": train_stats["optimizer_steps"],
            "train_duration_sec": train_stats["train_duration_sec"],
            "inference_duration_sec": eval_res["inference_duration_sec"],
            "peak_vram_mb": train_stats["peak_vram_mb"],
            "patient_level": eval_res["patient_level"],
            "volume_level": eval_res["volume_level"],
        }
        done_marker.write_text(json.dumps({"summary": fold_summary, "history": train_stats["history"]}, indent=2))
        fold_summaries.append(fold_summary)

        for row in eval_res["volume_table"]:
            oof_predictions.append({
                "patient_id": row["patient_id"],
                "volume_id": row["volume_id"],
                "logit": row["logit"],
                "label": row["true_label"],
            })

        append_registry_record(
            runs_dir,
            {
                "experiment_id": cfg_key,
                "augmentation_method": method,
                "expansion_factor": expansion,
                "fold": val_fold,
                "seed": seed,
                "config_hash": config_hash,
                "manifest_hash": manifest_meta["checksum"],
                "status": "completed",
                "git_commit": git_hash,
                "metrics": eval_res["patient_level"],
                "compute_consumption": {
                    "train_duration_sec": train_stats["train_duration_sec"],
                    "inference_duration_sec": eval_res["inference_duration_sec"],
                    "peak_vram_mb": train_stats["peak_vram_mb"],
                    "optimizer_steps": train_stats["optimizer_steps"],
                },
                "artifact_paths": {"run_dir": str(run_dir), "fold_dir": str(fold_dir)},
            },
        )
        print(f"[matrix] {cfg_key} fold={val_fold} | n_train={len(train_ds)} | AUC={eval_res['patient_level']['roc_auc']} | train={train_stats['train_duration_sec']}s | vram={train_stats['peak_vram_mb']}MB")

        del train_ds, val_ds, train_loader, val_loader, model, trainer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_eval = evaluate_predictions(oof_predictions)
    summary_payload = {
        "experiment": cfg,
        "git_commit_hash": git_hash,
        "model_parameter_count": get_model_param_count(ref_model),
        "oof_patient_level": oof_eval["patient_level"],
        "oof_volume_level": oof_eval["volume_level"],
        "per_fold": fold_summaries,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    pd.DataFrame(oof_eval["patient_table"]).to_csv(run_dir / "oof_predictions_patient.csv", index=False)
    print(f"[matrix] DONE {cfg_key} -> OOF AUC={oof_eval['patient_level']['roc_auc']}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Experiment Matrix Runner")
    parser.add_argument("--pilot", action="store_true", help="Run A1 fold 0 2x seed 42 pilot only")
    parser.add_argument("--out-root", type=Path, default=Path("runs/phase3_matrix"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    data_root = resolve_cancer_mamba_root(None)

    if args.pilot:
        run_single_config_seed("A1", 2, 42, [0], args.out_root / "pilot", args.runs_dir, data_root)
        return

    # Full Phase 3 matrix (reusing A0_x1_s42 from Phase 2)
    schedule = [
        ("A0", 1, [100, 200]),
        ("A0-R", 2, [42, 100, 200]),
        ("A0-R", 4, [42, 100, 200]),
        ("A0-R", 8, [42, 100, 200]),
        ("A1", 2, [42, 100, 200]),
        ("A1", 4, [42, 100, 200]),
        ("A1", 8, [42, 100, 200]),
    ]
    for method, exp, seeds in schedule:
        for seed in seeds:
            run_single_config_seed(method, exp, seed, [0, 1, 2, 3, 4], args.out_root, args.runs_dir, data_root)


if __name__ == "__main__":
    main()

