#!/usr/bin/env python3
"""
scripts/experiments/run_baseline.py

Main experiment entry point for OV-Augment (A0, A1, A2).
Supports fixed optimizer update budget, interrupted-training resume,
manifest checksums, and bootstrap-ready JSON/CSV outputs.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.conventional import (
    Conventional3DAugmentor,
    IdentityAugmentor,
    OnlineTransformWrapper,
    ReplicationControlAugmentor,
)
from src.augmentation.mixup import Mixup3D
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, compute_manifest_checksum, save_manifest
from src.evaluation.metrics import evaluate_predictions
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.registry import append_registry_record, compute_config_hash
from src.utils.reproducibility import collect_system_info, get_git_commit_hash, set_deterministic_seed


def validate_config(cfg: Dict[str, Any]) -> None:
    required_sections = ["experiment", "data", "model", "training", "cv", "logging"]
    for sec in required_sections:
        if sec not in cfg:
            raise ValueError(f"Missing required config section: '{sec}'")
    if cfg["training"]["max_optimizer_steps"] <= 0:
        raise ValueError("training.max_optimizer_steps must be > 0")
    if cfg["experiment"]["expansion_factor"] not in (1, 2, 4, 8, 16):
        raise ValueError("experiment.expansion_factor must be in {1, 2, 4, 8, 16}")


def build_augmentor(cfg: Dict[str, Any]):
    method = cfg["experiment"]["augmentation_method"]
    if method == "A0":
        return IdentityAugmentor()
    if method == "A0-R":
        return ReplicationControlAugmentor()
    if method == "A1":
        acfg = cfg.get("augmentation", {})
        return Conventional3DAugmentor(
            p_flip_w=acfg.get("p_flip_w", 0.0),
            p_flip_h=acfg.get("p_flip_h", 0.0),
            max_rot_deg=acfg.get("max_rot_deg", 8.0),
            max_shift_vox=acfg.get("max_shift_vox", 3.0),
            scale_range=tuple(acfg.get("scale_range", [0.95, 1.05])),
            gain_range=tuple(acfg.get("gain_range", [0.92, 1.08])),
            bias_range=tuple(acfg.get("bias_range", [-0.04, 0.04])),
            gamma_range=tuple(acfg.get("gamma_range", [0.92, 1.08])),
            noise_std_max=acfg.get("noise_std_max", 0.015),
        )
    if method == "A2":
        return IdentityAugmentor()
    raise ValueError(f"Augmentation method '{method}' is not implemented for training in this stage.")


def main() -> None:
    parser = argparse.ArgumentParser(description="OV-Augment Experiment Runner")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config")
    parser.add_argument("--run-dir", type=Path, default=None, help="Optional explicit run directory (supports resume)")
    parser.add_argument("--data-root", type=Path, default=None, help="Read-only Cancer-Mamba data root")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)

    data_root = resolve_cancer_mamba_root(args.data_root)
    patient_index_path = data_root / cfg["data"]["patient_index"]
    splits_path = data_root / cfg["data"]["splits"]

    seed = int(cfg["training"]["seed"])
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.run_dir is not None:
        run_dir = args.run_dir
        if (run_dir / "summary.json").exists():
            raise FileExistsError(
                f"Completed run already exists at {run_dir / 'summary.json'}. "
                "Refusing to overwrite; specify a new --run-dir."
            )
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(cfg["logging"]["runs_dir"]) / f"{ts}_{cfg['experiment']['name']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_hash = compute_config_hash(cfg)

    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    ref_model = TinyCNN3D(
        in_channels=cfg["model"]["in_channels"],
        num_classes=cfg["model"]["num_classes"],
        base_channels=cfg["model"]["base_channels"],
        dropout=cfg["model"]["dropout"],
    )
    sys_info = collect_system_info(
        device=device,
        model=ref_model,
        extra={
            "git_commit_hash": get_git_commit_hash(REPO_ROOT),
            "data_root": str(data_root),
            "seed": seed,
        },
    )
    with open(run_dir / "system_info.json", "w", encoding="utf-8") as f:
        json.dump(sys_info, f, indent=2)

    method = cfg["experiment"]["augmentation_method"]
    mode = cfg["experiment"].get("mode", "offline")
    expansion = int(cfg["experiment"]["expansion_factor"])
    augmentor = build_augmentor(cfg)

    oof_predictions: List[Dict[str, Any]] = []
    fold_summaries: List[Dict[str, Any]] = []

    for val_fold in cfg["cv"]["folds"]:
        fold_seed = seed * 100 + int(val_fold)
        set_deterministic_seed(fold_seed)

        fold_dir = run_dir / f"fold_{val_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        done_marker = fold_dir / "metrics.json"

        # Resume support: skip already-completed folds without overwriting
        if cfg["training"].get("resume", True) and done_marker.exists():
            print(f"[run] Fold {val_fold} already completed; loading cached results.")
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

        entries = build_fold_manifest(
            patient_index_path=patient_index_path,
            splits_path=splits_path,
            val_folds=[val_fold],
            data_root=data_root,
        )
        aug_seed = int(cfg["experiment"].get("aug_seed_base", 1000)) + int(val_fold)
        if method == "A0-R" and expansion > 1:
            entries = augmentor.expand_manifest_zero_copy(entries, expansion_factor=expansion)
        elif mode == "offline" and method == "A1" and expansion > 1:
            entries = augmentor.build_nested_manifest(
                entries=entries,
                expansion_factor=expansion,
                aug_seed=aug_seed,
            )

        manifest_meta = save_manifest(entries, fold_dir, stem="manifest")
        train_transform = (
            OnlineTransformWrapper(augmentor, seed=fold_seed)
            if (mode == "online" and method == "A1")
            else None
        )
        batch_transform = Mixup3D(alpha=0.2, seed=fold_seed) if method == "A2" else None

        train_ds = OVAugmentDataset(entries, split="train", transform=train_transform, data_root=data_root, preload=cfg["data"].get("preload", True))
        val_ds = OVAugmentDataset(entries, split="val", transform=None, data_root=data_root, preload=cfg["data"].get("preload", True))

        train_sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg["training"]["batch_size"],
            sampler=train_sampler,
            shuffle=False,
            num_workers=cfg["data"].get("num_workers", 0),
            pin_memory=cfg["data"].get("pin_memory", True) and device.type == "cuda",
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=False,
            num_workers=cfg["data"].get("num_workers", 0),
        )

        model = TinyCNN3D(
            in_channels=cfg["model"]["in_channels"],
            num_classes=cfg["model"]["num_classes"],
            base_channels=cfg["model"]["base_channels"],
            dropout=cfg["model"]["dropout"],
        )
        trainer = OVTrainer(
            model=model,
            device=device,
            learning_rate=cfg["training"]["learning_rate"],
            weight_decay=cfg["training"]["weight_decay"],
            pos_weight=cfg["training"].get("pos_weight", 0.6),
            use_amp=cfg["training"].get("amp", True),
            grad_accum_steps=cfg["training"].get("grad_accum_steps", 1),
            max_grad_norm=cfg["training"].get("max_grad_norm", 1.0),
        )

        train_stats = trainer.fit(
            train_loader=train_loader,
            max_optimizer_steps=cfg["training"]["max_optimizer_steps"],
            checkpoint_path=fold_dir / "checkpoint_last.pt",
            resume=cfg["training"].get("resume", True),
            batch_transform=batch_transform,
        )
        eval_res = trainer.evaluate(val_loader)

        pd.DataFrame(eval_res["volume_table"]).to_csv(fold_dir / "predictions_volume.csv", index=False)
        pd.DataFrame(eval_res["patient_table"]).to_csv(fold_dir / "predictions_patient.csv", index=False)

        fold_summary = {
            "fold": val_fold,
            "manifest_checksum": manifest_meta["checksum"],
            "n_train_volumes": len(train_ds),
            "n_val_volumes": len(val_ds),
            "optimizer_steps": train_stats["optimizer_steps"],
            "train_duration_sec": train_stats["train_duration_sec"],
            "inference_duration_sec": eval_res["inference_duration_sec"],
            "peak_vram_mb": train_stats["peak_vram_mb"],
            "patient_level": eval_res["patient_level"],
            "volume_level": eval_res["volume_level"],
        }
        with open(done_marker, "w", encoding="utf-8") as f:
            json.dump({"summary": fold_summary, "history": train_stats["history"]}, f, indent=2)

        fold_summaries.append(fold_summary)
        for row in eval_res["volume_table"]:
            oof_predictions.append({
                "patient_id": row["patient_id"],
                "volume_id": row["volume_id"],
                "logit": row["logit"],
                "label": row["true_label"],
            })

        print(
            f"[run] Fold {val_fold} | AUC={eval_res['patient_level']['roc_auc']} "
            f"| Brier={eval_res['patient_level']['brier_score']} "
            f"| train={train_stats['train_duration_sec']}s | vram={train_stats['peak_vram_mb']}MB"
        )

    oof_eval = evaluate_predictions(oof_predictions)
    summary_payload = {
        "experiment": cfg["experiment"],
        "git_commit_hash": sys_info["git_commit_hash"],
        "model_parameter_count": get_model_param_count(ref_model),
        "oof_patient_level": oof_eval["patient_level"],
        "oof_volume_level": oof_eval["volume_level"],
        "per_fold": fold_summaries,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    pd.DataFrame(oof_eval["patient_table"]).to_csv(run_dir / "oof_predictions_patient.csv", index=False)

    runs_root = Path(cfg["logging"]["runs_dir"])
    for fs in fold_summaries:
        append_registry_record(
            runs_root,
            {
                "experiment_id": run_dir.name,
                "augmentation_method": method,
                "expansion_factor": expansion,
                "fold": fs["fold"],
                "seed": seed,
                "config_hash": config_hash,
                "manifest_hash": fs["manifest_checksum"],
                "status": "completed",
                "git_commit": sys_info["git_commit_hash"],
                "metrics": fs["patient_level"],
                "compute_consumption": {
                    "train_duration_sec": fs["train_duration_sec"],
                    "inference_duration_sec": fs["inference_duration_sec"],
                    "peak_vram_mb": fs["peak_vram_mb"],
                    "optimizer_steps": fs["optimizer_steps"],
                },
                "artifact_paths": {
                    "run_dir": str(run_dir),
                    "fold_dir": str(run_dir / f"fold_{fs['fold']}"),
                },
            },
        )
    print(f"[run] Complete! OOF Patient ROC-AUC = {oof_eval['patient_level']['roc_auc']} -> {run_dir}")


if __name__ == "__main__":
    main()

