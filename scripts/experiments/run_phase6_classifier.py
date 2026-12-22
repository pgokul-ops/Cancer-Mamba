#!/usr/bin/env python3
"""
scripts/experiments/run_phase6_classifier.py

Phase 6 Section 10: Downstream TinyCNN3D Classifier Matrix for A4 (2x, 4x, 8x)
across all 5 folds and seeds [42, 100, 200] (45 runs total).
"""

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase5_classifier import PreloadedTensorDataset
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import ManifestEntry, compute_manifest_checksum
from src.evaluation.metrics import evaluate_predictions
from src.generators.latent_dataset import load_frozen_vae
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.registry import append_registry_record, compute_config_hash
from src.utils.reproducibility import collect_system_info, get_git_commit_hash, set_deterministic_seed


@torch.no_grad()
def build_a4_fold_tensors(
    manifest_json: Path,
    vae_dir: Path,
    diff_dir: Path,
    fold: int,
    data_root: Path,
    device: torch.device,
) -> PreloadedTensorDataset:
    raw = json.loads(manifest_json.read_text())
    entries = [ManifestEntry(**r) for r in raw]
    train_entries = [e for e in entries if e.split == "train"]
    real_entries = [e for e in train_entries if not e.is_synthetic]
    synth_entries = [e for e in train_entries if e.is_synthetic]

    real_vols = []
    for e in real_entries:
        p = Path(e.file_path)
        if not p.exists() and not p.is_absolute():
            p = data_root / p
        pl = torch.load(p, map_location="cpu", weights_only=False)
        v = (pl["volume"] if isinstance(pl, dict) else pl).float()
        if v.ndim == 3:
            v = v.unsqueeze(0)
        real_vols.append(v)

    synth_vols = []
    if synth_entries:
        vae = load_frozen_vae(vae_dir / f"vae_fold_{fold}.pt", device)
        lat_a4 = torch.load(diff_dir / f"latents_a4_fold_{fold}.pt", map_location="cpu", weights_only=False)["latents"]
        indices = [int(e.augmentation_params["synth_idx"]) for e in synth_entries]
        z_sub = lat_a4[indices].float()
        for start in range(0, len(indices), 16):
            xb = vae.decode(z_sub[start:start + 16].to(device)).cpu().half().float()
            synth_vols.extend([xb[i] for i in range(xb.size(0))])
        del vae, lat_a4
        torch.cuda.empty_cache()

    all_vols = torch.stack(real_vols + synth_vols, dim=0)
    labels = [float(e.label) for e in train_entries]
    pids = [e.patient_id if e.patient_id is not None else f"SYNTH_{e.volume_id}" for e in train_entries]
    vids = [e.volume_id for e in train_entries]
    return PreloadedTensorDataset(all_vols, labels, pids, vids)


def run_config(
    expansion: int,
    seed: int,
    folds: List[int],
    vae_root: Path,
    diff_root: Path,
    out_root: Path,
    runs_dir: Path,
    data_root: Path,
) -> None:
    cfg_key = f"A4_x{expansion}_s{seed}"
    run_dir = out_root / cfg_key
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"[p6-cls] {cfg_key} already completed; skipping.")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_hash = get_git_commit_hash(REPO_ROOT)

    cfg = {
        "method": "A4", "expansion_factor": expansion, "seed": seed, "folds": folds,
        "max_optimizer_steps": 480, "batch_size": 4, "learning_rate": 0.001,
        "weight_decay": 0.0001, "pos_weight": 0.6, "amp": True,
    }
    config_hash = compute_config_hash(cfg)
    (run_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    ref_model = TinyCNN3D()
    (run_dir / "system_info.json").write_text(json.dumps(collect_system_info(device, ref_model, {"git_commit_hash": git_hash, "seed": seed}), indent=2))

    oof_predictions: List[Dict[str, Any]] = []
    fold_summaries: List[Dict[str, Any]] = []

    for val_fold in folds:
        fold_dir = run_dir / f"fold_{val_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        done_marker = fold_dir / "metrics.json"
        if done_marker.exists():
            fold_res = json.loads(done_marker.read_text())
            fold_summaries.append(fold_res["summary"])
            for row in pd.read_csv(fold_dir / "predictions_volume.csv").to_dict(orient="records"):
                oof_predictions.append({"patient_id": row["patient_id"], "volume_id": row["volume_id"], "logit": float(row["logit"]), "label": int(row["true_label"])})
            continue

        fold_seed = seed * 100 + val_fold
        set_deterministic_seed(fold_seed)

        m_path = diff_root / f"fold_{val_fold}" / f"manifest_a4_x{expansion}.json"
        entries = [ManifestEntry(**r) for r in json.loads(m_path.read_text())]
        m_hash = compute_manifest_checksum(entries)

        train_ds = build_a4_fold_tensors(m_path, vae_root / f"fold_{val_fold}", diff_root / f"fold_{val_fold}", val_fold, data_root, device)
        val_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)

        train_sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
        train_loader = DataLoader(
            train_ds, batch_size=4, sampler=train_sampler, shuffle=False,
            generator=torch.Generator().manual_seed(fold_seed), num_workers=0, pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

        model = TinyCNN3D()
        trainer = OVTrainer(model, device=device, learning_rate=0.001, weight_decay=0.0001, pos_weight=0.6, use_amp=True)
        train_stats = trainer.fit(train_loader, max_optimizer_steps=480, checkpoint_path=fold_dir / "checkpoint_last.pt", resume=True)
        eval_res = trainer.evaluate(val_loader)

        pd.DataFrame(eval_res["volume_table"]).to_csv(fold_dir / "predictions_volume.csv", index=False)
        pd.DataFrame(eval_res["patient_table"]).to_csv(fold_dir / "predictions_patient.csv", index=False)

        fold_summary = {
            "fold": val_fold, "manifest_checksum": m_hash, "n_train_volumes": len(train_ds), "n_val_volumes": len(val_ds),
            "optimizer_steps": train_stats["optimizer_steps"], "train_duration_sec": train_stats["train_duration_sec"],
            "inference_duration_sec": eval_res["inference_duration_sec"], "peak_vram_mb": train_stats["peak_vram_mb"],
            "patient_level": eval_res["patient_level"], "volume_level": eval_res["volume_level"],
        }
        done_marker.write_text(json.dumps({"summary": fold_summary, "history": train_stats["history"]}, indent=2))
        fold_summaries.append(fold_summary)

        for row in eval_res["volume_table"]:
            oof_predictions.append({"patient_id": row["patient_id"], "volume_id": row["volume_id"], "logit": row["logit"], "label": row["true_label"]})

        append_registry_record(
            runs_dir,
            {
                "experiment_id": cfg_key, "augmentation_method": "A4", "expansion_factor": expansion,
                "fold": val_fold, "seed": seed, "config_hash": config_hash, "manifest_hash": m_hash,
                "status": "completed", "git_commit": git_hash, "metrics": eval_res["patient_level"],
                "compute_consumption": {"train_duration_sec": train_stats["train_duration_sec"], "peak_vram_mb": train_stats["peak_vram_mb"], "optimizer_steps": 480},
                "artifact_paths": {"run_dir": str(run_dir), "fold_dir": str(fold_dir)},
            },
        )
        print(f"[p6-cls] {cfg_key} fold={val_fold} | n_tr={len(train_ds)} | AUC={eval_res['patient_level']['roc_auc']} | train={train_stats['train_duration_sec']}s")
        del train_ds, val_ds, train_loader, val_loader, model, trainer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_eval = evaluate_predictions(oof_predictions)
    summary_payload = {
        "experiment": cfg, "git_commit_hash": git_hash, "model_parameter_count": get_model_param_count(ref_model),
        "oof_patient_level": oof_eval["patient_level"], "oof_volume_level": oof_eval["volume_level"], "per_fold": fold_summaries,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    pd.DataFrame(oof_eval["patient_table"]).to_csv(run_dir / "oof_predictions_patient.csv", index=False)
    print(f"[p6-cls] DONE {cfg_key} -> OOF AUC={oof_eval['patient_level']['roc_auc']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Downstream A4 Classifier Matrix")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--vae-root", type=Path, default=Path("runs/phase5_vae"))
    parser.add_argument("--diff-root", type=Path, default=Path("runs/phase6_diffusion"))
    parser.add_argument("--out-root", type=Path, default=Path("runs/phase6_matrix"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    data_root = resolve_cancer_mamba_root(None)
    if args.smoke:
        run_config(2, 42, [0], args.vae_root, args.diff_root, args.out_root / "smoke", args.runs_dir, data_root)
        return

    for exp in (2, 4, 8):
        for seed in (42, 100, 200):
            run_config(exp, seed, [0, 1, 2, 3, 4], args.vae_root, args.diff_root, args.out_root, args.runs_dir, data_root)


if __name__ == "__main__":
    main()

