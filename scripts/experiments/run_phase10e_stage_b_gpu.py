#!/usr/bin/env python3
"""Phase 10E Stage B: Matched 2x2 experiment (hist_p0 vs rep_p0 training & eval) at 480 steps for seeds 42, 100, 200."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase10b_stage2_gpu import (
    PreloadedTensorDataset,
    _model_sha,
    _trace_sampler_sequence,
)
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed

SEEDS_3 = [42, 100, 200]
FOLDS = [0, 1, 2, 3, 4]


def _load_split_both(
    manifest_entries: List[Dict[str, Any]], fold: int
) -> Tuple[PreloadedTensorDataset, PreloadedTensorDataset, PreloadedTensorDataset, PreloadedTensorDataset]:
    tr_e = [e for e in manifest_entries if int(e["fold"]) != fold]
    va_e = [e for e in manifest_entries if int(e["fold"]) == fold]

    def _to_ds(elist: List[Dict[str, Any]], use_rep: bool) -> PreloadedTensorDataset:
        vols, lbls, pids, vids = [], [], [], []
        for e in elist:
            p = (
                REPO_ROOT / e["p0_rel_path"]
                if use_rep
                else REPO_ROOT / "runs" / "phase10e" / "hist_p0_tensors" / f"{e['volume_id']}.pt"
            )
            d = torch.load(p, map_location="cpu", weights_only=False)
            t = d["volume"].float()
            if t.ndim == 3:
                t = t.unsqueeze(0)
            vols.append(t)
            lbls.append(int(e["label"]))
            pids.append(e["patient_id"])
            vids.append(e["volume_id"])
        return PreloadedTensorDataset(torch.stack(vols, dim=0), lbls, pids, vids)

    return _to_ds(tr_e, False), _to_ds(va_e, False), _to_ds(tr_e, True), _to_ds(va_e, True)


def run_arm(
    arm_name: str,
    seed: int,
    fold: int,
    tr_ds: PreloadedTensorDataset,
    va_hist: PreloadedTensorDataset,
    va_rep: PreloadedTensorDataset,
    out_root: Path,
    device: torch.device,
) -> None:
    fold_seed = seed * 100 + fold
    set_deterministic_seed(fold_seed)

    sampler = ResumableShuffleSampler(len(tr_ds), base_seed=fold_seed)
    draw_seq = _trace_sampler_sequence(sampler, 480 * 4)
    sampler.set_epoch_and_offset(0, 0)
    draw_seq_hash = hashlib.sha256(",".join(map(str, draw_seq)).encode()).hexdigest()

    train_loader = DataLoader(
        tr_ds, batch_size=4, sampler=sampler, shuffle=False,
        generator=torch.Generator().manual_seed(fold_seed), num_workers=0,
    )
    va_hist_loader = DataLoader(va_hist, batch_size=4, shuffle=False, num_workers=0)
    va_rep_loader = DataLoader(va_rep, batch_size=4, shuffle=False, num_workers=0)

    model = TinyCNN3D(in_channels=1, num_classes=1)
    assert get_model_param_count(model) == 73097
    init_sha = _model_sha(model)

    trainer = OVTrainer(
        model=model, device=device, learning_rate=0.001, weight_decay=0.0001,
        pos_weight=0.6, use_amp=True, grad_accum_steps=1, max_grad_norm=1.0,
    )
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arm_name}_s{seed}_f{fold}_480.pt"

    t0 = time.time()
    fit_stats = trainer.fit(train_loader, max_optimizer_steps=480, checkpoint_path=ckpt_path, resume=False)
    dur = round(time.time() - t0, 2)

    ev_hist = trainer.evaluate(va_hist_loader, threshold=0.5)
    ev_rep = trainer.evaluate(va_rep_loader, threshold=0.5)

    pat_draws = Counter(tr_ds.pids[i] for i in draw_seq)
    realized_pos_rate = float(np.mean([tr_ds.labels[i] for i in draw_seq]))
    cfg_payload = json.dumps({
        "arm": arm_name, "seed": seed, "fold": fold, "fold_seed": fold_seed,
        "optimizer_steps": 480, "batch_size": 4, "lr": 0.001, "wd": 0.0001, "pos_weight": 0.6,
    }, sort_keys=True).encode()
    cfg_hash = hashlib.sha256(cfg_payload).hexdigest()

    cell_hist = "K0" if arm_name == "hist_p0" else "J0"
    cell_rep = "K1" if arm_name == "hist_p0" else "H3_replay"

    for cell_name, ev in [(cell_hist, ev_hist), (cell_rep, ev_rep)]:
        cell_file = out_root / cell_name / f"s{seed}_f{fold}.json"
        cell_file.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "cell": cell_name,
            "train_arm": arm_name,
            "eval_repr": "hist_p0" if cell_name in ("K0", "J0") else "rep_p0",
            "seed": seed,
            "fold": fold,
            "fold_seed": fold_seed,
            "config_sha256": cfg_hash,
            "init_weight_sha256": init_sha,
            "draw_sequence_sha256": draw_seq_hash,
            "checkpoint_rel_path": str(ckpt_path.relative_to(REPO_ROOT)),
            "optimizer_steps": fit_stats["optimizer_steps"],
            "train_duration_sec": dur,
            "peak_vram_mb": round(float(fit_stats["peak_vram_mb"]), 2),
            "final_train_loss": fit_stats["history"][-1]["mean_loss"] if fit_stats.get("history") else None,
            "realized_pos_draw_rate": round(realized_pos_rate, 4),
            "min_patient_draws": int(min(pat_draws.values())),
            "max_patient_draws": int(max(pat_draws.values())),
            "val_patient_level": ev["patient_level"],
            "val_patient_table": ev["patient_table"],
            "val_volume_table": ev["volume_table"],
        }
        cell_file.write_text(json.dumps(rec))

    del model, trainer
    gc.collect()


def main() -> None:
    manifest = json.loads((REPO_ROOT / "runs" / "phase10b" / "frozen_v3_training_manifest.json").read_text())
    entries = manifest["entries"]
    out_root = REPO_ROOT / "runs" / "phase10e_matrix"
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold in FOLDS:
        tr_hist, va_hist, tr_rep, va_rep = _load_split_both(entries, fold)
        for seed in SEEDS_3:
            run_arm("hist_p0", seed, fold, tr_hist, va_hist, va_rep, out_root, device)
            run_arm("rep_p0", seed, fold, tr_rep, va_hist, va_rep, out_root, device)
        print(f"[stage_b] Completed fold {fold} (6 trajectories)", flush=True)


if __name__ == "__main__":
    main()

