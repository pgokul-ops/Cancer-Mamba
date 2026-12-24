#!/usr/bin/env python3
"""Phase 10B Stage 2 GPU Matrix: B00, B01, B10, B11 x 20 seeds x 5 folds at budgets [480, 960]."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase5_classifier import PreloadedTensorDataset
from scripts.experiments.run_phase8_budget_ablation import _restore_rng_state, _save_rng_state
from scripts.experiments.run_phase9_gpu_diagnostics import SEEDS_20
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import PatientUniformSampler, ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


CONFIGS = {
    "B00": ("p0_rel_path", "volume"),
    "B01": ("p0_rel_path", "patient"),
    "B10": ("p1_rel_path", "volume"),
    "B11": ("p1_rel_path", "patient"),
}


def _model_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.state_dict().values():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _trace_sampler_sequence(sampler, n_draws: int = 3840) -> List[int]:
    seq = []
    ep = 1
    while len(seq) < n_draws:
        sampler.set_epoch_and_offset(ep, 0)
        seq.extend(list(iter(sampler)))
        ep += 1
    return seq[:n_draws]


def load_fold_datasets(manifest: Dict[str, Any], rep_key: str, fold: int) -> tuple[PreloadedTensorDataset, PreloadedTensorDataset]:
    tr_e = [e for e in manifest["entries"] if e["fold"] != fold]
    va_e = [e for e in manifest["entries"] if e["fold"] == fold]

    def _to_ds(elist):
        vols = torch.stack([torch.load(REPO_ROOT / e[rep_key], map_location="cpu", weights_only=False)["volume"].squeeze(0) for e in elist]).unsqueeze(1).float()
        lbls = [float(e["label"]) for e in elist]
        pids = [e["patient_id"] for e in elist]
        vids = [e["volume_id"] for e in elist]
        return PreloadedTensorDataset(vols, lbls, pids, vids)

    return _to_ds(tr_e), _to_ds(va_e)


def run_trajectory(
    cfg_name: str,
    seed: int,
    fold: int,
    tr_ds: PreloadedTensorDataset,
    va_ds: PreloadedTensorDataset,
    out_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    out_file = out_root / cfg_name / f"s{seed}_f{fold}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    out_file.parent.mkdir(parents=True, exist_ok=True)

    _, sampling_policy = CONFIGS[cfg_name]
    fold_seed = seed * 100 + fold
    set_deterministic_seed(fold_seed)

    if sampling_policy == "volume":
        sampler = ResumableShuffleSampler(len(tr_ds), base_seed=fold_seed)
    else:
        sampler = PatientUniformSampler(tr_ds.pids, base_seed=fold_seed)

    # Trace exact draw sequence for 960 steps (3840 draws)
    draw_seq = _trace_sampler_sequence(sampler, 3840)
    sampler.set_epoch_and_offset(0, 0)
    draw_seq_hash = hashlib.sha256(",".join(map(str, draw_seq)).encode()).hexdigest()

    train_loader = DataLoader(
        tr_ds, batch_size=4, sampler=sampler, shuffle=False,
        generator=torch.Generator().manual_seed(fold_seed), num_workers=0,
    )
    train_eval_loader = DataLoader(tr_ds, batch_size=4, shuffle=False, num_workers=0)
    val_loader = DataLoader(va_ds, batch_size=4, shuffle=False, num_workers=0)

    model = TinyCNN3D(in_channels=1, num_classes=1)
    assert get_model_param_count(model) == 73097
    init_sha = _model_sha(model)

    trainer = OVTrainer(
        model=model, device=device, learning_rate=0.001, weight_decay=0.0001,
        pos_weight=0.6, use_amp=True, grad_accum_steps=1, max_grad_norm=1.0,
    )
    ckpt_path = out_root / "tmp_ckpts" / f"{cfg_name}_s{seed}_f{fold}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    rec: Dict[str, Any] = {
        "config": cfg_name, "seed": seed, "fold": fold, "fold_seed": fold_seed,
        "init_weight_sha256": init_sha,
        "draw_sequence_sha256": draw_seq_hash,
        "budgets": {},
    }
    cum_sec = 0.0
    for b in [480, 960]:
        t0 = time.time()
        fit_stats = trainer.fit(train_loader, max_optimizer_steps=960, checkpoint_path=ckpt_path, resume=True, stop_after_steps=b)
        cum_sec += time.time() - t0
        snap = _save_rng_state()
        tr_ev = trainer.evaluate(train_eval_loader, threshold=0.5)
        va_ev = trainer.evaluate(val_loader, threshold=0.5)
        trainer.model.train()
        _restore_rng_state(snap)

        # Realized draw stats up to budget b
        sub_draws = draw_seq[: b * 4]
        pat_draws = Counter(tr_ds.pids[i] for i in sub_draws)
        realized_pos_rate = float(np.mean([tr_ds.labels[i] for i in sub_draws]))

        rec["budgets"][str(b)] = {
            "optimizer_steps": fit_stats["optimizer_steps"],
            "train_duration_sec": round(cum_sec, 2),
            "peak_vram_mb": round(float(fit_stats["peak_vram_mb"]), 2),
            "final_train_loss": fit_stats["history"][-1]["mean_loss"] if fit_stats.get("history") else None,
            "realized_pos_draw_rate": round(realized_pos_rate, 4),
            "min_patient_draws": int(min(pat_draws.values())),
            "max_patient_draws": int(max(pat_draws.values())),
            "train_patient_level": tr_ev["patient_level"],
            "val_patient_level": va_ev["patient_level"],
            "val_patient_table": va_ev["patient_table"],
        }

    if ckpt_path.exists():
        ckpt_path.unlink()
    out_file.write_text(json.dumps(rec))
    del model, trainer
    gc.collect()
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--configs", nargs="+", default=["B00", "B01", "B10", "B11"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS_20)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((REPO_ROOT / "runs" / "phase10b" / "frozen_v3_training_manifest.json").read_text())

    # Preload P0 and P1 for requested configs
    needed_reps = {CONFIGS[c][0] for c in args.configs}
    ds_cache = {}
    for rep_key in needed_reps:
        for f in args.folds:
            ds_cache[(rep_key, f)] = load_fold_datasets(manifest, rep_key, f)

    if args.smoke:
        smoke_dir = REPO_ROOT / "runs" / "phase10b_matrix" / "smoke"
        smoke_res = {}
        for c in ["B00", "B01", "B10", "B11"]:
            rk = CONFIGS[c][0]
            if (rk, 0) not in ds_cache:
                ds_cache[(rk, 0)] = load_fold_datasets(manifest, rk, 0)
            tr_ds, va_ds = ds_cache[(rk, 0)]
            smoke_res[c] = run_trajectory(c, 42, 0, tr_ds, va_ds, smoke_dir, device)

        shas = {smoke_res[c]["init_weight_sha256"] for c in ["B00", "B01", "B10", "B11"]}
        assert len(shas) == 1, f"Initial weights not paired across configs: {shas}"
        assert smoke_res["B00"]["draw_sequence_sha256"] == smoke_res["B10"]["draw_sequence_sha256"], "B00 vs B10 draw mismatch!"
        assert smoke_res["B01"]["draw_sequence_sha256"] == smoke_res["B11"]["draw_sequence_sha256"], "B01 vs B11 draw mismatch!"
        print("[SMOKE] All 4 configs passed pairing & draw-sequence checks! AUCs(b480):", {c: smoke_res[c]["budgets"]["480"]["val_patient_level"]["roc_auc"] for c in smoke_res}, flush=True)
        return

    out_root = REPO_ROOT / "runs" / "phase10b_matrix"
    total = len(args.configs) * len(args.seeds) * len(args.folds)
    done = 0
    for c in args.configs:
        rk = CONFIGS[c][0]
        for s in args.seeds:
            for f in args.folds:
                tr_ds, va_ds = ds_cache[(rk, f)]
                r = run_trajectory(c, s, f, tr_ds, va_ds, out_root, device)
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"[{done}/{total}] {c}_s{s}_f{f}: b480={r['budgets']['480']['val_patient_level']['roc_auc']:.4f}, b960={r['budgets']['960']['val_patient_level']['roc_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()

