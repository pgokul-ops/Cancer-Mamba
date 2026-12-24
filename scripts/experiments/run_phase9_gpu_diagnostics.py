#!/usr/bin/env python3
"""Phase 9 GPU Diagnostics:
  --part-a: Deterministic execution audit (Fold 0 & 1, default vs deterministic_algorithms)
  --part-b: 20-seed A0_v2 stability (480, 960, 1920) + train-vs-eval + penultimate embeddings
  --bench-perm: Benchmark 1 permutation (5 folds, 480 steps)
  --part-c: 99-permutation patient-level label permutation test (5 folds, 480 steps)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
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
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


SEEDS_20 = [42, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]


def _model_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.state_dict().values():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_determinism_pair(fold: int, seed: int, use_det_algo: bool, device: torch.device, data_root: Path) -> Dict[str, Any]:
    entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[fold],
        data_root=data_root,
    )
    verify_no_leakage(entries, val_folds=[fold])
    train_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
    val_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)

    run_outputs = []
    for rep in range(2):
        fold_seed = seed * 100 + fold
        set_deterministic_seed(fold_seed)
        if use_det_algo:
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.use_deterministic_algorithms(False)

        sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
        train_loader = DataLoader(
            train_ds, batch_size=4, sampler=sampler, shuffle=False,
            generator=torch.Generator().manual_seed(fold_seed), num_workers=0,
        )
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

        model = TinyCNN3D()
        init_sha = _model_sha(model)
        trainer = OVTrainer(model, device=device, learning_rate=0.001, weight_decay=0.0001, pos_weight=0.6, use_amp=True)
        fit_stats = trainer.fit(train_loader, max_optimizer_steps=480)
        ev = trainer.evaluate(val_loader, threshold=0.5)
        run_outputs.append({
            "init_sha": init_sha,
            "final_sha": _model_sha(model),
            "weights": [p.detach().cpu().clone() for p in model.state_dict().values()],
            "probs": np.array([r["predicted_prob"] for r in ev["patient_table"]]),
            "auc": ev["patient_level"]["roc_auc"],
            "losses": [r["mean_loss"] for r in fit_stats["history"]],
        })
    torch.use_deterministic_algorithms(False)

    w_diff = max(float((a - b).abs().max()) for a, b in zip(run_outputs[0]["weights"], run_outputs[1]["weights"]))
    p_diff = float(np.max(np.abs(run_outputs[0]["probs"] - run_outputs[1]["probs"])))
    l_diff = max(abs(a - b) for a, b in zip(run_outputs[0]["losses"], run_outputs[1]["losses"])) if run_outputs[0]["losses"] else 0.0
    return {
        "fold": fold,
        "use_deterministic_algorithms": use_det_algo,
        "init_sha_match": run_outputs[0]["init_sha"] == run_outputs[1]["init_sha"],
        "final_sha_match": run_outputs[0]["final_sha"] == run_outputs[1]["final_sha"],
        "max_abs_weight_diff": w_diff,
        "max_abs_prob_diff": p_diff,
        "max_abs_loss_diff": l_diff,
        "auc_run0": run_outputs[0]["auc"],
        "auc_run1": run_outputs[1]["auc"],
    }


def run_part_a(out_dir: Path, device: torch.device, data_root: Path) -> None:
    res = []
    for f in [0, 1]:
        for det in [False, True]:
            r = run_determinism_pair(f, 42, det, device, data_root)
            res.append(r)
            print(f"[DetAudit] fold={f} det={det}: w_diff={r['max_abs_weight_diff']:.2e}, p_diff={r['max_abs_prob_diff']:.2e}, auc={r['auc_run0']}/{r['auc_run1']}", flush=True)
    (out_dir / "determinism_audit.json").write_text(json.dumps(res, indent=2))


def run_part_b(out_dir: Path, device: torch.device, data_root: Path) -> None:
    stab_dir = out_dir / "stability_20seed"
    stab_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = out_dir / "embeddings_s42"
    emb_dir.mkdir(parents=True, exist_ok=True)

    # Preload all 5 folds once
    fold_cache = {}
    for f in range(5):
        entries = build_fold_manifest(
            data_root / "data/processed/patient_index.json",
            data_root / "data/splits/folds_v1.json",
            val_folds=[f],
            data_root=data_root,
        )
        verify_no_leakage(entries, val_folds=[f])
        fold_cache[f] = (
            OVAugmentDataset(entries, split="train", data_root=data_root, preload=True),
            OVAugmentDataset(entries, split="val", data_root=data_root, preload=True),
        )

    records = []
    for s_idx, seed in enumerate(SEEDS_20):
        for f in range(5):
            rec_path = stab_dir / f"s{seed}_f{f}.json"
            if rec_path.exists():
                records.append(json.loads(rec_path.read_text()))
                continue

            train_ds, val_ds = fold_cache[f]
            fold_seed = seed * 100 + f
            set_deterministic_seed(fold_seed)

            sampler = ResumableShuffleSampler(len(train_ds), base_seed=fold_seed)
            train_loader = DataLoader(
                train_ds, batch_size=4, sampler=sampler, shuffle=False,
                generator=torch.Generator().manual_seed(fold_seed), num_workers=0,
            )
            train_eval_loader = DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

            model = TinyCNN3D()
            trainer = OVTrainer(model, device=device, learning_rate=0.001, weight_decay=0.0001, pos_weight=0.6, use_amp=True)
            ckpt_path = stab_dir / f"tmp_ckpt_s{seed}_f{f}.pt"

            fold_rec = {"seed": seed, "fold": f, "budgets": {}}
            for b in [480, 960, 1920]:
                fit_stats = trainer.fit(train_loader, max_optimizer_steps=1920, checkpoint_path=ckpt_path, resume=True, stop_after_steps=b)
                snap = _save_rng_state()
                tr_ev = trainer.evaluate(train_eval_loader, threshold=0.5)
                va_ev = trainer.evaluate(val_loader, threshold=0.5)
                trainer.model.train()
                _restore_rng_state(snap)

                if seed == 42 and b == 480:
                    model.eval()
                    embs_tr, pids_tr, lbls_tr = [], [], []
                    embs_va, pids_va, lbls_va = [], [], []
                    with torch.no_grad():
                        for x, y, p, _v in train_eval_loader:
                            embs_tr.append(model.forward_features(x.to(device)).cpu())
                            pids_tr.extend(p); lbls_tr.extend(y.tolist())
                        for x, y, p, _v in val_loader:
                            embs_va.append(model.forward_features(x.to(device)).cpu())
                            pids_va.extend(p); lbls_va.extend(y.tolist())
                    torch.save({
                        "train_emb": torch.cat(embs_tr), "train_pids": pids_tr, "train_labels": lbls_tr,
                        "val_emb": torch.cat(embs_va), "val_pids": pids_va, "val_labels": lbls_va,
                    }, emb_dir / f"fold_{f}_emb.pt")
                    model.train()

                fold_rec["budgets"][str(b)] = {
                    "final_train_loss": fit_stats["history"][-1]["mean_loss"] if fit_stats.get("history") else None,
                    "train_patient_level": tr_ev["patient_level"],
                    "val_patient_level": va_ev["patient_level"],
                    "val_patient_table": va_ev["patient_table"],
                }
            if ckpt_path.exists():
                ckpt_path.unlink()
            rec_path.write_text(json.dumps(fold_rec))
            records.append(fold_rec)
        print(f"[20-Seed] completed seed {seed} ({s_idx+1}/20)", flush=True)

    (out_dir / "stability_20seed_all.json").write_text(json.dumps(records))


def run_single_permutation(perm_idx: int, fold_tensors: Dict[int, Any], device: torch.device) -> Dict[str, Any]:
    """Within-fold patient-level label permutation, preserving fold class counts and patient grouping."""
    rng = np.random.default_rng(90000 + perm_idx)
    oof_probs, oof_labels = [], []
    fold_aucs = []
    for f in range(5):
        tr_vols, tr_lbls, tr_pids, tr_vids, va_vols, va_lbls, va_pids, va_vids = fold_tensors[f]
        # Permute patient-level labels within train and within val separately (preserves class counts!)
        tr_uniq_p = sorted(set(tr_pids))
        tr_orig_p_lbl = [tr_lbls[tr_pids.index(p)] for p in tr_uniq_p]
        tr_perm_map = dict(zip(tr_uniq_p, rng.permutation(tr_orig_p_lbl).tolist()))
        perm_tr_lbls = [float(tr_perm_map[p]) for p in tr_pids]

        va_uniq_p = sorted(set(va_pids))
        va_orig_p_lbl = [va_lbls[va_pids.index(p)] for p in va_uniq_p]
        va_perm_map = dict(zip(va_uniq_p, rng.permutation(va_orig_p_lbl).tolist()))
        perm_va_lbls = [float(va_perm_map[p]) for p in va_pids]

        fold_seed = 42 * 100 + f
        set_deterministic_seed(fold_seed)
        tr_ds = PreloadedTensorDataset(tr_vols, perm_tr_lbls, tr_pids, tr_vids)
        va_ds = PreloadedTensorDataset(va_vols, perm_va_lbls, va_pids, va_vids)
        tr_loader = DataLoader(
            tr_ds, batch_size=4,
            sampler=ResumableShuffleSampler(len(tr_ds), base_seed=fold_seed),
            generator=torch.Generator().manual_seed(fold_seed),
        )
        va_loader = DataLoader(va_ds, batch_size=4, shuffle=False)

        model = TinyCNN3D()
        trainer = OVTrainer(model, device=device, learning_rate=0.001, weight_decay=0.0001, pos_weight=0.6, use_amp=True)
        trainer.fit(tr_loader, max_optimizer_steps=480)
        ev = trainer.evaluate(va_loader, threshold=0.5)
        fold_aucs.append(ev["patient_level"]["roc_auc"])
        for row in ev["patient_table"]:
            oof_probs.append(row["predicted_prob"])
            oof_labels.append(row["true_label"])

    from sklearn.metrics import roc_auc_score
    return {
        "perm_idx": perm_idx,
        "pooled_oof_roc_auc": round(float(roc_auc_score(oof_labels, oof_probs)), 4),
        "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 4),
    }


def _load_fold_tensors(data_root: Path) -> Dict[int, Any]:
    cache = {}
    for f in range(5):
        entries = build_fold_manifest(
            data_root / "data/processed/patient_index.json",
            data_root / "data/splits/folds_v1.json",
            val_folds=[f],
            data_root=data_root,
        )
        verify_no_leakage(entries, val_folds=[f])
        tr_ds = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
        va_ds = OVAugmentDataset(entries, split="val", data_root=data_root, preload=True)
        cache[f] = (
            torch.stack([tr_ds[i][0] for i in range(len(tr_ds))]),
            [float(tr_ds[i][1]) for i in range(len(tr_ds))],
            [tr_ds[i][2] for i in range(len(tr_ds))],
            [tr_ds[i][3] for i in range(len(tr_ds))],
            torch.stack([va_ds[i][0] for i in range(len(va_ds))]),
            [float(va_ds[i][1]) for i in range(len(va_ds))],
            [va_ds[i][2] for i in range(len(va_ds))],
            [va_ds[i][3] for i in range(len(va_ds))],
        )
    return cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-a", action="store_true")
    parser.add_argument("--part-b", action="store_true")
    parser.add_argument("--bench-perm", action="store_true")
    parser.add_argument("--part-c", action="store_true")
    parser.add_argument("--n-perms", type=int, default=99)
    parser.add_argument("--perm-start", type=int, default=0)
    parser.add_argument("--perm-end", type=int, default=99)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root()
    out_dir = REPO_ROOT / "runs" / "phase9"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part_a:
        run_part_a(out_dir, device, data_root)
    if args.part_b:
        run_part_b(out_dir, device, data_root)
    if args.bench_perm or args.part_c:
        fold_tensors = _load_fold_tensors(data_root)
        if args.bench_perm:
            t0 = time.time()
            r0 = run_single_permutation(0, fold_tensors, device)
            dt = time.time() - t0
            print(f"[BenchPerm] 1 perm (5 folds) took {dt:.2f}s -> projected 99 perms = {dt*99/60:.1f} min; r0={r0}", flush=True)
        if args.part_c:
            perm_dir = out_dir / "permutations"
            perm_dir.mkdir(parents=True, exist_ok=True)
            all_p = []
            for idx in range(args.perm_start, min(args.perm_end, args.n_perms)):
                p_file = perm_dir / f"perm_{idx:03d}.json"
                if p_file.exists():
                    all_p.append(json.loads(p_file.read_text()))
                    continue
                res = run_single_permutation(idx, fold_tensors, device)
                p_file.write_text(json.dumps(res))
                all_p.append(res)
                if (idx + 1) % 10 == 0:
                    print(f"[Perm] {idx+1}/{args.n_perms} done (last pooled={res['pooled_oof_roc_auc']:.4f})", flush=True)
            (out_dir / "permutation_results.json").write_text(json.dumps(all_p, indent=2))


if __name__ == "__main__":
    main()

