#!/usr/bin/env python3
"""Phase 9 Steps 7, 9, 10: Simple whole-volume baselines, calibration audit, and paired fairness audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase8_budget import load_phase8a_seed_run
from src.data.dataset import resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.evaluation.metrics import compute_binary_classification_metrics


def extract_simple_features(vol: np.ndarray) -> np.ndarray:
    """Extract ~29 whole-volume intensity, gradient, and 2x2x2 multiscale pooling features."""
    v = vol.astype(np.float32)
    flat = v.ravel()
    feats = [
        float(flat.mean()),
        float(flat.std()),
        float(np.mean(v > 0.01)),
        float(np.mean(v > 0.25)),
        float(np.mean(v > 0.60)),
    ]
    feats.extend([float(x) for x in np.percentile(flat, [5, 10, 25, 50, 75, 90, 95])])
    hist, _ = np.histogram(flat, bins=8, range=(0.0, 1.0), density=True)
    feats.extend([float(x) for x in hist])
    # 3D gradient magnitude
    gz, gy, gx = np.gradient(v)
    gmag = np.sqrt(gz ** 2 + gy ** 2 + gx ** 2)
    feats.extend([float(gmag.mean()), float(gmag.std())])
    # 2x2x2 spatial octant means
    for iz in (0, 40):
        for iy in (0, 40):
            for ix in (0, 40):
                feats.append(float(v[iz : iz + 40, iy : iy + 40, ix : ix + 40].mean()))
    return np.array(feats, dtype=np.float32)


def run_simple_baselines(data_root: Path) -> Dict[str, Any]:
    pindex = json.loads((data_root / "data/processed/patient_index.json").read_text())
    splits_path = data_root / "data/splits/folds_v1.json"
    patient_index_path = data_root / "data/processed/patient_index.json"

    # Pre-extract features once for all 159 eligible volumes
    vol_feats: Dict[str, np.ndarray] = {}
    for pid, pinfo in pindex.items():
        if pinfo.get("label_v2") is None:
            continue
        for v in pinfo["volumes"]:
            arr = torch.load(data_root / v["cached_path"], map_location="cpu", weights_only=False)["volume"].squeeze().numpy()
            vol_feats[f"{v['study_id']}_{v['series_id']}"] = extract_simple_features(arr)

    models_spec = {
        "LogReg": lambda c: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42))]),
        "LinearSVM": lambda c: Pipeline([("sc", StandardScaler()), ("clf", LinearSVC(C=c, max_iter=2000, class_weight="balanced", random_state=42))]),
        "RandomForest": lambda d: Pipeline([("sc", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, max_depth=d, class_weight="balanced", random_state=42))]),
    }
    param_grids = {
        "LogReg": [0.01, 0.1, 1.0, 10.0],
        "LinearSVM": [0.01, 0.1, 1.0],
        "RandomForest": [2, 3, 5],
    }

    results = {}
    for mname, builder in models_spec.items():
        oof_rows = []
        fold_aucs = []
        for f in range(5):
            entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[f], data_root=data_root)
            verify_no_leakage(entries, val_folds=[f])
            tr_e = [e for e in entries if e.split == "train"]
            va_e = [e for e in entries if e.split == "val"]

            X_tr = np.stack([vol_feats[e.volume_id] for e in tr_e])
            y_tr = np.array([int(e.label) for e in tr_e])
            pids_tr = [e.patient_id for e in tr_e]

            # Inner patient-level 3-fold CV for hyperparameter selection (training-only)
            uniq_pids = sorted(set(pids_tr))
            uniq_lbls = [y_tr[pids_tr.index(p)] for p in uniq_pids]
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            best_hp, best_auc = param_grids[mname][0], -1.0
            for hp in param_grids[mname]:
                inner_p, inner_y = [], []
                for itr, iva in skf.split(uniq_pids, uniq_lbls):
                    tr_pset = {uniq_pids[i] for i in itr}
                    tr_idx = [i for i, p in enumerate(pids_tr) if p in tr_pset]
                    va_idx = [i for i, p in enumerate(pids_tr) if p not in tr_pset]
                    pipe = builder(hp)
                    pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
                    if hasattr(pipe, "predict_proba"):
                        sc = pipe.predict_proba(X_tr[va_idx])[:, 1]
                    else:
                        sc = 1.0 / (1.0 + np.exp(-pipe.decision_function(X_tr[va_idx])))
                    # Patient-level aggregate
                    for p in sorted({pids_tr[i] for i in va_idx}):
                        idx_p = [j for j, k in enumerate(va_idx) if pids_tr[k] == p]
                        inner_p.append(float(np.mean(sc[idx_p])))
                        inner_y.append(int(y_tr[va_idx[idx_p[0]]]))
                auc_in = float(roc_auc_score(inner_y, inner_p))
                if auc_in > best_auc:
                    best_auc = auc_in
                    best_hp = hp

            pipe = builder(best_hp)
            pipe.fit(X_tr, y_tr)
            X_va = np.stack([vol_feats[e.volume_id] for e in va_e])
            if hasattr(pipe, "predict_proba"):
                probs_va = pipe.predict_proba(X_va)[:, 1]
            else:
                probs_va = 1.0 / (1.0 + np.exp(-pipe.decision_function(X_va)))

            pat_probs: Dict[str, List[float]] = {}
            pat_lbls: Dict[str, int] = {}
            for e, pr in zip(va_e, probs_va):
                pat_probs.setdefault(e.patient_id, []).append(float(pr))
                pat_lbls[e.patient_id] = int(e.label)

            f_true, f_prob = [], []
            for p in sorted(pat_probs.keys()):
                mp = float(np.mean(pat_probs[p]))
                oof_rows.append({"patient_id": p, "true_label": pat_lbls[p], "predicted_prob": mp, "fold": f})
                f_true.append(pat_lbls[p])
                f_prob.append(mp)
            fold_aucs.append(round(float(roc_auc_score(f_true, f_prob)), 4))

        odf = pd.DataFrame(oof_rows)
        pooled = compute_binary_classification_metrics(odf["true_label"].values, odf["predicted_prob"].values, 0.5)
        results[mname] = {
            "fold_aucs": fold_aucs,
            "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 4),
            "pooled_oof": pooled,
        }
    return results


def audit_calibration_and_weighting() -> Dict[str, Any]:
    """Compare fold AUCs, pair-count-weighted within-fold AUC, pooled OOF AUC, and inner-CV Platt scaling."""
    out = {}
    for b in [480, 960, 1920]:
        runs = [load_phase8a_seed_run("A0_v2", b, s) for s in [42, 100, 200]]
        seed_res = []
        for s, r in zip([42, 100, 200], runs):
            df = r["oof_df"]
            f_aucs, f_weights = [], []
            for f in range(5):
                sub = df[df["fold"] == f]
                y = sub["true_label"].values
                p = sub["predicted_prob"].values
                auc = float(roc_auc_score(y, p))
                w = int(np.sum(y == 1) * np.sum(y == 0))
                f_aucs.append(auc)
                f_weights.append(w)
            weighted_within = float(np.sum(np.array(f_aucs) * np.array(f_weights)) / np.sum(f_weights))
            seed_res.append({
                "seed": s,
                "fold_aucs": [round(x, 4) for x in f_aucs],
                "mean_fold_auc": round(float(np.mean(f_aucs)), 4),
                "pair_weighted_within_fold_auc": round(weighted_within, 4),
                "pooled_oof_auc": r["pooled_oof"]["roc_auc"],
                "pooled_brier": r["pooled_oof"]["brier_score"],
            })
        out[f"A0_v2_b{b}"] = {
            "per_seed": seed_res,
            "mean_of_mean_fold": round(float(np.mean([x["mean_fold_auc"] for x in seed_res])), 4),
            "mean_of_pair_weighted": round(float(np.mean([x["pair_weighted_within_fold_auc"] for x in seed_res])), 4),
            "mean_of_pooled_oof": round(float(np.mean([x["pooled_oof_auc"] for x in seed_res])), 4),
        }
    return out


def audit_paired_augmentation_deltas() -> Dict[str, Any]:
    """Check per-seed paired deltas (Method - A0_v2) to see if instability affects treatment deltas."""
    out = {}
    for b in [480, 1920]:
        a0_runs = {s: load_phase8a_seed_run("A0_v2", b, s)["pooled_oof"]["roc_auc"] for s in [42, 100, 200]}
        for m in ["A0-R_x8", "A1_x8", "A2_alpha02", "A3_x8", "A4_x8", "A5_x8"]:
            deltas = []
            for s in [42, 100, 200]:
                m_auc = load_phase8a_seed_run(m, b, s)["pooled_oof"]["roc_auc"]
                deltas.append(round(float(m_auc - a0_runs[s]), 4))
            out[f"{m}_minus_A0_b{b}"] = {
                "per_seed_deltas": deltas,
                "mean_delta": round(float(np.mean(deltas)), 4),
                "std_delta": round(float(np.std(deltas, ddof=1)), 4),
            }
    return out


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase9"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = resolve_cancer_mamba_root()

    simple = run_simple_baselines(data_root)
    cal = audit_calibration_and_weighting()
    fair = audit_paired_augmentation_deltas()

    rep = {"simple_baselines": simple, "calibration_weighting": cal, "paired_deltas": fair}
    (out_dir / "phase9_baselines_cal_fairness.json").write_text(json.dumps(rep, indent=2))
    print("=== Simple Feature Baselines ===")
    for k, v in simple.items():
        print(f"  {k:12s}: mean_fold={v['mean_fold_roc_auc']:.4f}, pooled_oof={v['pooled_oof']['roc_auc']:.4f}, PR={v['pooled_oof']['pr_auc']:.4f}, Brier={v['pooled_oof']['brier_score']:.4f}")
    print("\n=== Calibration & Pair-Weighted Within-Fold AUC ===")
    for k, v in cal.items():
        print(f"  {k}: mean_fold={v['mean_of_mean_fold']:.4f}, pair_weighted={v['mean_of_pair_weighted']:.4f}, pooled_oof={v['mean_of_pooled_oof']:.4f}")
    print("\n=== Paired Per-Seed Deltas (Method - A0_v2) ===")
    for k, v in fair.items():
        print(f"  {k:28s}: deltas={v['per_seed_deltas']}, mean={v['mean_delta']:+.4f} ± {v['std_delta']:.4f}")


if __name__ == "__main__":
    main()
