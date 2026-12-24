#!/usr/bin/env python3
"""Phase 10B Stage 2: 29-feature Logistic Regression on frozen v3 P0 and P1 tensors."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.audit_phase9_baselines_and_cal import extract_simple_features
from src.evaluation.metrics import compute_binary_classification_metrics


def eval_logreg_on_rep(entries: List[Dict[str, Any]], rep_key: str) -> Dict[str, Any]:
    feats = {}
    for e in entries:
        vol = torch.load(REPO_ROOT / e[rep_key], map_location="cpu", weights_only=False)["volume"].squeeze().numpy()
        feats[e["volume_id"]] = extract_simple_features(vol)

    oof_rows = []
    fold_aucs = []
    for f in range(5):
        tr_e = [e for e in entries if e["fold"] != f]
        va_e = [e for e in entries if e["fold"] == f]
        X_tr = np.stack([feats[e["volume_id"]] for e in tr_e])
        y_tr = np.array([int(e["label"]) for e in tr_e])
        pids_tr = [e["patient_id"] for e in tr_e]

        uniq_pids = sorted(set(pids_tr))
        uniq_lbls = [y_tr[pids_tr.index(p)] for p in uniq_pids]
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        best_c, best_auc = 0.1, -1.0
        for c in [0.01, 0.1, 1.0, 10.0]:
            in_p, in_y = [], []
            for itr, iva in skf.split(uniq_pids, uniq_lbls):
                tr_set = {uniq_pids[i] for i in itr}
                tr_idx = [i for i, p in enumerate(pids_tr) if p in tr_set]
                va_idx = [i for i, p in enumerate(pids_tr) if p not in tr_set]
                pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42))])
                pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
                sc = pipe.predict_proba(X_tr[va_idx])[:, 1]
                for p in sorted({pids_tr[i] for i in va_idx}):
                    ip = [j for j, k in enumerate(va_idx) if pids_tr[k] == p]
                    in_p.append(float(np.mean(sc[ip])))
                    in_y.append(int(y_tr[va_idx[ip[0]]]))
            auc_in = float(roc_auc_score(in_y, in_p))
            if auc_in > best_auc:
                best_auc, best_c = auc_in, c

        pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42))])
        pipe.fit(X_tr, y_tr)
        X_va = np.stack([feats[e["volume_id"]] for e in va_e])
        probs_va = pipe.predict_proba(X_va)[:, 1]

        pat_probs: Dict[str, List[float]] = {}
        pat_lbls: Dict[str, int] = {}
        for e, pr in zip(va_e, probs_va):
            pat_probs.setdefault(e["patient_id"], []).append(float(pr))
            pat_lbls[e["patient_id"]] = int(e["label"])

        f_true, f_prob = [], []
        for p in sorted(pat_probs.keys()):
            mp = float(np.mean(pat_probs[p]))
            oof_rows.append({"patient_id": p, "true_label": pat_lbls[p], "predicted_prob": mp, "fold": f})
            f_true.append(pat_lbls[p])
            f_prob.append(mp)
        fold_aucs.append(round(float(roc_auc_score(f_true, f_prob)), 4))

    odf = pd.DataFrame(oof_rows)
    pooled = compute_binary_classification_metrics(odf["true_label"].values, odf["predicted_prob"].values, 0.5)
    return {"fold_aucs": fold_aucs, "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 4), "pooled_oof": pooled}


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase10b"
    manifest = json.loads((out_dir / "frozen_v3_training_manifest.json").read_text())
    entries = manifest["entries"]
    res = {
        "manifest_sha256": manifest["manifest_sha256"],
        "logreg_p0": eval_logreg_on_rep(entries, "p0_rel_path"),
        "logreg_p1": eval_logreg_on_rep(entries, "p1_rel_path"),
    }
    (out_dir / "phase10b_logreg_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

