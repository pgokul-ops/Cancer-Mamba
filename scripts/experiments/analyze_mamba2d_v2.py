#!/usr/bin/env python3
"""Analyze all 18 HierarchicalMamba2D runs on OV-Augment-US v2 and compare descriptively with v2 CNN/ResNet-18."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_ovus import SEEDS, _family_grouped_bootstrap
from src.data.dataset import CLASSES

MAMBA_DIR = REPO_ROOT / "runs" / "v2_mamba2d"
RUNS_DIR = MAMBA_DIR / "runs"
OUT_JSON = MAMBA_DIR / "mamba2d_v2_analysis.json"
OUT_CSV = MAMBA_DIR / "mamba2d_v2_table.csv"

CONFIGS = [
    "Full100_G0",
    "Full100_A0R_x2_G0",
    "Full100_A1_x2_G0",
    "Full100_A3_x2_G0",
    "Full100_A3_x2_G1",
    "Full100_A3_x2_G2",
]


def main() -> None:
    manifest = json.loads((REPO_ROOT / "data" / "splits" / "manifest_us_v2.json").read_text())
    te_entries = [e for e in manifest["entries"] if e["split"] == "test"]
    y_test = np.array([int(e["label"]) for e in te_entries], dtype=np.int64)
    fam_test = [e["family_id"] for e in te_entries]

    records = {}
    init_shas = {s: set() for s in SEEDS}
    for cfg in CONFIGS:
        for s in SEEDS:
            p = RUNS_DIR / f"mamba2d__{cfg}__s{s}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing Mamba2D run: {p}")
            r = json.loads(p.read_text())
            assert r["fit_stats"]["optimizer_steps"] == 400
            assert r["val_metrics"]["num_samples"] == 348 and r["test_metrics"]["num_samples"] == 348
            init_shas[s].add(r["init_weight_sha256"])
            records[(cfg, s)] = r

    assert all(len(v) == 1 for v in init_shas.values()), f"Init weight mismatch: {init_shas}"

    rows = []
    summaries: Dict[str, Any] = {}
    for cfg in CONFIGS:
        f1s, accs, baccs, vf1s, durs, vrams, errs = [], [], [], [], [], [], []
        rec_cls = {c: [] for c in CLASSES}
        cm_sum = np.zeros((5, 5), dtype=int)
        for s in SEEDS:
            r = records[(cfg, s)]
            tm = r["test_metrics"]
            f1s.append(tm["macro_f1"])
            accs.append(tm["accuracy"])
            baccs.append(tm["balanced_accuracy"])
            vf1s.append(r["val_metrics"]["macro_f1"])
            durs.append(r["fit_stats"]["train_duration_sec"])
            vrams.append(r["fit_stats"]["peak_vram_mb"])
            cm = np.asarray(tm["confusion_matrix"], dtype=int)
            cm_sum += cm
            errs.append(int(cm.sum() - np.diag(cm).sum()))
            for c in CLASSES:
                rec_cls[c].append(tm["per_class_recall"][c])
        row = {
            "config": cfg,
            "param_count": records[(cfg, 42)]["param_count"],
            "test_macro_f1_mean": round(float(np.mean(f1s)), 4),
            "test_macro_f1_sd": round(float(np.std(f1s, ddof=1)), 4),
            "test_acc_mean": round(float(np.mean(accs)), 4),
            "test_bal_acc_mean": round(float(np.mean(baccs)), 4),
            "val_macro_f1_mean": round(float(np.mean(vf1s)), 4),
            "mean_test_errors": round(float(np.mean(errs)), 2),
            "train_sec_mean": round(float(np.mean(durs)), 2),
            "peak_vram_mb_max": round(float(np.max(vrams)), 2),
            "per_seed_macro_f1": [round(x, 4) for x in f1s],
            "per_class_recall_mean": {c: round(float(np.mean(rec_cls[c])), 4) for c in CLASSES},
            "confusion_matrix_sum_3seeds": cm_sum.tolist(),
        }
        rows.append({k: v for k, v in row.items() if k not in ("per_seed_macro_f1", "per_class_recall_mean", "confusion_matrix_sum_3seeds")})
        summaries[cfg] = row

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    contrasts = {}
    f100_l = [np.asarray(records[("Full100_G0", s)]["test_logits"]) for s in SEEDS]
    a0r_l = [np.asarray(records[("Full100_A0R_x2_G0", s)]["test_logits"]) for s in SEEDS]
    a1_l = [np.asarray(records[("Full100_A1_x2_G0", s)]["test_logits"]) for s in SEEDS]
    for cfg in CONFIGS[1:]:
        cl = [np.asarray(records[(cfg, s)]["test_logits"]) for s in SEEDS]
        contrasts[f"{cfg}_vs_Full100"] = _family_grouped_bootstrap(cl, f100_l, y_test, fam_test)
        if "A3" in cfg:
            contrasts[f"{cfg}_vs_A0R_x2"] = _family_grouped_bootstrap(cl, a0r_l, y_test, fam_test)
            contrasts[f"{cfg}_vs_A1_x2"] = _family_grouped_bootstrap(cl, a1_l, y_test, fam_test)

    a3_9cells = {g: summaries[f"Full100_A3_x2_{g}"]["per_seed_macro_f1"] for g in ("G0", "G1", "G2")}
    OUT_JSON.write_text(json.dumps({
        "init_weight_paired": True,
        "summaries": summaries,
        "contrasts": contrasts,
        "a3_9cells": a3_9cells,
    }, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== A3 9 CELLS ===", a3_9cells)
    print("\n=== CONTRASTS ===")
    for k, v in contrasts.items():
        print(f"  {k:32s}: delta={v['obs_delta']:+.4f} CI=[{v['ci_95_low']:+.4f}, {v['ci_95_high']:+.4f}]")


if __name__ == "__main__":
    main()

