#!/usr/bin/env python3
"""Analyze OV-Augment-US v2: 162-run matrix + 30-run Full100 2x extension."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_ovus import (
    ALL_CONFIGS,
    CLASSIFIERS,
    CONFIGS_G0,
    SEEDS,
    _family_grouped_bootstrap,
)
from src.data.dataset import CLASSES

V2_DIR = REPO_ROOT / "runs" / "v2_full"
RUNS_DIR = V2_DIR / "runs"
FIG_DIR = V2_DIR / "figures"
OUT_JSON = V2_DIR / "ovus_v2_analysis.json"
OUT_CSV = V2_DIR / "ovus_v2_results_table.csv"

EXT_CONFIGS = [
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

    all_cfgs = ALL_CONFIGS + [c for c in EXT_CONFIGS if c != "Full100_G0"]
    records = {}
    for clf in CLASSIFIERS:
        for cfg in all_cfgs:
            for s in SEEDS:
                p = RUNS_DIR / f"{clf}__{cfg}__s{s}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing v2 run: {p}")
                records[(clf, cfg, s)] = json.loads(p.read_text())

    rows = []
    summaries: Dict[str, Dict[str, Any]] = {}
    for clf in CLASSIFIERS:
        summaries[clf] = {}
        for cfg in all_cfgs:
            f1s, accs, baccs, vf1s, errs = [], [], [], [], []
            rec_cls = {c: [] for c in CLASSES}
            for s in SEEDS:
                r = records[(clf, cfg, s)]
                tm = r["test_metrics"]
                f1s.append(tm["macro_f1"])
                accs.append(tm["accuracy"])
                baccs.append(tm["balanced_accuracy"])
                vf1s.append(r["val_metrics"]["macro_f1"])
                cm = np.asarray(tm["confusion_matrix"], dtype=int)
                errs.append(int(cm.sum() - np.diag(cm).sum()))
                for c in CLASSES:
                    rec_cls[c].append(tm["per_class_recall"][c])
            row = {
                "classifier": clf,
                "config": cfg,
                "test_macro_f1_mean": round(float(np.mean(f1s)), 4),
                "test_macro_f1_sd": round(float(np.std(f1s, ddof=1)), 4),
                "test_acc_mean": round(float(np.mean(accs)), 4),
                "test_bal_acc_mean": round(float(np.mean(baccs)), 4),
                "val_macro_f1_mean": round(float(np.mean(vf1s)), 4),
                "mean_test_errors": round(float(np.mean(errs)), 2),
                "per_seed_macro_f1": [round(x, 4) for x in f1s],
                "per_seed_errors": errs,
                "per_class_recall_mean": {c: round(float(np.mean(rec_cls[c])), 4) for c in CLASSES},
            }
            rows.append({k: v for k, v in row.items() if k not in ("per_seed_macro_f1", "per_seed_errors", "per_class_recall_mean")})
            summaries[clf][cfg] = row

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    # Contrasts for Full100 extension + key 25% matrix
    contrasts = {}
    for clf in CLASSIFIERS:
        contrasts[clf] = {}
        a0_l = [np.asarray(records[(clf, "A0_x1_G0", s)]["test_logits"]) for s in SEEDS]
        f100_l = [np.asarray(records[(clf, "Full100_G0", s)]["test_logits"]) for s in SEEDS]
        f100_a1_l = [np.asarray(records[(clf, "Full100_A1_x2_G0", s)]["test_logits"]) for s in SEEDS]
        f100_a0r_l = [np.asarray(records[(clf, "Full100_A0R_x2_G0", s)]["test_logits"]) for s in SEEDS]
        for cfg in ["A1_x2_G0", "A3_x2_G0", "A5_x8_G0", "Full100_G0"]:
            cl = [np.asarray(records[(clf, cfg, s)]["test_logits"]) for s in SEEDS]
            contrasts[clf][f"{cfg}_vs_A0"] = _family_grouped_bootstrap(cl, a0_l, y_test, fam_test)
        for cfg in ["Full100_A0R_x2_G0", "Full100_A1_x2_G0", "Full100_A3_x2_G0", "Full100_A3_x2_G1", "Full100_A3_x2_G2"]:
            cl = [np.asarray(records[(clf, cfg, s)]["test_logits"]) for s in SEEDS]
            contrasts[clf][f"{cfg}_vs_Full100"] = _family_grouped_bootstrap(cl, f100_l, y_test, fam_test)
            if "A3" in cfg:
                contrasts[clf][f"{cfg}_vs_Full100_A1_x2"] = _family_grouped_bootstrap(cl, f100_a1_l, y_test, fam_test)
                contrasts[clf][f"{cfg}_vs_Full100_A0R_x2"] = _family_grouped_bootstrap(cl, f100_a0r_l, y_test, fam_test)

    # Figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    for ax, clf, title in zip(axes, CLASSIFIERS, ["v2 TinyCNN2D (Test Macro-F1)", "v2 ResNet-18 (Test Macro-F1)"]):
        means = [summaries[clf][c]["test_macro_f1_mean"] for c in CONFIGS_G0]
        sds = [summaries[clf][c]["test_macro_f1_sd"] for c in CONFIGS_G0]
        x = np.arange(len(CONFIGS_G0))
        ax.bar(x, means, yerr=sds, capsize=2, alpha=0.85, color="#4C72B0")
        ax.axhline(summaries[clf]["A0_x1_G0"]["test_macro_f1_mean"], ls="--", color="red", lw=1, label="A0 (25%)")
        ax.axhline(summaries[clf]["Full100_G0"]["test_macro_f1_mean"], ls=":", color="green", lw=1.2, label="Full (100%)")
        ax.set_ylabel("Macro-F1")
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right")
    axes[-1].set_xticks(np.arange(len(CONFIGS_G0)))
    axes[-1].set_xticklabels([c.replace("_G0", "") for c in CONFIGS_G0], rotation=45, ha="right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_v2_macro_f1.{ext}", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, clf, title in zip(axes, CLASSIFIERS, ["v2 Full100 2x Extension: TinyCNN2D", "v2 Full100 2x Extension: ResNet-18"]):
        means = [summaries[clf][c]["test_macro_f1_mean"] for c in EXT_CONFIGS]
        sds = [summaries[clf][c]["test_macro_f1_sd"] for c in EXT_CONFIGS]
        x = np.arange(len(EXT_CONFIGS))
        ax.bar(x, means, yerr=sds, capsize=3, alpha=0.85, color=["#777777", "#888888", "#55A868", "#4C72B0", "#4C72B0", "#4C72B0"])
        ax.set_xticks(x)
        ax.set_xticklabels(["Real", "Rep 2x", "Conv 2x", "A3 G0", "A3 G1", "A3 G2"], rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylabel("Test Macro-F1" if clf == "tiny_cnn_2d" else "")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_v2_full100_ext.{ext}", dpi=200)
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({"total_runs": len(records), "summaries": summaries, "contrasts": contrasts}, indent=2))
    print(f"Wrote {OUT_JSON}, {OUT_CSV}, and figures.")
    for clf in CLASSIFIERS:
        print(f"\n=== {clf} Full100 Extension ===")
        for cfg in EXT_CONFIGS:
            s = summaries[clf][cfg]
            print(f"  {cfg:20s}: F1={s['test_macro_f1_mean']:.4f}+/-{s['test_macro_f1_sd']:.4f} errs={s['mean_test_errors']:.1f} seeds={s['per_seed_macro_f1']}")


if __name__ == "__main__":
    main()

