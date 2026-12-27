#!/usr/bin/env python3
"""Analyze all 162 OV-Augment-US runs: macro-F1, accuracy, balanced acc, per-class F1/recall, paired family-bootstrap CIs, and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import CLASSES

FULL_DIR = REPO_ROOT / "runs" / "full"
RUNS_DIR = FULL_DIR / "runs"
FIG_DIR = FULL_DIR / "figures"
OUT_JSON = FULL_DIR / "ovus_analysis.json"
OUT_CSV = FULL_DIR / "ovus_results_table.csv"

SEEDS = [42, 100, 200]
CLASSIFIERS = ["tiny_cnn_2d", "resnet18"]
CONFIGS_G0 = [
    "A0_x1_G0",
    "A0R_x2_G0", "A0R_x4_G0", "A0R_x8_G0",
    "A1_x2_G0", "A1_x4_G0", "A1_x8_G0",
    "A2_a01_G0", "A2_a02_G0", "A2_a05_G0",
    "A3R_x2_G0",
    "A3_x2_G0", "A3_x4_G0", "A3_x8_G0",
    "A4_x2_G0", "A4_x4_G0", "A4_x8_G0",
    "A5_x2_G0", "A5_x4_G0", "A5_x8_G0",
    "Full100_G0",
]
CONFIGS_G12 = [
    f"{m}_x8_{g}" for g in ("G1", "G2") for m in ("A3", "A4", "A5")
]
ALL_CONFIGS = CONFIGS_G0 + CONFIGS_G12


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int = 5) -> float:
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return float(np.mean(f1))


def _family_grouped_bootstrap(
    cand_logits: List[np.ndarray],
    ref_logits: List[np.ndarray],
    y_true: np.ndarray,
    family_ids: List[str],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Stratified-by-class family-grouped paired bootstrap on test set (345 images)."""
    fam_to_indices: Dict[str, List[int]] = {}
    fam_to_label: Dict[str, int] = {}
    for idx, (fid, lbl) in enumerate(zip(family_ids, y_true)):
        fam_to_indices.setdefault(fid, []).append(idx)
        fam_to_label[fid] = int(lbl)

    fams_by_cls = {c: [f for f, l in fam_to_label.items() if l == c] for c in range(len(CLASSES))}
    c_preds = [np.argmax(lg, axis=1) for lg in cand_logits]
    r_preds = [np.argmax(lg, axis=1) for lg in ref_logits]

    obs_c = float(np.mean([_macro_f1_np(y_true, p) for p in c_preds]))
    obs_r = float(np.mean([_macro_f1_np(y_true, p) for p in r_preds]))
    obs_d = obs_c - obs_r

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx_list = []
        for c in range(len(CLASSES)):
            cf = fams_by_cls[c]
            chosen = rng.choice(cf, size=len(cf), replace=True)
            for f in chosen:
                idx_list.extend(fam_to_indices[f])
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        yb = y_true[idx_arr]
        fc = np.mean([_macro_f1_np(yb, p[idx_arr]) for p in c_preds])
        fr = np.mean([_macro_f1_np(yb, p[idx_arr]) for p in r_preds])
        deltas.append(fc - fr)

    arr = np.asarray(deltas)
    return {
        "obs_cand_macro_f1": round(obs_c, 4),
        "obs_ref_macro_f1": round(obs_r, 4),
        "obs_delta": round(obs_d, 4),
        "boot_se": round(float(np.std(arr, ddof=1)), 4),
        "ci_95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def main() -> None:
    manifest = json.loads((REPO_ROOT / "data" / "splits" / "manifest_us_v1.json").read_text())
    te_entries = [e for e in manifest["entries"] if e["split"] == "test"]
    y_test = np.array([int(e["label"]) for e in te_entries], dtype=np.int64)
    fam_test = [e["family_id"] for e in te_entries]

    records: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for clf in CLASSIFIERS:
        for cfg in ALL_CONFIGS:
            for seed in SEEDS:
                p = RUNS_DIR / f"{clf}__{cfg}__s{seed}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing run file: {p}")
                records[(clf, cfg, seed)] = json.loads(p.read_text())

    table_rows = []
    summaries: Dict[str, Dict[str, Any]] = {}
    for clf in CLASSIFIERS:
        summaries[clf] = {}
        for cfg in ALL_CONFIGS:
            te_f1s, te_accs, te_baccs, va_f1s, durs = [], [], [], [], []
            cm_sum = np.zeros((5, 5), dtype=int)
            per_cls_f1 = {c: [] for c in CLASSES}
            per_cls_rec = {c: [] for c in CLASSES}
            for seed in SEEDS:
                r = records[(clf, cfg, seed)]
                tm = r["test_metrics"]
                vm = r["val_metrics"]
                te_f1s.append(tm["macro_f1"])
                te_accs.append(tm["accuracy"])
                te_baccs.append(tm["balanced_accuracy"])
                va_f1s.append(vm["macro_f1"])
                durs.append(r["fit_stats"]["train_duration_sec"])
                cm_sum += np.asarray(tm["confusion_matrix"], dtype=int)
                for c in CLASSES:
                    per_cls_f1[c].append(tm["per_class_f1"][c])
                    per_cls_rec[c].append(tm["per_class_recall"][c])

            row = {
                "classifier": clf,
                "config": cfg,
                "test_macro_f1_mean": round(float(np.mean(te_f1s)), 4),
                "test_macro_f1_sd": round(float(np.std(te_f1s, ddof=1)), 4),
                "test_acc_mean": round(float(np.mean(te_accs)), 4),
                "test_bal_acc_mean": round(float(np.mean(te_baccs)), 4),
                "val_macro_f1_mean": round(float(np.mean(va_f1s)), 4),
                "train_sec_mean": round(float(np.mean(durs)), 2),
            }
            table_rows.append(row)
            summaries[clf][cfg] = {
                **row,
                "per_class_f1_mean": {c: round(float(np.mean(per_cls_f1[c])), 4) for c in CLASSES},
                "per_class_recall_mean": {c: round(float(np.mean(per_cls_rec[c])), 4) for c in CLASSES},
                "confusion_matrix_sum_3seeds": cm_sum.tolist(),
            }

    df_tab = pd.DataFrame(table_rows)
    df_tab.to_csv(OUT_CSV, index=False)

    # Paired contrasts vs A0 and matched A0-R
    contrasts: Dict[str, Dict[str, Any]] = {}
    for clf in CLASSIFIERS:
        contrasts[clf] = {}
        a0_logits = [np.asarray(records[(clf, "A0_x1_G0", s)]["test_logits"]) for s in SEEDS]
        for cfg in ALL_CONFIGS:
            if cfg == "A0_x1_G0":
                continue
            c_logits = [np.asarray(records[(clf, cfg, s)]["test_logits"]) for s in SEEDS]
            contrasts[clf][f"{cfg}_vs_A0"] = _family_grouped_bootstrap(c_logits, a0_logits, y_test, fam_test)
            # Matched repetition control if x2/x4/x8 for A1/A3/A4/A5
            for k in (2, 4, 8):
                if f"_x{k}_" in cfg and not cfg.startswith("A0R"):
                    r_logits = [np.asarray(records[(clf, f"A0R_x{k}_G0", s)]["test_logits"]) for s in SEEDS]
                    contrasts[clf][f"{cfg}_vs_A0R_x{k}"] = _family_grouped_bootstrap(c_logits, r_logits, y_test, fam_test)

    # Generator replicate variability at x8
    gen_var = {}
    for clf in CLASSIFIERS:
        gen_var[clf] = {}
        for m in ("A3", "A4", "A5"):
            g_means = [summaries[clf][f"{m}_x8_{g}"]["test_macro_f1_mean"] for g in ("G0", "G1", "G2")]
            gen_var[clf][m] = {
                "G0_G1_G2_means": g_means,
                "across_gen_mean": round(float(np.mean(g_means)), 4),
                "across_gen_sd": round(float(np.std(g_means, ddof=1)), 4),
            }

    # Figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    for ax, clf, title in zip(axes, CLASSIFIERS, ["TinyCNN2D (Test Macro-F1)", "ResNet-18 (Test Macro-F1)"]):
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
        fig.savefig(FIG_DIR / f"fig1_macro_f1_by_method.{ext}", dpi=200)
    plt.close(fig)

    out = {
        "total_runs_verified": len(records),
        "summaries": summaries,
        "paired_contrasts": contrasts,
        "generator_variability_x8": gen_var,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_JSON}, {OUT_CSV}, and figures.")


if __name__ == "__main__":
    main()

