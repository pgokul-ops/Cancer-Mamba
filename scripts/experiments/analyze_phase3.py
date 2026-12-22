#!/usr/bin/env python3
"""
scripts/experiments/analyze_phase3.py

Aggregates all 105 Phase 3 runs (7 configs x 3 seeds x 5 folds),
performs 5,000-replicate paired patient-level bootstrapping (grouping by real
patient across seeds and methods), and exports summary CSV/JSON + PNG/PDF figures.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SEEDS = [42, 100, 200]
CONFIGS = [
    ("A0", 1),
    ("A0-R", 2),
    ("A0-R", 4),
    ("A0-R", 8),
    ("A1", 2),
    ("A1", 4),
    ("A1", 8),
]


def get_run_dir(method: str, expansion: int, seed: int) -> Path:
    if method == "A0" and expansion == 1 and seed == 42:
        return REPO_ROOT / "runs" / "20261222_045637_baseline_a0_5fold"
    return REPO_ROOT / "runs" / "phase3_matrix" / f"{method}_x{expansion}_s{seed}"


def load_config_seed(method: str, expansion: int, seed: int) -> Dict[str, Any]:
    rdir = get_run_dir(method, expansion, seed)
    summary = json.loads((rdir / "summary.json").read_text())
    oof_df = pd.read_csv(rdir / "oof_predictions_patient.csv").sort_values("patient_id").reset_index(drop=True)
    fold_aucs = [float(f["patient_level"]["roc_auc"]) for f in summary["per_fold"]]
    return {
        "summary": summary,
        "oof_df": oof_df,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "std_fold_auc": float(np.std(fold_aucs, ddof=1)),
        "fold_aucs": fold_aucs,
        "pooled_oof": summary["oof_patient_level"],
        "train_sec_total": float(sum(f["train_duration_sec"] for f in summary["per_fold"])),
        "aug_gen_sec_total": float(sum(f.get("aug_gen_sec", 0.0) for f in summary["per_fold"])),
        "peak_vram_mb": float(max(f["peak_vram_mb"] for f in summary["per_fold"])),
    }


def paired_patient_bootstrap(
    cand_dfs: List[pd.DataFrame],
    ref_dfs: List[pd.DataFrame],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Paired patient-level bootstrap across N=72 real patients, keeping each patient's
    predictions grouped across all 3 seeds and both methods.
    """
    y_true = cand_dfs[0]["true_label"].to_numpy()
    pids = cand_dfs[0]["patient_id"].tolist()
    for df in cand_dfs + ref_dfs:
        assert df["patient_id"].tolist() == pids, "Patient alignment mismatch!"

    cand_probs = np.stack([df["predicted_prob"].to_numpy() for df in cand_dfs], axis=0)  # (3, 72)
    ref_probs = np.stack([df["predicted_prob"].to_numpy() for df in ref_dfs], axis=0)    # (3, 72)
    n_pat = len(y_true)

    obs_cand = float(np.mean([roc_auc_score(y_true, cand_probs[s]) for s in range(len(cand_dfs))]))
    obs_ref = float(np.mean([roc_auc_score(y_true, ref_probs[s]) for s in range(len(ref_dfs))]))
    obs_delta = obs_cand - obs_ref

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        cb = np.mean([roc_auc_score(yb, cand_probs[s, idx]) for s in range(len(cand_dfs))])
        rb = np.mean([roc_auc_score(yb, ref_probs[s, idx]) for s in range(len(ref_dfs))])
        deltas.append(cb - rb)

    arr = np.array(deltas)
    ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "obs_cand_auc": round(obs_cand, 4),
        "obs_ref_auc": round(obs_ref, 4),
        "obs_delta": round(obs_delta, 4),
        "boot_se": round(float(np.std(arr, ddof=1)), 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value_exploratory": round(min(1.0, p_two), 4),
        "n_replicates": len(deltas),
    }


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase3_analysis"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_data: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = {}
    rows = []

    for method, exp in CONFIGS:
        all_data[(method, exp)] = {}
        seed_recs = []
        for s in SEEDS:
            rec = load_config_seed(method, exp, s)
            all_data[(method, exp)][s] = rec
            seed_recs.append(rec)

        mean_fold_aucs = [r["mean_fold_auc"] for r in seed_recs]
        oof_aucs = [r["pooled_oof"]["roc_auc"] for r in seed_recs]
        pr_aucs = [r["pooled_oof"]["pr_auc"] for r in seed_recs]
        baccs = [r["pooled_oof"]["balanced_accuracy"] for r in seed_recs]
        f1s = [r["pooled_oof"]["f1"] for r in seed_recs]
        senss = [r["pooled_oof"]["sensitivity"] for r in seed_recs]
        specs = [r["pooled_oof"]["specificity"] for r in seed_recs]
        briers = [r["pooled_oof"]["brier_score"] for r in seed_recs]
        trains = [r["train_sec_total"] for r in seed_recs]
        augs = [r["aug_gen_sec_total"] for r in seed_recs]
        all_fold_aucs = [fa for r in seed_recs for fa in r["fold_aucs"]]

        rows.append({
            "config": f"{method}_x{exp}",
            "method": method,
            "expansion_factor": exp,
            "mean_fold_roc_auc": round(float(np.mean(mean_fold_aucs)), 4),
            "seed_std_fold_roc_auc": round(float(np.std(mean_fold_aucs, ddof=1)), 4),
            "fold_std_roc_auc": round(float(np.std(all_fold_aucs, ddof=1)), 4),
            "pooled_oof_roc_auc": round(float(np.mean(oof_aucs)), 4),
            "seed_std_oof_roc_auc": round(float(np.std(oof_aucs, ddof=1)), 4),
            "per_seed_oof_aucs": [round(x, 4) for x in oof_aucs],
            "per_seed_mean_fold_aucs": [round(x, 4) for x in mean_fold_aucs],
            "pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
            "pr_auc_std": round(float(np.std(pr_aucs, ddof=1)), 4),
            "balanced_acc_mean": round(float(np.mean(baccs)), 4),
            "balanced_acc_std": round(float(np.std(baccs, ddof=1)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "f1_std": round(float(np.std(f1s, ddof=1)), 4),
            "sensitivity_mean": round(float(np.mean(senss)), 4),
            "sensitivity_std": round(float(np.std(senss, ddof=1)), 4),
            "specificity_mean": round(float(np.mean(specs)), 4),
            "specificity_std": round(float(np.std(specs, ddof=1)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "brier_std": round(float(np.std(briers, ddof=1)), 4),
            "train_5fold_sec_mean": round(float(np.mean(trains)), 2),
            "aug_gen_5fold_sec_mean": round(float(np.mean(augs)), 3),
            "peak_vram_mb": round(float(max(r["peak_vram_mb"] for r in seed_recs)), 2),
        })

    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "phase3_summary.csv", index=False)

    # Paired patient-level bootstrapping (5,000 replicates)
    a0_dfs = [all_data[("A0", 1)][s]["oof_df"] for s in SEEDS]
    boot_results = {}
    for method, exp in CONFIGS[1:]:
        cand_dfs = [all_data[(method, exp)][s]["oof_df"] for s in SEEDS]
        boot_results[f"{method}_x{exp}_vs_A0"] = paired_patient_bootstrap(cand_dfs, a0_dfs, n_boot=5000)
        if method == "A1":
            ctrl_dfs = [all_data[("A0-R", exp)][s]["oof_df"] for s in SEEDS]
            boot_results[f"A1_x{exp}_vs_A0-R_x{exp}"] = paired_patient_bootstrap(cand_dfs, ctrl_dfs, n_boot=5000)

    payload = {"summary": rows, "paired_bootstrap_5000": boot_results}
    (out_dir / "phase3_summary.json").write_text(json.dumps(payload, indent=2))

    # Plots
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    exps = [2, 4, 8]
    a0_row = df_sum[df_sum["config"] == "A0_x1"].iloc[0]

    def _get(m, e, col):
        return float(df_sum[(df_sum["method"] == m) & (df_sum["expansion_factor"] == e)].iloc[0][col])

    # 1. Mean fold & Pooled OOF ROC-AUC vs expansion factor
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, col, scol, title in [
        (ax1, "mean_fold_roc_auc", "seed_std_fold_roc_auc", "Mean Fold Patient ROC-AUC"),
        (ax2, "pooled_oof_roc_auc", "seed_std_oof_roc_auc", "Pooled OOF Patient ROC-AUC (N=72)"),
    ]:
        a0r_y = [_get("A0-R", e, col) for e in exps]
        a0r_e = [_get("A0-R", e, scol) for e in exps]
        a1_y = [_get("A1", e, col) for e in exps]
        a1_e = [_get("A1", e, scol) for e in exps]
        ax.errorbar(exps, a0r_y, yerr=a0r_e, marker="s", capsize=4, linewidth=1.8, label="A0-R (Replication)")
        ax.errorbar(exps, a1_y, yerr=a1_e, marker="o", capsize=4, linewidth=1.8, label="A1 (Conventional 3D)")
        ax.axhline(float(a0_row[col]), color="black", linestyle="--", linewidth=1.2, label=f"A0 1x ({a0_row[col]:.3f})")
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.0, label="Chance (0.500)")
        ax.set_xticks(exps)
        ax.set_xticklabels([f"{e}x" for e in exps])
        ax.set_xlabel("Dataset Expansion Factor")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)
    ax1.set_ylabel("ROC-AUC (Mean +/- Seed SD, 3 Seeds)")
    _save_fig(fig, fig_dir, "roc_auc_vs_expansion")

    # 2. PR-AUC vs expansion
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.errorbar(exps, [_get("A0-R", e, "pr_auc_mean") for e in exps], yerr=[_get("A0-R", e, "pr_auc_std") for e in exps], marker="s", capsize=4, label="A0-R (Replication)")
    ax.errorbar(exps, [_get("A1", e, "pr_auc_mean") for e in exps], yerr=[_get("A1", e, "pr_auc_std") for e in exps], marker="o", capsize=4, label="A1 (Conventional 3D)")
    ax.axhline(float(a0_row["pr_auc_mean"]), color="black", linestyle="--", label=f"A0 1x ({a0_row['pr_auc_mean']:.3f})")
    ax.set_xticks(exps); ax.set_xticklabels([f"{e}x" for e in exps])
    ax.set_xlabel("Dataset Expansion Factor"); ax.set_ylabel("Pooled OOF PR-AUC")
    ax.set_title("PR-AUC vs Expansion Factor (3 Seeds)"); ax.legend(frameon=False); ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "pr_auc_vs_expansion")

    # 3. Threshold metrics (Bal Acc, Sensitivity, Specificity)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cfgs = df_sum["config"].tolist()
    x = np.arange(len(cfgs))
    w = 0.25
    ax.bar(x - w, df_sum["balanced_acc_mean"], width=w, label="Balanced Acc")
    ax.bar(x, df_sum["sensitivity_mean"], width=w, label="Sensitivity")
    ax.bar(x + w, df_sum["specificity_mean"], width=w, label="Specificity")
    ax.set_xticks(x); ax.set_xticklabels(cfgs, rotation=20)
    ax.set_ylim(0.0, 1.08); ax.set_ylabel("Score (Threshold = 0.50)")
    ax.set_title("Pooled OOF Threshold-Dependent Metrics Across Configurations")
    ax.legend(frameon=False, ncol=3); ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "threshold_metrics_vs_expansion")

    # 4. Seed-level vs Fold-level variability
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - 0.18, df_sum["seed_std_oof_roc_auc"], width=0.35, label="Seed-level SD (Pooled OOF)")
    ax.bar(x + 0.18, df_sum["fold_std_roc_auc"], width=0.35, label="Fold-level SD (Across 5x3 Folds)")
    ax.set_xticks(x); ax.set_xticklabels(cfgs, rotation=20)
    ax.set_ylabel("ROC-AUC Standard Deviation")
    ax.set_title("Seed-Level vs Fold-Level Performance Variability")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "variability_decomposition")

    # 5. Compute & Augmentation generation costs
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.bar(x, df_sum["train_5fold_sec_mean"], label="5-Fold Train Time (480 steps/fold)")
    ax.set_xticks(x); ax.set_xticklabels(cfgs, rotation=20)
    ax.set_ylabel("Mean 5-Fold Training Time (s)")
    ax.set_title("Training Wall Time Across Configurations (T4 GPU)")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "compute_costs")

    print(df_sum[["config", "mean_fold_roc_auc", "seed_std_fold_roc_auc", "pooled_oof_roc_auc", "seed_std_oof_roc_auc", "pr_auc_mean", "brier_mean", "train_5fold_sec_mean"]].to_string(index=False))
    print("\n=== Paired Patient-Level Bootstrap (B=5000) ===")
    print(json.dumps(boot_results, indent=2))


if __name__ == "__main__":
    main()

