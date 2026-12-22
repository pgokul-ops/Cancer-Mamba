#!/usr/bin/env python3
"""
scripts/experiments/analyze_phase4.py

Phase 4 evaluation, 5,000-replicate paired patient-level bootstrapping,
cumulative OV-Augment summary (A0, A0-R, A1, A2), and PNG/PDF visualizations.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap

SEEDS = [42, 100, 200]


def load_run(rdir: Path) -> Dict[str, Any]:
    summary = json.loads((rdir / "summary.json").read_text())
    oof_df = pd.read_csv(rdir / "oof_predictions_patient.csv").sort_values("patient_id").reset_index(drop=True)
    fold_aucs = [float(f["patient_level"]["roc_auc"]) for f in summary["per_fold"]]
    return {
        "summary": summary,
        "oof_df": oof_df,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "pooled_oof": summary["oof_patient_level"],
        "train_sec_total": float(sum(f["train_duration_sec"] for f in summary["per_fold"])),
        "peak_vram_mb": float(max(f["peak_vram_mb"] for f in summary["per_fold"])),
    }


def benjamini_hochberg(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    q = np.zeros(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        val = min(prev, p_vals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [round(float(x), 4) for x in q]


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase4_mixup"
    fig_dir = out_dir / "figures"

    # Load A0_v2 (using ResumableShuffleSampler for all 3 seeds), A1_x8, and A2 configs
    run_map = {
        "A0_v2": [
            out_dir / "A0_x1_s42_v2",
            REPO_ROOT / "runs/phase3_matrix/A0_x1_s100",
            REPO_ROOT / "runs/phase3_matrix/A0_x1_s200",
        ],
        "A2_alpha01": [out_dir / f"A2_alpha01_s{s}" for s in SEEDS],
        "A2_alpha02": [out_dir / f"A2_alpha02_s{s}" for s in SEEDS],
        "A2_alpha05": [out_dir / f"A2_alpha05_s{s}" for s in SEEDS],
        "A1_x8": [REPO_ROOT / f"runs/phase3_matrix/A1_x8_s{s}" for s in SEEDS],
    }

    loaded = {k: [load_run(p) for p in paths] for k, paths in run_map.items()}
    a0_legacy_s42 = load_run(REPO_ROOT / "runs/20261222_045637_baseline_a0_5fold")

    rows = []
    for key in ["A0_v2", "A2_alpha01", "A2_alpha02", "A2_alpha05"]:
        recs = loaded[key]
        mfa = [r["mean_fold_auc"] for r in recs]
        oof = [r["pooled_oof"]["roc_auc"] for r in recs]
        pr = [r["pooled_oof"]["pr_auc"] for r in recs]
        ba = [r["pooled_oof"]["balanced_accuracy"] for r in recs]
        f1 = [r["pooled_oof"]["f1"] for r in recs]
        se = [r["pooled_oof"]["sensitivity"] for r in recs]
        sp = [r["pooled_oof"]["specificity"] for r in recs]
        br = [r["pooled_oof"]["brier_score"] for r in recs]
        tr = [r["train_sec_total"] for r in recs]

        diag_agg = {}
        if key.startswith("A2_"):
            diags = [f["mixup_diagnostics"] for r in recs for f in r["summary"]["per_fold"]]
            diag_agg = {
                "same_class_fraction": round(float(np.mean([d["same_class_fraction"] for d in diags])), 4),
                "cross_class_fraction": round(float(np.mean([d["cross_class_fraction"] for d in diags])), 4),
                "self_pair_fraction": round(float(np.mean([d["self_pair_fraction"] for d in diags])), 4),
                "lambda_mean": round(float(np.mean([d["lambda_mean"] for d in diags])), 4),
                "lambda_std": round(float(np.mean([d["lambda_std"] for d in diags])), 4),
            }

        rows.append({
            "config": key,
            "mean_fold_roc_auc": round(float(np.mean(mfa)), 4),
            "seed_std_fold_roc_auc": round(float(np.std(mfa, ddof=1)), 4),
            "pooled_oof_roc_auc": round(float(np.mean(oof)), 4),
            "seed_std_oof_roc_auc": round(float(np.std(oof, ddof=1)), 4),
            "per_seed_oof_aucs": [round(x, 4) for x in oof],
            "pr_auc_mean": round(float(np.mean(pr)), 4),
            "balanced_acc_mean": round(float(np.mean(ba)), 4),
            "f1_mean": round(float(np.mean(f1)), 4),
            "sensitivity_mean": round(float(np.mean(se)), 4),
            "specificity_mean": round(float(np.mean(sp)), 4),
            "brier_mean": round(float(np.mean(br)), 4),
            "train_5fold_sec_mean": round(float(np.mean(tr)), 2),
            "peak_vram_mb": round(float(max(r["peak_vram_mb"] for r in recs)), 2),
            **diag_agg,
        })

    df_p4 = pd.DataFrame(rows)
    df_p4.to_csv(out_dir / "phase4_summary.csv", index=False)

    # Paired patient-level bootstrap (B=5000)
    a0_dfs = [r["oof_df"] for r in loaded["A0_v2"]]
    a1_dfs = [r["oof_df"] for r in loaded["A1_x8"]]
    boot_primary = {}
    boot_retro = {}
    for key in ["A2_alpha01", "A2_alpha02", "A2_alpha05"]:
        c_dfs = [r["oof_df"] for r in loaded[key]]
        boot_primary[f"{key}_vs_A0_v2"] = paired_patient_bootstrap(c_dfs, a0_dfs, n_boot=5000)
        boot_retro[f"{key}_vs_A1_x8_retrospective"] = paired_patient_bootstrap(c_dfs, a1_dfs, n_boot=5000)

    # BH FDR over the 3 prespecified primary tests
    p_list = [boot_primary[k]["p_value_exploratory"] for k in boot_primary]
    q_list = benjamini_hochberg(p_list)
    for k, qv in zip(boot_primary.keys(), q_list):
        boot_primary[k]["q_value_bh_fdr"] = qv

    # Cumulative summary across Phase 3 + Phase 4
    p3_df = pd.read_csv(REPO_ROOT / "runs/phase3_analysis/phase3_summary.csv")
    cum_df = pd.concat([p3_df, df_p4], ignore_index=True, sort=False)
    cum_df.to_csv(REPO_ROOT / "runs/cumulative_summary.csv", index=False)
    (REPO_ROOT / "runs/cumulative_summary.json").write_text(
        json.dumps(
            {
                "a0_legacy_s42_oof_auc": a0_legacy_s42["pooled_oof"]["roc_auc"],
                "a0_resumable_s42_oof_auc": loaded["A0_v2"][0]["pooled_oof"]["roc_auc"],
                "phase4_summary": rows,
                "boot_primary_prespecified": boot_primary,
                "boot_retrospective_vs_a1_x8": boot_retro,
            },
            indent=2,
        )
    )

    # Figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    alphas = [0.1, 0.2, 0.5]
    a0_row = df_p4[df_p4["config"] == "A0_v2"].iloc[0]
    a1_x8_oof = float(np.mean([r["pooled_oof"]["roc_auc"] for r in loaded["A1_x8"]]))
    a1_x8_fold = float(np.mean([r["mean_fold_auc"] for r in loaded["A1_x8"]]))

    # 1. ROC-AUC vs Mixup alpha
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, col, scol, a1_ref, title in [
        (ax1, "mean_fold_roc_auc", "seed_std_fold_roc_auc", a1_x8_fold, "Mean Fold Patient ROC-AUC"),
        (ax2, "pooled_oof_roc_auc", "seed_std_oof_roc_auc", a1_x8_oof, "Pooled OOF Patient ROC-AUC (N=72)"),
    ]:
        ys = [float(df_p4[df_p4["config"] == k].iloc[0][col]) for k in ["A2_alpha01", "A2_alpha02", "A2_alpha05"]]
        es = [float(df_p4[df_p4["config"] == k].iloc[0][scol]) for k in ["A2_alpha01", "A2_alpha02", "A2_alpha05"]]
        ax.errorbar(alphas, ys, yerr=es, marker="o", capsize=4, linewidth=2.0, label="A2 Mixup")
        ax.axhline(float(a0_row[col]), color="black", linestyle="--", label=f"A0_v2 ({a0_row[col]:.3f})")
        ax.axhline(a1_ref, color="#2ca02c", linestyle="-.", label=f"A1_x8 ({a1_ref:.3f})")
        ax.set_xticks(alphas); ax.set_xlabel("Mixup Beta(alpha, alpha)")
        ax.set_title(title); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)
    ax1.set_ylabel("ROC-AUC (Mean +/- Seed SD)")
    _save_fig(fig, fig_dir, "roc_auc_vs_alpha")

    # 2. Seed-wise performance distributions
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    keys = ["A0_v2", "A1_x8", "A2_alpha01", "A2_alpha02", "A2_alpha05"]
    for i, k in enumerate(keys):
        oofs = [r["pooled_oof"]["roc_auc"] for r in loaded[k]]
        ax.scatter([i] * len(oofs), oofs, s=55, zorder=3)
        ax.plot([i - 0.15, i + 0.15], [np.mean(oofs), np.mean(oofs)], color="black", linewidth=2)
    ax.axhline(0.5, color="gray", linestyle=":", label="Chance (0.500)")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=15)
    ax.set_ylabel("Pooled OOF ROC-AUC (per seed)")
    ax.set_title("Seed-Wise Pooled OOF ROC-AUC Across Methods (Seeds 42, 100, 200)")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "seed_distributions")

    # 3. Calibration comparison
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    for k, ls in [("A0_v2", "--"), ("A1_x8", "-."), ("A2_alpha01", "-"), ("A2_alpha02", "-"), ("A2_alpha05", "-")]:
        y_t = loaded[k][0]["oof_df"]["true_label"].to_numpy()
        y_p = np.mean([r["oof_df"]["predicted_prob"].to_numpy() for r in loaded[k]], axis=0)
        pt, pp = calibration_curve(y_t, y_p, n_bins=5, strategy="quantile")
        ax.plot(pp, pt, marker="o", linestyle=ls, label=k)
    ax.plot([0, 1], [0, 1], "k:", label="Ideal")
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Observed Positive Fraction")
    ax.set_title("3-Seed Mean Calibration Curves (N=72)"); ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "calibration_comparison")

    # 4. Sensitivity & Specificity
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    x = np.arange(len(df_p4))
    ax.bar(x - 0.18, df_p4["sensitivity_mean"], width=0.35, label="Sensitivity")
    ax.bar(x + 0.18, df_p4["specificity_mean"], width=0.35, label="Specificity")
    ax.set_xticks(x); ax.set_xticklabels(df_p4["config"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score (Threshold=0.50)")
    ax.set_title("Sensitivity vs Specificity (A0_v2 and A2 Mixup)"); ax.legend(frameon=False); ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "sensitivity_specificity")

    # 5. Sampled lambda distributions
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for k, a in [("A2_alpha01", 0.1), ("A2_alpha02", 0.2), ("A2_alpha05", 0.5)]:
        lams = loaded[k][0]["summary"]["per_fold"][0]["mixup_diagnostics"]["lambdas"]
        ax.hist(lams, bins=20, range=(0, 1), alpha=0.45, density=True, label=f"alpha={a}")
    ax.set_xlabel("Sampled Lambda"); ax.set_ylabel("Density")
    ax.set_title("Sampled Mixup Lambda Distributions (Fold 0, Seed 42, 480 Batches)")
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "lambda_distributions")

    # 6. Cumulative comparison (A0, A0-R, A1, A2)
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    cx = np.arange(len(cum_df))
    ax.bar(cx, cum_df["pooled_oof_roc_auc"], yerr=cum_df["seed_std_oof_roc_auc"], capsize=3)
    ax.axhline(0.5, color="gray", linestyle=":")
    ax.set_xticks(cx); ax.set_xticklabels(cum_df["config"], rotation=25)
    ax.set_ylim(0.4, 0.65); ax.set_ylabel("Pooled OOF ROC-AUC (Mean +/- Seed SD)")
    ax.set_title("Cumulative OV-Augment Comparison: A0, A0-R, A1, and A2")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "cumulative_comparison")

    print(df_p4[["config", "mean_fold_roc_auc", "seed_std_fold_roc_auc", "pooled_oof_roc_auc", "seed_std_oof_roc_auc", "pr_auc_mean", "brier_mean", "train_5fold_sec_mean"]].to_string(index=False))
    print("\nA0 legacy s42 OOF AUC:", a0_legacy_s42["pooled_oof"]["roc_auc"], "| A0_v2 resumable s42 OOF AUC:", loaded["A0_v2"][0]["pooled_oof"]["roc_auc"])
    print("\n=== Primary Prespecified Bootstrap (vs A0_v2) ===")
    print(json.dumps(boot_primary, indent=2))
    print("\n=== Retrospective Exploratory Bootstrap (vs A1_x8) ===")
    print(json.dumps(boot_retro, indent=2))


if __name__ == "__main__":
    main()

