#!/usr/bin/env python3
"""Phase 8A: Statistical analysis, paired interaction bootstraps, cross-fold calibration audit, and figures."""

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
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
from scripts.experiments.analyze_phase4 import benjamini_hochberg
from src.evaluation.metrics import compute_binary_classification_metrics


METHODS = ["A0_v2", "A0-R_x8", "A1_x8", "A2_alpha02", "A3_x8", "A4_x8", "A5_x8"]
BUDGETS = [480, 960, 1920]
SEEDS = [42, 100, 200]


def load_phase8a_seed_run(method: str, budget: int, seed: int) -> Dict[str, Any]:
    rdir = REPO_ROOT / "runs" / "phase8a_matrix" / f"{method}_b{budget}_s{seed}"
    per_fold = []
    pat_frames = []
    for f in range(5):
        fdir = rdir / f"fold_{f}"
        m = json.loads((fdir / "metrics.json").read_text())
        per_fold.append(m)
        pdf = pd.read_csv(fdir / "patient_predictions.csv")
        pdf["fold"] = f
        pat_frames.append(pdf)
    oof_df = pd.concat(pat_frames, ignore_index=True).sort_values("patient_id").reset_index(drop=True)
    pooled = compute_binary_classification_metrics(
        oof_df["true_label"].values, oof_df["predicted_prob"].values, threshold=0.5
    )
    fold_aucs = [float(x["patient_level"]["roc_auc"]) for x in per_fold]
    return {
        "per_fold": per_fold,
        "oof_df": oof_df,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "fold_aucs": fold_aucs,
        "pooled_oof": pooled,
        "train_5fold_sec": float(sum(x["cumulative_train_duration_sec"] for x in per_fold)),
        "peak_vram_mb": float(max(x["peak_vram_mb"] for x in per_fold)),
        "eff_passes_mean": float(np.mean([x["effective_passes"] for x in per_fold])),
        "final_loss_mean": float(np.mean([x["final_train_loss"] for x in per_fold if x.get("final_train_loss") is not None])),
    }


def paired_interaction_bootstrap(
    cand_end_dfs: List[pd.DataFrame],
    cand_start_dfs: List[pd.DataFrame],
    ref_end_dfs: List[pd.DataFrame],
    ref_start_dfs: List[pd.DataFrame],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Bootstrap (cand_end - cand_start) - (ref_end - ref_start) paired at patient level."""
    pids = cand_end_dfs[0]["patient_id"].values
    y_true = cand_end_dfs[0]["true_label"].values.astype(int)

    def _avg_probs(dfs: List[pd.DataFrame]) -> np.ndarray:
        return np.mean([df.sort_values("patient_id")["predicted_prob"].values for df in dfs], axis=0)

    ce_p = _avg_probs(cand_end_dfs)
    cs_p = _avg_probs(cand_start_dfs)
    re_p = _avg_probs(ref_end_dfs)
    rs_p = _avg_probs(ref_start_dfs)

    obs_ce = float(roc_auc_score(y_true, ce_p))
    obs_cs = float(roc_auc_score(y_true, cs_p))
    obs_re = float(roc_auc_score(y_true, re_p))
    obs_rs = float(roc_auc_score(y_true, rs_p))
    obs_inter = (obs_ce - obs_cs) - (obs_re - obs_rs)

    rng = np.random.default_rng(seed)
    n = len(pids)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        inter_b = (
            float(roc_auc_score(yb, ce_p[idx])) - float(roc_auc_score(yb, cs_p[idx]))
        ) - (
            float(roc_auc_score(yb, re_p[idx])) - float(roc_auc_score(yb, rs_p[idx]))
        )
        deltas.append(inter_b)

    arr = np.array(deltas)
    ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "obs_cand_delta": round(obs_ce - obs_cs, 4),
        "obs_ref_delta": round(obs_re - obs_rs, 4),
        "obs_interaction": round(obs_inter, 4),
        "boot_se": round(float(np.std(arr, ddof=1)), 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value_exploratory": round(min(1.0, p_two), 4),
        "n_replicates": len(deltas),
    }


def compute_calibration_stats(oof_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute per-fold logit stats and pooled logistic calibration intercept & slope."""
    probs = np.clip(oof_df["predicted_prob"].values, 1e-6, 1.0 - 1e-6)
    logits = np.log(probs / (1.0 - probs))
    y = oof_df["true_label"].values.astype(int)

    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)
    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])

    per_fold_stats = []
    for f in range(5):
        sub = oof_df[oof_df["fold"] == f]
        sp = np.clip(sub["predicted_prob"].values, 1e-6, 1.0 - 1e-6)
        sl = np.log(sp / (1.0 - sp))
        per_fold_stats.append({
            "fold": f,
            "n_patients": int(len(sub)),
            "val_pos_prevalence": round(float(sub["true_label"].mean()), 4),
            "prob_mean": round(float(sp.mean()), 4),
            "prob_std": round(float(sp.std()), 4),
            "logit_mean": round(float(sl.mean()), 4),
            "logit_std": round(float(sl.std()), 4),
            "logit_min": round(float(sl.min()), 4),
            "logit_max": round(float(sl.max()), 4),
            "fold_roc_auc": round(float(roc_auc_score(sub["true_label"].values, sp)), 4),
        })
    return {
        "calibration_intercept": round(intercept, 4),
        "calibration_slope": round(slope, 4),
        "per_fold": per_fold_stats,
    }


def update_cumulative_summary(new_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    csv_path = REPO_ROOT / "runs" / "cumulative_summary.csv"
    json_path = REPO_ROOT / "runs" / "cumulative_summary.json"
    df = pd.read_csv(csv_path)
    df = df[~df["config"].isin([r["config"] for r in new_rows])].copy()
    for s in new_rows:
        row = {col: s.get(col, np.nan) for col in df.columns}
        row["per_seed_oof_aucs"] = json.dumps(s["per_seed_oof_aucs"])
        row["per_seed_mean_fold_aucs"] = json.dumps(s["per_seed_mean_fold_aucs"])
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(csv_path, index=False)
    records = df.where(pd.notnull(df), None).to_dict(orient="records")
    json_path.write_text(json.dumps(records, indent=2))
    return df


def make_figures(
    summary_df: pd.DataFrame,
    loaded: Dict[tuple, List[Dict[str, Any]]],
    contrasts: List[Dict[str, Any]],
    interactions: List[Dict[str, Any]],
    trivial: Dict[str, Any],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    colors = {
        "A0_v2": "black",
        "A0-R_x8": "gray",
        "A1_x8": "tab:blue",
        "A2_alpha02": "tab:purple",
        "A3_x8": "tab:green",
        "A4_x8": "tab:orange",
        "A5_x8": "tab:red",
    }

    # Fig 1: ROC-AUC vs optimizer-step budget
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, col, title, triv_val in [
        (axes[0], "pooled_oof_roc_auc", "Pooled OOF ROC-AUC vs Training Budget", trivial["prevalence_predictor"]["pooled_oof"]["roc_auc"]),
        (axes[1], "mean_fold_roc_auc", "Mean Fold ROC-AUC vs Training Budget", trivial["prevalence_predictor"]["mean_fold_roc_auc"]),
    ]:
        ax.axhline(triv_val, color="brown", linestyle=":", linewidth=1.4, label=f"Trivial Prev ({triv_val:.4f})")
        for m in METHODS:
            sub = summary_df[summary_df["method_cfg"] == m].sort_values("budget")
            ax.plot(sub["budget"], sub[col], marker="o", color=colors[m], linewidth=1.8, label=m)
        ax.set_xticks(BUDGETS)
        ax.set_xlabel("Optimizer Steps")
        ax.set_ylabel("ROC-AUC (3-seed mean)")
        ax.set_title(title)
        ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_auc_vs_budget.png", dpi=200)
    fig.savefig(fig_dir / "fig1_auc_vs_budget.pdf")
    plt.close(fig)

    # Fig 2: PR-AUC & Brier score vs budget + trivial baseline
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, col, title, triv_val in [
        (axes[0], "pr_auc_mean", "PR-AUC vs Training Budget", trivial["prevalence_predictor"]["pooled_oof"]["pr_auc"]),
        (axes[1], "brier_mean", "Brier Score vs Training Budget (lower=better)", trivial["prevalence_predictor"]["pooled_oof"]["brier_score"]),
    ]:
        ax.axhline(triv_val, color="brown", linestyle=":", linewidth=1.4, label=f"Trivial Prev ({triv_val:.4f})")
        for m in METHODS:
            sub = summary_df[summary_df["method_cfg"] == m].sort_values("budget")
            ax.plot(sub["budget"], sub[col], marker="s", color=colors[m], linewidth=1.8, label=m)
        ax.set_xticks(BUDGETS)
        ax.set_xlabel("Optimizer Steps")
        ax.set_ylabel(title.split(" vs")[0])
        ax.set_title(title)
        ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_pr_auc_brier_vs_budget.png", dpi=200)
    fig.savefig(fig_dir / "fig2_pr_auc_brier_vs_budget.pdf")
    plt.close(fig)

    # Fig 3: Training loss trajectory + effective passes vs Pooled ROC-AUC
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for m in METHODS:
        # Fold 0, seed 42 trajectory history
        hpath = REPO_ROOT / "runs" / "phase8a_matrix" / "trajectories" / f"{m}_s42" / "fold_0" / "history.json"
        if hpath.exists():
            h = json.loads(hpath.read_text())
            axes[0].plot([r["optimizer_step"] for r in h], [r["mean_loss"] for r in h], color=colors[m], label=m, alpha=0.85)
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Training BCE Loss (Fold 0, Seed 42)")
    axes[0].set_title("Training Loss Trajectories (up to 1,920 steps)")
    axes[0].legend(fontsize=7.5)

    for m in METHODS:
        sub = summary_df[summary_df["method_cfg"] == m].sort_values("budget")
        axes[1].plot(sub["eff_passes_mean"], sub["pooled_oof_roc_auc"], marker="o", color=colors[m], label=m)
    axes[1].set_xlabel("Effective Dataset Passes")
    axes[1].set_ylabel("Pooled OOF ROC-AUC")
    axes[1].set_title("Effective Dataset Passes vs Pooled OOF ROC-AUC")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_loss_and_passes.png", dpi=200)
    fig.savefig(fig_dir / "fig3_loss_and_passes.pdf")
    plt.close(fig)

    # Fig 4: Paired bootstrap CIs (contrasts + interactions)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ax = axes[0]
    y_pos = np.arange(len(contrasts))
    ax.axvline(0.0, color="black", linestyle="--")
    ax.errorbar(
        [c["obs_delta"] for c in contrasts],
        y_pos,
        xerr=[[c["obs_delta"] - c["ci_95_low"] for c in contrasts], [c["ci_95_high"] - c["obs_delta"] for c in contrasts]],
        fmt="o", color="tab:blue", capsize=4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c["comparison"] for c in contrasts], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Delta Pooled OOF ROC-AUC (95% CI)")
    ax.set_title("Prespecified Direct Contrasts")

    ax2 = axes[1]
    y_pos2 = np.arange(len(interactions))
    ax2.axvline(0.0, color="black", linestyle="--")
    ax2.errorbar(
        [c["obs_interaction"] for c in interactions],
        y_pos2,
        xerr=[[c["obs_interaction"] - c["ci_95_low"] for c in interactions], [c["ci_95_high"] - c["obs_interaction"] for c in interactions]],
        fmt="D", color="tab:red", capsize=4,
    )
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels([c["comparison"] for c in interactions], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Interaction Contrast (95% CI)")
    ax2.set_title("Augmentation-by-Budget Interactions")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_interaction_bootstrap_forest.png", dpi=200)
    fig.savefig(fig_dir / "fig4_interaction_bootstrap_forest.pdf")
    plt.close(fig)

    # Fig 5: Seed/Fold variability & compute cost
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    b1920 = summary_df[summary_df["budget"] == 1920]
    x = np.arange(len(METHODS))
    axes[0].bar(x, [float(b1920[b1920["method_cfg"] == m]["pooled_oof_roc_auc"].iloc[0]) for m in METHODS],
                yerr=[float(b1920[b1920["method_cfg"] == m]["seed_std_oof_roc_auc"].iloc[0]) for m in METHODS],
                color=[colors[m] for m in METHODS], alpha=0.8, capsize=4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(METHODS, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Pooled OOF ROC-AUC (mean ± seed std)")
    axes[0].set_title("Seed Variability at 1,920 Steps")

    for m in METHODS:
        sub = summary_df[summary_df["method_cfg"] == m]
        axes[1].scatter(sub["train_5fold_sec_mean"], sub["pooled_oof_roc_auc"], color=colors[m], label=m, s=55)
    axes[1].set_xlabel("5-Fold Training Duration (sec, T4)")
    axes[1].set_ylabel("Pooled OOF ROC-AUC")
    axes[1].set_title("Compute Cost vs Performance")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_seed_and_fold_variability.png", dpi=200)
    fig.savefig(fig_dir / "fig5_seed_and_fold_variability.pdf")
    plt.close(fig)

    # Fig 6: Cross-fold calibration & logit shift explaining mean_fold > pooled_oof
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot([0, 1], [0, 1], "k--", label="Ideal")
    for m in ["A0_v2", "A4_x8", "A5_x8"]:
        y_t = np.concatenate([r["oof_df"]["true_label"].values for r in loaded[(m, 1920)]])
        y_p = np.concatenate([r["oof_df"]["predicted_prob"].values for r in loaded[(m, 1920)]])
        pt, pp = calibration_curve(y_t, y_p, n_bins=5, strategy="quantile")
        axes[0].plot(pp, pt, marker="o", color=colors[m], label=f"{m} (1920)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Fraction of Positives")
    axes[0].set_title("Pooled OOF Calibration at 1,920 Steps")
    axes[0].legend()

    # Per-fold mean logit box/bar for A0_v2_1920 vs A4_x8_1920
    folds = np.arange(5)
    for m, offset, col in [("A0_v2", -0.15, "black"), ("A4_x8", 0.15, "tab:orange")]:
        cal = compute_calibration_stats(loaded[(m, 1920)][0]["oof_df"])
        axes[1].bar(folds + offset, [r["logit_mean"] for r in cal["per_fold"]], width=0.3, color=col, label=f"{m} s42", alpha=0.8)
    axes[1].axhline(0.0, color="gray", linestyle="--")
    axes[1].set_xticks(folds)
    axes[1].set_xticklabels([f"Fold {f}" for f in folds])
    axes[1].set_ylabel("Mean OOF Predicted Logit")
    axes[1].set_title("Cross-Fold Logit Offset (Why Mean Fold AUC > Pooled AUC)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_cross_fold_calibration.png", dpi=200)
    fig.savefig(fig_dir / "fig6_cross_fold_calibration.pdf")
    plt.close(fig)


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase8a"
    out_dir.mkdir(parents=True, exist_ok=True)
    trivial = json.loads((out_dir / "trivial_baselines.json").read_text())

    loaded: Dict[tuple, List[Dict[str, Any]]] = {}
    summary_rows = []
    cum_rows = []

    for m in METHODS:
        for b in BUDGETS:
            runs = [load_phase8a_seed_run(m, b, s) for s in SEEDS]
            loaded[(m, b)] = runs
            oof_aucs = [round(r["pooled_oof"]["roc_auc"], 4) for r in runs]
            fold_aucs = [round(r["mean_fold_auc"], 4) for r in runs]
            exp_f = 8.0 if "_x8" in m else 1.0
            cfg_label = f"{m}_b{b}"
            row = {
                "config": cfg_label,
                "method_cfg": m,
                "method": m.split("_")[0],
                "budget": b,
                "expansion_factor": exp_f,
                "eff_passes_mean": round(float(np.mean([r["eff_passes_mean"] for r in runs])), 3),
                "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 4),
                "seed_std_fold_roc_auc": round(float(np.std(fold_aucs, ddof=1)), 4),
                "pooled_oof_roc_auc": round(float(np.mean(oof_aucs)), 4),
                "seed_std_oof_roc_auc": round(float(np.std(oof_aucs, ddof=1)), 4),
                "per_seed_oof_aucs": oof_aucs,
                "per_seed_mean_fold_aucs": fold_aucs,
                "pr_auc_mean": round(float(np.mean([r["pooled_oof"]["pr_auc"] for r in runs])), 4),
                "pr_auc_std": round(float(np.std([r["pooled_oof"]["pr_auc"] for r in runs], ddof=1)), 4),
                "balanced_acc_mean": round(float(np.mean([r["pooled_oof"]["balanced_accuracy"] for r in runs])), 4),
                "balanced_acc_std": round(float(np.std([r["pooled_oof"]["balanced_accuracy"] for r in runs], ddof=1)), 4),
                "f1_mean": round(float(np.mean([r["pooled_oof"]["f1"] for r in runs])), 4),
                "f1_std": round(float(np.std([r["pooled_oof"]["f1"] for r in runs], ddof=1)), 4),
                "sensitivity_mean": round(float(np.mean([r["pooled_oof"]["sensitivity"] for r in runs])), 4),
                "sensitivity_std": round(float(np.std([r["pooled_oof"]["sensitivity"] for r in runs], ddof=1)), 4),
                "specificity_mean": round(float(np.mean([r["pooled_oof"]["specificity"] for r in runs])), 4),
                "specificity_std": round(float(np.std([r["pooled_oof"]["specificity"] for r in runs], ddof=1)), 4),
                "brier_mean": round(float(np.mean([r["pooled_oof"]["brier_score"] for r in runs])), 4),
                "brier_std": round(float(np.std([r["pooled_oof"]["brier_score"] for r in runs], ddof=1)), 4),
                "final_loss_mean": round(float(np.mean([r["final_loss_mean"] for r in runs])), 4),
                "train_5fold_sec_mean": round(float(np.mean([r["train_5fold_sec"] for r in runs])), 2),
                "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in runs])), 2),
            }
            summary_rows.append(row)
            # Add extended budgets + canonical A5_x8_b480 to cumulative summary
            if b > 480 or m == "A5_x8":
                cum_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "phase8a_summary.csv", index=False)
    update_cumulative_summary(cum_rows)

    # Prespecified direct contrasts
    contrast_pairs = [
        ("A0_v2_b960 vs A0_v2_b480", ("A0_v2", 960), ("A0_v2", 480)),
        ("A0_v2_b1920 vs A0_v2_b480", ("A0_v2", 1920), ("A0_v2", 480)),
        ("A4_x8_b960 vs A0_v2_b960", ("A4_x8", 960), ("A0_v2", 960)),
        ("A4_x8_b1920 vs A0_v2_b1920", ("A4_x8", 1920), ("A0_v2", 1920)),
        ("A5_x8_b480 vs A4_x8_b480", ("A5_x8", 480), ("A4_x8", 480)),
        ("A5_x8_b960 vs A4_x8_b960", ("A5_x8", 960), ("A4_x8", 960)),
        ("A5_x8_b1920 vs A4_x8_b1920", ("A5_x8", 1920), ("A4_x8", 1920)),
    ]
    contrasts = []
    for label, ck, rk in contrast_pairs:
        res = paired_patient_bootstrap(
            [r["oof_df"] for r in loaded[ck]],
            [r["oof_df"] for r in loaded[rk]],
            n_boot=5000,
            seed=2026,
        )
        res["comparison"] = label
        contrasts.append(res)
    for c, q in zip(contrasts, benjamini_hochberg([x["p_value_exploratory"] for x in contrasts])):
        c["p_bh_fdr"] = round(float(q), 4)

    # Augmentation-by-budget interactions: (M_1920 - M_480) - (A0_1920 - A0_480)
    interactions = []
    for m in [x for x in METHODS if x != "A0_v2"]:
        for b_hi in (960, 1920):
            res = paired_interaction_bootstrap(
                [r["oof_df"] for r in loaded[(m, b_hi)]],
                [r["oof_df"] for r in loaded[(m, 480)]],
                [r["oof_df"] for r in loaded[("A0_v2", b_hi)]],
                [r["oof_df"] for r in loaded[("A0_v2", 480)]],
                n_boot=5000,
                seed=2026,
            )
            res["comparison"] = f"({m}_{b_hi}-{m}_480)-(A0_{b_hi}-A0_480)"
            interactions.append(res)
    for c, q in zip(interactions, benjamini_hochberg([x["p_value_exploratory"] for x in interactions])):
        c["p_bh_fdr"] = round(float(q), 4)

    # Cross-fold calibration audit at 480 and 1920
    cal_audit = {}
    for m in ["A0_v2", "A4_x8", "A5_x8"]:
        for b in [480, 1920]:
            # Seed 42 representative + pooled 3-seed calibration
            pooled_oof_all = pd.concat([r["oof_df"] for r in loaded[(m, b)]], ignore_index=True)
            cal_audit[f"{m}_b{b}"] = compute_calibration_stats(pooled_oof_all)

    results = {
        "summary_rows": summary_rows,
        "direct_contrasts": contrasts,
        "interaction_contrasts": interactions,
        "calibration_audit": cal_audit,
    }
    (out_dir / "phase8a_analysis_results.json").write_text(json.dumps(results, indent=2))

    make_figures(summary_df, loaded, contrasts, interactions, trivial, out_dir / "figures")

    print("=== Phase 8A Summary (Pooled OOF ROC-AUC / Mean Fold / PR-AUC / Brier) ===")
    for r in summary_rows:
        print(
            f"{r['config']:18s} | passes={r['eff_passes_mean']:5.2f} | "
            f"OOF={r['pooled_oof_roc_auc']:.4f}±{r['seed_std_oof_roc_auc']:.4f} | "
            f"Fold={r['mean_fold_roc_auc']:.4f} | PR={r['pr_auc_mean']:.4f} | "
            f"Brier={r['brier_mean']:.4f} | Loss={r['final_loss_mean']:.4f}"
        )
    print("\n=== Direct Contrasts (BH-FDR) ===")
    for c in contrasts:
        print(c)
    print("\n=== Interaction Contrasts (BH-FDR) ===")
    for c in interactions:
        print(c)


if __name__ == "__main__":
    main()

