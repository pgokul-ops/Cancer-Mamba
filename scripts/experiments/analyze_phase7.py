#!/usr/bin/env python3
"""Phase 7: Statistical evaluation, paired bootstrap comparisons, cumulative summary update, and figures."""

from __future__ import annotations

import csv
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
from scripts.experiments.analyze_phase4 import benjamini_hochberg, load_run
from src.evaluation.metrics import compute_binary_classification_metrics


SEEDS = [42, 100, 200]


def get_seed_dirs(config: str) -> List[Path]:
    if config == "A0_v2":
        return [
            REPO_ROOT / "runs" / "phase4_mixup" / "A0_x1_s42_v2",
            REPO_ROOT / "runs" / "phase3_matrix" / "A0_x1_s100",
            REPO_ROOT / "runs" / "phase3_matrix" / "A0_x1_s200",
        ]
    if config.startswith("A0-R_") or config.startswith("A1_"):
        return [REPO_ROOT / "runs" / "phase3_matrix" / f"{config}_s{s}" for s in SEEDS]
    if config.startswith("A3"):
        return [REPO_ROOT / "runs" / "phase5_matrix" / f"{config}_s{s}" for s in SEEDS]
    if config.startswith("A4"):
        return [REPO_ROOT / "runs" / "phase6_matrix" / f"{config}_s{s}" for s in SEEDS]
    if config.startswith("A5"):
        return [REPO_ROOT / "runs" / "phase7_matrix" / f"{config}_s{s}" for s in SEEDS]
    raise ValueError(f"Unknown config: {config}")


def load_any_run(rdir: Path) -> Dict[str, Any]:
    if (rdir / "summary.json").exists() and (rdir / "oof_predictions_patient.csv").exists():
        return load_run(rdir)
    per_fold = []
    pat_frames = []
    for f in range(5):
        fdir = rdir / f"fold_{f}"
        with open(fdir / "metrics.json") as fp:
            per_fold.append(json.load(fp))
        pat_frames.append(pd.read_csv(fdir / "patient_predictions.csv"))
    oof_df = pd.concat(pat_frames, ignore_index=True).sort_values("patient_id").reset_index(drop=True)
    oof_df.to_csv(rdir / "oof_predictions_patient.csv", index=False)
    # Pooled OOF ROC-AUC using patient-level mean logits -> sigmoid prob (already in predicted_prob)
    pooled_oof = compute_binary_classification_metrics(
        oof_df["true_label"].values, oof_df["predicted_prob"].values, threshold=0.5
    )
    fold_aucs = [float(f["patient_level"]["roc_auc"]) for f in per_fold]
    summary = {"per_fold": per_fold, "oof_patient_level": pooled_oof}
    with open(rdir / "summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    return {
        "summary": summary,
        "oof_df": oof_df,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "pooled_oof": pooled_oof,
        "train_sec_total": float(sum(f["train_duration_sec"] for f in per_fold)),
        "peak_vram_mb": float(max(f["peak_vram_mb"] for f in per_fold)),
    }


def summarize_config(config: str) -> Dict[str, Any]:
    runs = [load_any_run(d) for d in get_seed_dirs(config)]
    pat_dfs = [r["oof_df"] for r in runs]
    summary = {
        "config": config,
        "method": config.split("_")[0],
        "expansion_factor": float(config.split("_x")[1]) if "_x" in config else 1.0,
        "mean_fold_roc_auc": round(float(np.mean([r["mean_fold_auc"] for r in runs])), 4),
        "seed_std_fold_roc_auc": round(float(np.std([r["mean_fold_auc"] for r in runs], ddof=1)), 4),
        "pooled_oof_roc_auc": round(float(np.mean([r["pooled_oof"]["roc_auc"] for r in runs])), 4),
        "seed_std_oof_roc_auc": round(float(np.std([r["pooled_oof"]["roc_auc"] for r in runs], ddof=1)), 4),
        "per_seed_oof_aucs": [round(float(r["pooled_oof"]["roc_auc"]), 4) for r in runs],
        "per_seed_mean_fold_aucs": [round(float(r["mean_fold_auc"]), 4) for r in runs],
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
        "train_5fold_sec_mean": round(float(np.mean([r["train_sec_total"] for r in runs])), 2),
        "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in runs])), 2),
    }
    return {"summary": summary, "pat_dfs": pat_dfs}


def update_cumulative_summary(new_summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    csv_path = REPO_ROOT / "runs" / "cumulative_summary.csv"
    json_path = REPO_ROOT / "runs" / "cumulative_summary.json"
    df = pd.read_csv(csv_path)
    df = df[~df["config"].isin([s["config"] for s in new_summaries])].copy()
    for s in new_summaries:
        row = {col: s.get(col, np.nan) for col in df.columns}
        row["per_seed_oof_aucs"] = json.dumps(s["per_seed_oof_aucs"])
        row["per_seed_mean_fold_aucs"] = json.dumps(s["per_seed_mean_fold_aucs"])
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(csv_path, index=False)
    records = df.where(pd.notnull(df), None).to_dict(orient="records")
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2)
    return df


def make_figures(
    cum_df: pd.DataFrame,
    primary_boots: List[Dict[str, Any]],
    vs_a0_boots: List[Dict[str, Any]],
    pat_dfs_map: Dict[str, List[pd.DataFrame]],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: ROC-AUC vs expansion factor for offline methods
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    a0_row = cum_df[cum_df["config"] == "A0_v2"].iloc[0]
    methods = [
        ("A0-R", ["A0-R_x2", "A0-R_x4", "A0-R_x8"], "gray", "--", "o"),
        ("A1", ["A1_x2", "A1_x4", "A1_x8"], "tab:blue", "-", "s"),
        ("A3", ["A3_x2", "A3_x4", "A3_x8"], "tab:green", "-", "^"),
        ("A4 (Diff)", ["A4_x2", "A4_x4", "A4_x8"], "tab:orange", "-", "D"),
        ("A5 (Flow)", ["A5_x2", "A5_x4", "A5_x8"], "tab:red", "-", "P"),
    ]
    for ax, metric, title in [
        (axes[0], "pooled_oof_roc_auc", "Pooled OOF ROC-AUC vs Expansion"),
        (axes[1], "mean_fold_roc_auc", "Mean Fold ROC-AUC vs Expansion"),
    ]:
        ax.axhline(float(a0_row[metric]), color="black", linestyle=":", linewidth=1.5, label=f"A0_v2 ({a0_row[metric]:.4f})")
        for label, cfgs, col, ls, mk in methods:
            sub = cum_df.set_index("config").loc[cfgs]
            xs = [2, 4, 8]
            ys = sub[metric].astype(float).tolist()
            ax.plot(xs, ys, marker=mk, color=col, linestyle=ls, linewidth=1.8, label=label)
        ax.set_xticks([2, 4, 8])
        ax.set_xticklabels(["2x", "4x", "8x"])
        ax.set_xlabel("Dataset Expansion Factor")
        ax.set_ylabel("ROC-AUC (3-seed mean)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_auc_vs_expansion.png", dpi=200)
    fig.savefig(fig_dir / "fig1_auc_vs_expansion.pdf")
    plt.close(fig)

    # Fig 2: A4 vs A5 matched comparison
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    exps = ["x2", "x4", "x8"]
    x = np.arange(len(exps))
    w = 0.35
    for ax, (m_col, std_col, title) in zip(
        axes,
        [
            ("pooled_oof_roc_auc", "seed_std_oof_roc_auc", "Pooled OOF ROC-AUC"),
            ("pr_auc_mean", "pr_auc_std", "PR-AUC"),
            ("balanced_acc_mean", "balanced_acc_std", "Balanced Accuracy"),
            ("brier_mean", "brier_std", "Brier Score (lower=better)"),
        ],
    ):
        a4_vals = [float(cum_df[cum_df["config"] == f"A4_{e}"][m_col].iloc[0]) for e in exps]
        a5_vals = [float(cum_df[cum_df["config"] == f"A5_{e}"][m_col].iloc[0]) for e in exps]
        ax.bar(x - w / 2, a4_vals, w, label="A4 Diffusion", color="tab:orange", alpha=0.85)
        ax.bar(x + w / 2, a5_vals, w, label="A5 Rectified Flow", color="tab:red", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(["2x", "4x", "8x"])
        ax.set_title(title)
        if m_col == "pooled_oof_roc_auc":
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_diffusion_vs_flow_metrics.png", dpi=200)
    fig.savefig(fig_dir / "fig2_diffusion_vs_flow_metrics.pdf")
    plt.close(fig)

    # Fig 3: Sampling efficiency vs NFE from pilot_report.json
    pilot_path = REPO_ROOT / "runs" / "phase7_flow" / "pilot" / "pilot_report.json"
    with open(pilot_path) as f:
        pilot = json.load(f)
    sb = pd.DataFrame(pilot["sampling_benchmark"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for smp, col, mk in [("A4_DDIM", "tab:orange", "D"), ("A5_Euler", "tab:red", "P"), ("A5_Heun", "tab:purple", "^")]:
        sub = sb[sb["sampler"] == smp].sort_values("nfe")
        axes[0].plot(sub["nfe"], sub["latent_sec_per_vol"] * 1000.0, marker=mk, color=col, label=smp)
        axes[1].plot(sub["nfe"], sub["samples_per_sec"], marker=mk, color=col, label=smp)
    axes[0].set_xlabel("Network Function Evaluations (NFE)")
    axes[0].set_ylabel("Latent Sampling Time (ms / vol)")
    axes[0].set_title("Latent Sampling Latency vs NFE (Tesla T4)")
    axes[0].legend()
    axes[1].set_xlabel("Network Function Evaluations (NFE)")
    axes[1].set_ylabel("End-to-End Throughput (vols / sec, incl. VAE)")
    axes[1].set_title("End-to-End Generation Throughput vs NFE")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_sampling_efficiency.png", dpi=200)
    fig.savefig(fig_dir / "fig3_sampling_efficiency.pdf")
    plt.close(fig)

    # Fig 4: Paired bootstrap effect sizes with 95% CIs
    all_boots = primary_boots + vs_a0_boots
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    labels_b = [b["comparison"] for b in all_boots]
    deltas = [b["obs_delta"] for b in all_boots]
    err_lo = [b["obs_delta"] - b["ci_95_low"] for b in all_boots]
    err_hi = [b["ci_95_high"] - b["obs_delta"] for b in all_boots]
    y_pos = np.arange(len(all_boots))
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax.errorbar(deltas, y_pos, xerr=[err_lo, err_hi], fmt="o", color="tab:red", capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Patient-Level Delta Pooled OOF ROC-AUC (95% Bootstrap CI, B=5,000)")
    ax.set_title("Phase 7 Paired Bootstrap Comparisons")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_paired_bootstrap_forest.png", dpi=200)
    fig.savefig(fig_dir / "fig4_paired_bootstrap_forest.pdf")
    plt.close(fig)

    # Fig 5: Calibration + 5-fold generator convergence
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for cfg, col in [("A0_v2", "black"), ("A4_x8", "tab:orange"), ("A5_x8", "tab:red")]:
        y_true = np.concatenate([df["true_label"].values for df in pat_dfs_map[cfg]])
        y_prob = np.concatenate([df["predicted_prob"].values for df in pat_dfs_map[cfg]])
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=5, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker="o", color=col, label=cfg)
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Fraction of Positives")
    axes[0].set_title("Pooled OOF Calibration (3 seeds)")
    axes[0].legend()

    for f in range(5):
        hist_path = REPO_ROOT / "runs" / "phase7_flow" / f"fold_{f}" / f"flow_history_fold_{f}.json"
        if hist_path.exists():
            with open(hist_path) as fp:
                h = json.load(fp)
            axes[1].plot([r["step"] for r in h], [r["train_loss"] for r in h], alpha=0.8, label=f"Fold {f}")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Flow-Matching Velocity MSE")
    axes[1].set_title("RectifiedFlow3D Training Convergence (5 Folds)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_calibration_and_convergence.png", dpi=200)
    fig.savefig(fig_dir / "fig5_calibration_and_convergence.pdf")
    plt.close(fig)

    # Fig 6: 5-fold quality & memorization audit
    with open(REPO_ROOT / "runs" / "phase7_flow" / "all_folds_flow_summary.json") as fp:
        flow_sum = json.load(fp)
    audits = [r["audit"] for r in flow_sum["folds"]]
    folds_x = np.arange(len(audits))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(folds_x, [a["r2r_nn_mean"] for a in audits], marker="o", label="Real-to-Real NN", color="black")
    axes[0].plot(folds_x, [a["s2r_nn_mean"] for a in audits], marker="s", label="Synth-to-Real NN", color="tab:red")
    axes[0].plot(folds_x, [a["s2s_nn_mean"] for a in audits], marker="^", label="Synth-to-Synth NN", color="tab:blue")
    axes[0].set_xticks(folds_x)
    axes[0].set_xticklabels([f"Fold {i}" for i in folds_x])
    axes[0].set_ylabel("Mean L2 Distance (Normalized Latent)")
    axes[0].set_title("Nearest-Neighbor Distances Across Folds")
    axes[0].legend(fontsize=8)

    w = 0.35
    axes[1].bar(folds_x - w / 2, [a["real_class_sep"] for a in audits], w, label="Real Class Sep", color="gray")
    axes[1].bar(folds_x + w / 2, [a["synth_class_sep"] for a in audits], w, label="A5 Synth Class Sep", color="tab:red")
    axes[1].set_xticks(folds_x)
    axes[1].set_xticklabels([f"Fold {i}" for i in folds_x])
    axes[1].set_ylabel("L2 Distance Between Class-0 & Class-1 Centroids")
    axes[1].set_title("Latent Class Separation Across Folds")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_quality_memorization_audit.png", dpi=200)
    fig.savefig(fig_dir / "fig6_quality_memorization_audit.pdf")
    plt.close(fig)


def main() -> None:
    configs_needed = [
        "A0_v2",
        "A0-R_x2", "A0-R_x4", "A0-R_x8",
        "A1_x2", "A1_x4", "A1_x8",
        "A3_x2", "A3_x4", "A3_x8",
        "A4_x2", "A4_x4", "A4_x8",
        "A5_x2", "A5_x4", "A5_x8",
    ]
    loaded = {c: summarize_config(c) for c in configs_needed}
    a5_summaries = [loaded[c]["summary"] for c in ["A5_x2", "A5_x4", "A5_x8"]]
    cum_df = update_cumulative_summary(a5_summaries)

    # Primary comparisons: A5 vs A4 at matched expansion
    primary_pairs = [("A5_x2", "A4_x2"), ("A5_x4", "A4_x4"), ("A5_x8", "A4_x8")]
    primary_boots = []
    for cand, ref in primary_pairs:
        res = paired_patient_bootstrap(loaded[cand]["pat_dfs"], loaded[ref]["pat_dfs"], n_boot=5000, seed=2026)
        res["comparison"] = f"{cand} vs {ref}"
        primary_boots.append(res)
    adj_p = benjamini_hochberg([b["p_value_exploratory"] for b in primary_boots])
    for b, q in zip(primary_boots, adj_p):
        b["p_bh_fdr"] = round(float(q), 4)

    # Secondary comparisons: A5 vs A0_v2, A0-R, A1, A3
    sec_pairs = [
        ("A5_x2", "A0_v2"), ("A5_x4", "A0_v2"), ("A5_x8", "A0_v2"),
        ("A5_x2", "A0-R_x2"), ("A5_x4", "A0-R_x4"), ("A5_x8", "A0-R_x8"),
        ("A5_x2", "A1_x2"), ("A5_x4", "A1_x4"), ("A5_x8", "A1_x8"),
        ("A5_x2", "A3_x2"), ("A5_x4", "A3_x4"), ("A5_x8", "A3_x8"),
    ]
    sec_boots = []
    for cand, ref in sec_pairs:
        res = paired_patient_bootstrap(loaded[cand]["pat_dfs"], loaded[ref]["pat_dfs"], n_boot=5000, seed=2026)
        res["comparison"] = f"{cand} vs {ref}"
        sec_boots.append(res)
    adj_sec = benjamini_hochberg([b["p_value_exploratory"] for b in sec_boots])
    for b, q in zip(sec_boots, adj_sec):
        b["p_bh_fdr"] = round(float(q), 4)

    out_json = REPO_ROOT / "runs" / "phase7_flow" / "phase7_analysis_results.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "a5_summaries": a5_summaries,
                "primary_comparisons": primary_boots,
                "secondary_comparisons": sec_boots,
            },
            f,
            indent=2,
        )

    make_figures(
        cum_df=cum_df,
        primary_boots=primary_boots,
        vs_a0_boots=sec_boots[:3],
        pat_dfs_map={c: loaded[c]["pat_dfs"] for c in ["A0_v2", "A4_x8", "A5_x8"]},
        fig_dir=REPO_ROOT / "runs" / "phase7_flow" / "figures",
    )
    print("=== A5 Summaries ===")
    for s in a5_summaries:
        print(s)
    print("\n=== Primary Comparisons (A5 vs A4, BH-FDR) ===")
    for b in primary_boots:
        print(b)
    print("\n=== Secondary Comparisons (first 6) ===")
    for b in sec_boots[:6]:
        print(b)


if __name__ == "__main__":
    main()
