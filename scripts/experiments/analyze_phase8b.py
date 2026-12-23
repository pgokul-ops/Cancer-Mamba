#!/usr/bin/env python3
"""Phase 8B: Canonical A5 correction, generator quality audit, 3x3 factorial variability, paired bootstraps, and figures."""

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

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
from scripts.experiments.analyze_phase4 import benjamini_hochberg
from scripts.experiments.analyze_phase8_budget import load_phase8a_seed_run
from src.evaluation.metrics import compute_binary_classification_metrics


METHODS_GEN = ["A3_x8", "A4_x8", "A5_x8"]
REPLICATES = ["G0", "G1", "G2"]
SEEDS = [42, 100, 200]
BUDGETS = [480, 1920]


def load_5fold_dir(rdir: Path) -> Dict[str, Any]:
    per_fold = []
    pat_frames = []
    for f in range(5):
        fdir = rdir / f"fold_{f}"
        m = json.loads((fdir / "metrics.json").read_text())
        per_fold.append(m)
        pat_csv = fdir / "patient_predictions.csv"
        if not pat_csv.exists():
            pat_csv = fdir / "predictions_patient.csv"
        pdf = pd.read_csv(pat_csv)
        pdf["fold"] = f
        pat_frames.append(pdf)
    oof_df = pd.concat(pat_frames, ignore_index=True).sort_values("patient_id").reset_index(drop=True)
    pooled = compute_binary_classification_metrics(
        oof_df["true_label"].values, oof_df["predicted_prob"].values, threshold=0.5
    )
    fold_aucs = [float(x["patient_level"]["roc_auc"] if "patient_level" in x else x["summary"]["patient_level"]["roc_auc"]) for x in per_fold]
    return {
        "per_fold": per_fold,
        "oof_df": oof_df,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "fold_aucs": fold_aucs,
        "pooled_oof": pooled,
        "train_5fold_sec": float(sum(x.get("cumulative_train_duration_sec", x.get("train_duration_sec", x.get("summary", {}).get("train_duration_sec", 0.0))) for x in per_fold)),
        "peak_vram_mb": float(max(x.get("peak_vram_mb", x.get("summary", {}).get("peak_vram_mb", 0.0)) for x in per_fold)),
    }


def load_cell(rep: str, method: str, budget: int, seed: int) -> Dict[str, Any]:
    if rep == "G0":
        return load_phase8a_seed_run(method, budget, seed)
    rdir = REPO_ROOT / "runs" / "phase8b_matrix" / f"{rep}_{method}_b{budget}_s{seed}"
    return load_5fold_dir(rdir)


def summarize_canon_a5() -> Dict[str, Any]:
    """Summarize canonical A5_x2, A5_x4, A5_x8 at 480 steps and recompute A5 vs A4."""
    canon_rows = []
    canon_dfs: Dict[str, List[pd.DataFrame]] = {}
    a4_dfs: Dict[str, List[pd.DataFrame]] = {}

    for k in (2, 4, 8):
        runs = []
        for s in SEEDS:
            if k in (2, 4):
                runs.append(load_5fold_dir(REPO_ROOT / "runs" / "phase8b_canon_a5" / f"A5_x{k}_b480_s{s}"))
            else:
                runs.append(load_phase8a_seed_run("A5_x8", 480, s))
        canon_dfs[f"A5_x{k}"] = [r["oof_df"] for r in runs]
        a4_runs = [load_5fold_dir(REPO_ROOT / "runs" / "phase6_matrix" / f"A4_x{k}_s{s}") for s in SEEDS]
        a4_dfs[f"A4_x{k}"] = [r["oof_df"] for r in a4_runs]

        oof_aucs = [round(r["pooled_oof"]["roc_auc"], 4) for r in runs]
        fold_aucs = [round(r["mean_fold_auc"], 4) for r in runs]
        canon_rows.append({
            "config": f"A5_x{k}_canon_b480",
            "method": "A5",
            "expansion_factor": float(k),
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
            "train_5fold_sec_mean": round(float(np.mean([r["train_5fold_sec"] for r in runs])), 2),
            "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in runs])), 2),
        })

    a5_vs_a4 = []
    for k in (2, 4, 8):
        res = paired_patient_bootstrap(canon_dfs[f"A5_x{k}"], a4_dfs[f"A4_x{k}"], n_boot=5000, seed=2026)
        res["comparison"] = f"A5_x{k}_canon vs A4_x{k} (480)"
        a5_vs_a4.append(res)
    for r, q in zip(a5_vs_a4, benjamini_hochberg([x["p_value_exploratory"] for x in a5_vs_a4])):
        r["p_bh_fdr"] = round(float(q), 4)

    return {"rows": canon_rows, "a5_vs_a4": a5_vs_a4}


def summarize_generator_quality() -> pd.DataFrame:
    rows = []
    # G0
    g0_flow = json.loads((REPO_ROOT / "runs" / "phase7_flow" / "all_folds_flow_summary.json").read_text())["folds"]
    for f in range(5):
        vae_r = json.loads((REPO_ROOT / "runs" / "phase5_vae" / f"fold_{f}" / "vae_fold_report.json").read_text())
        diff_r = json.loads((REPO_ROOT / "runs" / "phase6_diffusion" / f"fold_{f}" / "diffusion_fold_report.json").read_text())
        fl_r = g0_flow[f]
        rows.append({
            "replicate": "G0", "fold": f,
            "vae_mae": vae_r["train_recon_eval"]["mae"],
            "vae_psnr": vae_r["train_recon_eval"]["psnr_db"],
            "vae_ssim": vae_r["train_recon_eval"]["ssim"],
            "vae_latent_std": vae_r["train_recon_eval"]["latent_std"],
            "vae_kl": vae_r["train_recon_eval"]["kl_per_element"],
            "a4_s2r_nn": diff_r["audit"].get("synth_to_real_nn_l1_mean", np.nan),
            "a4_near_dup": diff_r["audit"].get("near_duplicates_lt_1e-3", 0),
            "a5_s2r_nn": fl_r["audit"]["s2r_nn_mean"],
            "a5_s2s_nn": fl_r["audit"]["s2s_nn_mean"],
            "a5_near_dup": fl_r["audit"]["near_dup_rate"],
            "a5_class_sep": fl_r["audit"]["synth_class_sep"],
        })
    for rep in ("G1", "G2"):
        for f in range(5):
            r = json.loads((REPO_ROOT / "runs" / "phase8b_generators" / rep / f"fold_{f}" / "replicate_fold_report.json").read_text())
            rows.append({
                "replicate": rep, "fold": f,
                "vae_mae": r["vae_recon_eval"]["mae"],
                "vae_psnr": r["vae_recon_eval"]["psnr_db"],
                "vae_ssim": r["vae_recon_eval"]["ssim"],
                "vae_latent_std": r["vae_recon_eval"]["latent_std"],
                "vae_kl": r["vae_recon_eval"]["kl_per_element"],
                "a4_s2r_nn": r["a4_audit"]["s2r_nn_mean"],
                "a4_near_dup": r["a4_audit"]["near_dup_rate"],
                "a5_s2r_nn": r["a5_audit"]["s2r_nn_mean"],
                "a5_s2s_nn": r["a5_audit"]["s2s_nn_mean"],
                "a5_near_dup": r["a5_audit"]["near_dup_rate"],
                "a5_class_sep": r["a5_audit"]["synth_class_sep"],
            })
    return pd.DataFrame(rows)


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
    matrices: Dict[tuple, np.ndarray],
    qual_df: pd.DataFrame,
    factorial_rows: List[Dict[str, Any]],
    ref_summary: Dict[tuple, float],
    boots: List[Dict[str, Any]],
    canon_a5_boots: List[Dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": False})

    # Fig 1: 3x3 Generator-by-Classifier heatmaps
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    for row_i, b in enumerate(BUDGETS):
        for col_j, m in enumerate(METHODS_GEN):
            ax = axes[row_i, col_j]
            mat = matrices[(m, b)]
            im = ax.imshow(mat, cmap="RdYlGn", vmin=0.45, vmax=0.68)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8, color="black")
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["s42", "s100", "s200"])
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(["G0", "G1", "G2"])
            ax.set_title(f"{m} (b={b}) | mean={mat.mean():.3f}")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="Pooled OOF ROC-AUC")
    fig.suptitle("Phase 8B: Generator Replicate × Classifier Seed Pooled OOF ROC-AUC")
    fig.savefig(fig_dir / "fig1_gen_by_seed_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_gen_by_seed_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Replicate distributions & comparison with A0_v2, A0-R_x8, A1_x8
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, b in zip(axes, BUDGETS):
        x = np.arange(len(METHODS_GEN))
        means = [matrices[(m, b)].mean() for m in METHODS_GEN]
        stds = [matrices[(m, b)].std(ddof=1) for m in METHODS_GEN]
        ax.bar(x, means, yerr=stds, width=0.5, capsize=4, color=["tab:green", "tab:orange", "tab:red"], alpha=0.8)
        for idx, m in enumerate(METHODS_GEN):
            rep_means = matrices[(m, b)].mean(axis=1)
            ax.scatter([idx] * 3, rep_means, color="black", zorder=5, s=30, label="Rep means (G0,G1,G2)" if idx == 0 else None)
        for ref_m, col, ls in [("A0_v2", "black", ":"), ("A0-R_x8", "gray", "--"), ("A1_x8", "tab:blue", "-.")]:
            ax.axhline(ref_summary[(ref_m, b)], color=col, linestyle=ls, linewidth=1.6, label=f"{ref_m} ({ref_summary[(ref_m, b)]:.4f})")
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS_GEN)
        ax.set_ylabel("Pooled OOF ROC-AUC")
        ax.set_title(f"Generative Replicates vs Baselines (Budget={b})")
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_replicate_distributions.png", dpi=200)
    fig.savefig(fig_dir / "fig2_replicate_distributions.pdf")
    plt.close(fig)

    # Fig 3: Generator quality metric distributions across G0, G1, G2
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col, title in [
        (axes[0], "vae_ssim", "VAE Reconstruction SSIM"),
        (axes[1], "vae_psnr", "VAE Reconstruction PSNR (dB)"),
        (axes[2], "a5_s2r_nn", "A5 Synth-to-Real NN L2"),
    ]:
        data = [qual_df[qual_df["replicate"] == r][col].values for r in REPLICATES]
        ax.boxplot(data, labels=REPLICATES)
        ax.set_title(title)
    fig.suptitle("Generator Pipeline Quality Across Replicates (5 Folds Each)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_generator_quality_metrics.png", dpi=200)
    fig.savefig(fig_dir / "fig3_generator_quality_metrics.pdf")
    plt.close(fig)

    # Fig 4: Paired bootstrap forest plot
    all_b = canon_a5_boots + boots[:9]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    y_pos = np.arange(len(all_b))
    ax.axvline(0.0, color="black", linestyle="--")
    ax.errorbar(
        [c["obs_delta"] for c in all_b], y_pos,
        xerr=[[c["obs_delta"] - c["ci_95_low"] for c in all_b], [c["ci_95_high"] - c["obs_delta"] for c in all_b]],
        fmt="o", color="tab:blue", capsize=4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c["comparison"] for c in all_b], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Patient-Level Delta Pooled OOF ROC-AUC (95% CI)")
    ax.set_title("Phase 8B Paired Bootstrap Comparisons (9-Replicate Pooled)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_bootstrap_forest.png", dpi=200)
    fig.savefig(fig_dir / "fig4_bootstrap_forest.pdf")
    plt.close(fig)

    # Fig 5: 480 vs 1920 budget comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m, col in [("A3_x8", "tab:green"), ("A4_x8", "tab:orange"), ("A5_x8", "tab:red")]:
        y480 = [r["pooled_oof_roc_auc_mean"] for r in factorial_rows if r["method"] == m and r["budget"] == 480][0]
        y1920 = [r["pooled_oof_roc_auc_mean"] for r in factorial_rows if r["method"] == m and r["budget"] == 1920][0]
        ax.plot([480, 1920], [y480, y1920], marker="o", linewidth=2.0, color=col, label=f"{m} (9-rep mean)")
    for ref_m, col, ls in [("A0_v2", "black", ":"), ("A1_x8", "tab:blue", "-.")]:
        ax.plot([480, 1920], [ref_summary[(ref_m, 480)], ref_summary[(ref_m, 1920)]], marker="s", linestyle=ls, color=col, label=ref_m)
    ax.set_xticks([480, 1920])
    ax.set_xlabel("Optimizer Steps")
    ax.set_ylabel("Pooled OOF ROC-AUC")
    ax.set_title("480 vs 1,920 Steps (Averaged Across G0, G1, G2 & 3 Seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_compute_and_budget.png", dpi=200)
    fig.savefig(fig_dir / "fig5_compute_and_budget.pdf")
    plt.close(fig)


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase8b"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Canonical A5 correction
    canon_a5 = summarize_canon_a5()
    update_cumulative_summary(canon_a5["rows"])

    # 2. Generator quality audit
    qual_df = summarize_generator_quality()
    qual_df.to_csv(out_dir / "generator_quality_audit.csv", index=False)

    # 3. 3x3 Factorial matrices for A3_x8, A4_x8, A5_x8 at 480 & 1920
    matrices: Dict[tuple, np.ndarray] = {}
    cell_dfs: Dict[tuple, List[pd.DataFrame]] = {}
    factorial_rows = []
    cum_8b_rows = []

    for m in METHODS_GEN:
        for b in BUDGETS:
            mat = np.zeros((3, 3), dtype=float)
            all_runs = []
            for i, rep in enumerate(REPLICATES):
                for j, s in enumerate(SEEDS):
                    r = load_cell(rep, m, b, s)
                    mat[i, j] = r["pooled_oof"]["roc_auc"]
                    all_runs.append(r)
            matrices[(m, b)] = mat
            cell_dfs[(m, b)] = [r["oof_df"] for r in all_runs]

            rep_means = mat.mean(axis=1)
            seed_means = mat.mean(axis=0)
            row = {
                "method": m,
                "budget": b,
                "pooled_oof_roc_auc_mean": round(float(mat.mean()), 4),
                "total_std_9cells": round(float(mat.std(ddof=1)), 4),
                "gen_rep_std": round(float(rep_means.std(ddof=1)), 4),
                "cls_seed_std": round(float(seed_means.std(ddof=1)), 4),
                "min_cell": round(float(mat.min()), 4),
                "max_cell": round(float(mat.max()), 4),
                "mean_fold_roc_auc_mean": round(float(np.mean([r["mean_fold_auc"] for r in all_runs])), 4),
                "pr_auc_mean": round(float(np.mean([r["pooled_oof"]["pr_auc"] for r in all_runs])), 4),
                "balanced_acc_mean": round(float(np.mean([r["pooled_oof"]["balanced_accuracy"] for r in all_runs])), 4),
                "f1_mean": round(float(np.mean([r["pooled_oof"]["f1"] for r in all_runs])), 4),
                "sensitivity_mean": round(float(np.mean([r["pooled_oof"]["sensitivity"] for r in all_runs])), 4),
                "specificity_mean": round(float(np.mean([r["pooled_oof"]["specificity"] for r in all_runs])), 4),
                "brier_mean": round(float(np.mean([r["pooled_oof"]["brier_score"] for r in all_runs])), 4),
                "matrix_3x3": np.round(mat, 4).tolist(),
            }
            factorial_rows.append(row)
            cum_8b_rows.append({
                "config": f"{m}_G012_b{b}",
                "method": m.split("_")[0],
                "expansion_factor": 8.0,
                "mean_fold_roc_auc": row["mean_fold_roc_auc_mean"],
                "seed_std_fold_roc_auc": round(float(np.std([r["mean_fold_auc"] for r in all_runs], ddof=1)), 4),
                "pooled_oof_roc_auc": row["pooled_oof_roc_auc_mean"],
                "seed_std_oof_roc_auc": row["total_std_9cells"],
                "per_seed_oof_aucs": [round(float(x), 4) for x in rep_means],
                "per_seed_mean_fold_aucs": [],
                "pr_auc_mean": row["pr_auc_mean"],
                "balanced_acc_mean": row["balanced_acc_mean"],
                "f1_mean": row["f1_mean"],
                "sensitivity_mean": row["sensitivity_mean"],
                "specificity_mean": row["specificity_mean"],
                "brier_mean": row["brier_mean"],
                "train_5fold_sec_mean": round(float(np.mean([r["train_5fold_sec"] for r in all_runs])), 2),
                "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in all_runs])), 2),
            })

    update_cumulative_summary(cum_8b_rows)

    # 4. Paired bootstraps against A0_v2, A0-R_x8, A1_x8
    ref_dfs: Dict[tuple, List[pd.DataFrame]] = {}
    ref_summary: Dict[tuple, float] = {}
    for ref_m in ["A0_v2", "A0-R_x8", "A1_x8"]:
        for b in BUDGETS:
            rruns = [load_phase8a_seed_run(ref_m, b, s) for s in SEEDS]
            ref_dfs[(ref_m, b)] = [r["oof_df"] for r in rruns]
            ref_summary[(ref_m, b)] = round(float(np.mean([r["pooled_oof"]["roc_auc"] for r in rruns])), 4)

    boots = []
    for b in BUDGETS:
        for m in METHODS_GEN:
            for ref_m in ["A0_v2", "A0-R_x8", "A1_x8"]:
                res = paired_patient_bootstrap(cell_dfs[(m, b)], ref_dfs[(ref_m, b)], n_boot=5000, seed=2026)
                res["comparison"] = f"{m}_G012 vs {ref_m} (b={b})"
                boots.append(res)
    for r, q in zip(boots, benjamini_hochberg([x["p_value_exploratory"] for x in boots])):
        r["p_bh_fdr"] = round(float(q), 4)

    out_json = {
        "canon_a5": canon_a5,
        "factorial_summary": factorial_rows,
        "paired_bootstraps": boots,
    }
    (out_dir / "phase8b_analysis_results.json").write_text(json.dumps(out_json, indent=2))
    make_figures(matrices, qual_df, factorial_rows, ref_summary, boots, canon_a5["a5_vs_a4"], out_dir / "figures")

    print("=== Canonical A5 (480 steps) ===")
    for r in canon_a5["rows"]:
        print(r["config"], "OOF=", r["pooled_oof_roc_auc"], "±", r["seed_std_oof_roc_auc"], "Fold=", r["mean_fold_roc_auc"])
    print("\n=== Factorial 3x3 Summary ===")
    for r in factorial_rows:
        print(
            f"{r['method']} b={r['budget']:4d} | mean={r['pooled_oof_roc_auc_mean']:.4f} | "
            f"gen_std={r['gen_rep_std']:.4f} | cls_std={r['cls_seed_std']:.4f} | "
            f"range=[{r['min_cell']:.4f}, {r['max_cell']:.4f}]"
        )


if __name__ == "__main__":
    main()

