#!/usr/bin/env python3
"""
scripts/experiments/analyze_phase5.py

Phase 5 statistical evaluation (5,000-replicate paired patient-level bootstrap + BH FDR),
cumulative OV-Augment summary update (A0, A0_v2, A0-R, A1, A2, A3-R, A3), and PNG/PDF figures.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
from scripts.experiments.analyze_phase4 import benjamini_hochberg, load_run

SEEDS = [42, 100, 200]


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p5_dir = REPO_ROOT / "runs" / "phase5_matrix"
    vae_dir = REPO_ROOT / "runs" / "phase5_vae"
    fig_dir = vae_dir / "figures"

    run_map = {
        "A3-R_x2": [p5_dir / f"A3-R_x2_s{s}" for s in SEEDS],
        "A3_x2": [p5_dir / f"A3_x2_s{s}" for s in SEEDS],
        "A3_x4": [p5_dir / f"A3_x4_s{s}" for s in SEEDS],
        "A3_x8": [p5_dir / f"A3_x8_s{s}" for s in SEEDS],
        "A0_v2": [
            REPO_ROOT / "runs/phase4_mixup/A0_x1_s42_v2",
            REPO_ROOT / "runs/phase3_matrix/A0_x1_s100",
            REPO_ROOT / "runs/phase3_matrix/A0_x1_s200",
        ],
        "A0-R_x2": [REPO_ROOT / f"runs/phase3_matrix/A0-R_x2_s{s}" for s in SEEDS],
        "A0-R_x4": [REPO_ROOT / f"runs/phase3_matrix/A0-R_x4_s{s}" for s in SEEDS],
        "A0-R_x8": [REPO_ROOT / f"runs/phase3_matrix/A0-R_x8_s{s}" for s in SEEDS],
        "A1_x2": [REPO_ROOT / f"runs/phase3_matrix/A1_x2_s{s}" for s in SEEDS],
        "A1_x4": [REPO_ROOT / f"runs/phase3_matrix/A1_x4_s{s}" for s in SEEDS],
        "A1_x8": [REPO_ROOT / f"runs/phase3_matrix/A1_x8_s{s}" for s in SEEDS],
        "A2_alpha02": [REPO_ROOT / f"runs/phase4_mixup/A2_alpha02_s{s}" for s in SEEDS],
    }
    loaded = {k: [load_run(p) for p in paths] for k, paths in run_map.items()}

    rows = []
    for key in ["A3-R_x2", "A3_x2", "A3_x4", "A3_x8"]:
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
        })

    df_p5 = pd.DataFrame(rows)
    df_p5.to_csv(vae_dir / "phase5_summary.csv", index=False)

    # Paired patient-level bootstrap (B=5000)
    a0_dfs = [r["oof_df"] for r in loaded["A0_v2"]]
    a3r_dfs = [r["oof_df"] for r in loaded["A3-R_x2"]]
    a2_dfs = [r["oof_df"] for r in loaded["A2_alpha02"]]

    boot_primary = {}
    for key in ["A3-R_x2", "A3_x2", "A3_x4", "A3_x8"]:
        c_dfs = [r["oof_df"] for r in loaded[key]]
        boot_primary[f"{key}_vs_A0_v2"] = paired_patient_bootstrap(c_dfs, a0_dfs, n_boot=5000)

    p_vals = [boot_primary[k]["p_value_exploratory"] for k in boot_primary]
    for k, qv in zip(boot_primary.keys(), benjamini_hochberg(p_vals)):
        boot_primary[k]["q_value_bh_fdr"] = qv

    boot_controls = {}
    for exp in [2, 4, 8]:
        c_dfs = [r["oof_df"] for r in loaded[f"A3_x{exp}"]]
        boot_controls[f"A3_x{exp}_vs_A3-R_x2"] = paired_patient_bootstrap(c_dfs, a3r_dfs, n_boot=5000)
        boot_controls[f"A3_x{exp}_vs_A0-R_x{exp}"] = paired_patient_bootstrap(c_dfs, [r["oof_df"] for r in loaded[f"A0-R_x{exp}"]], n_boot=5000)
        boot_controls[f"A3_x{exp}_vs_A1_x{exp}"] = paired_patient_bootstrap(c_dfs, [r["oof_df"] for r in loaded[f"A1_x{exp}"]], n_boot=5000)
        boot_controls[f"A3_x{exp}_vs_A2_alpha02"] = paired_patient_bootstrap(c_dfs, a2_dfs, n_boot=5000)

    (vae_dir / "phase5_bootstrap.json").write_text(json.dumps({"primary_vs_A0_v2": boot_primary, "controls": boot_controls}, indent=2))

    # Update cumulative summary
    p3_df = pd.read_csv(REPO_ROOT / "runs/phase3_analysis/phase3_summary.csv")
    p4_df = pd.read_csv(REPO_ROOT / "runs/phase4_mixup/phase4_summary.csv")
    cum_df = pd.concat([p3_df, p4_df, df_p5], ignore_index=True, sort=False)
    cum_df.to_csv(REPO_ROOT / "runs/cumulative_summary.csv", index=False)

    # Figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    exps = [2, 4, 8]

    # 1. A3 ROC-AUC vs expansion factor
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, col, scol, title in [
        (ax1, "mean_fold_roc_auc", "seed_std_fold_roc_auc", "Mean Fold Patient ROC-AUC"),
        (ax2, "pooled_oof_roc_auc", "seed_std_oof_roc_auc", "Pooled OOF Patient ROC-AUC (N=72)"),
    ]:
        a3_y = [float(df_p5[df_p5["config"] == f"A3_x{e}"].iloc[0][col]) for e in exps]
        a3_e = [float(df_p5[df_p5["config"] == f"A3_x{e}"].iloc[0][scol]) for e in exps]
        a3r_v = float(df_p5[df_p5["config"] == "A3-R_x2"].iloc[0][col])
        a0_v = float(p4_df[p4_df["config"] == "A0_v2"].iloc[0][col])
        a2_v = float(p4_df[p4_df["config"] == "A2_alpha02"].iloc[0][col])
        ax.errorbar(exps, a3_y, yerr=a3_e, marker="o", capsize=4, linewidth=2.0, label="A3 (VAE Latent Interp)")
        ax.axhline(a3r_v, color="#ff7f0e", linestyle="-.", label=f"A3-R 2x ({a3r_v:.3f})")
        ax.axhline(a0_v, color="black", linestyle="--", label=f"A0_v2 ({a0_v:.3f})")
        ax.axhline(a2_v, color="#9467bd", linestyle=":", label=f"A2_alpha02 ({a2_v:.3f})")
        ax.set_xticks(exps); ax.set_xticklabels([f"{e}x" for e in exps])
        ax.set_xlabel("Dataset Expansion Factor"); ax.set_title(title)
        ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)
    ax1.set_ylabel("ROC-AUC (Mean +/- Seed SD)")
    _save_fig(fig, fig_dir, "a3_roc_auc_vs_expansion")

    # 2. Per-channel latent variance across 5 folds
    fold_sum = json.loads((vae_dir / "all_folds_vae_summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for f in fold_sum:
        ax.plot(range(8), f["train_recon_eval"]["per_channel_variance"], marker="o", label=f"Fold {f['fold']}")
    ax.set_xlabel("Latent Channel Index"); ax.set_ylabel("Posterior Mean Variance")
    ax.set_title("SpatialVAE3D (C=8) Per-Channel Latent Variance Across Folds")
    ax.legend(frameon=False, ncol=5); ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "vae_all_folds_latent_var")

    # 3. Cumulative OV-Augment comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    cx = np.arange(len(cum_df))
    ax.bar(cx, cum_df["pooled_oof_roc_auc"], yerr=cum_df["seed_std_oof_roc_auc"], capsize=3)
    ax.axhline(0.5, color="gray", linestyle=":")
    ax.set_xticks(cx); ax.set_xticklabels(cum_df["config"], rotation=30, ha="right")
    ax.set_ylim(0.4, 0.65); ax.set_ylabel("Pooled OOF ROC-AUC (Mean +/- Seed SD)")
    ax.set_title("Cumulative OV-Augment Comparison: A0, A0-R, A1, A2, A3-R, and A3")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "cumulative_ov_augment")

    print(df_p5[["config", "mean_fold_roc_auc", "seed_std_fold_roc_auc", "pooled_oof_roc_auc", "seed_std_oof_roc_auc", "pr_auc_mean", "brier_mean", "train_5fold_sec_mean"]].to_string(index=False))
    print("\n=== Primary Bootstrap (vs A0_v2) ===")
    print(json.dumps(boot_primary, indent=2))
    print("\n=== Control Bootstrap ===")
    print(json.dumps(boot_controls, indent=2))


if __name__ == "__main__":
    main()

