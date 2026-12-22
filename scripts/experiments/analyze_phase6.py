#!/usr/bin/env python3
"""
scripts/experiments/analyze_phase6.py

Phase 6 statistical evaluation (5,000-replicate paired patient-level bootstrap + BH FDR),
cumulative OV-Augment summary update (A0 through A4), and PNG/PDF figures.
"""

import json
from pathlib import Path
import sys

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
    p6_dir = REPO_ROOT / "runs" / "phase6_matrix"
    diff_dir = REPO_ROOT / "runs" / "phase6_diffusion"
    fig_dir = diff_dir / "figures"

    run_map = {
        "A4_x2": [p6_dir / f"A4_x2_s{s}" for s in SEEDS],
        "A4_x4": [p6_dir / f"A4_x4_s{s}" for s in SEEDS],
        "A4_x8": [p6_dir / f"A4_x8_s{s}" for s in SEEDS],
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
        "A3_x2": [REPO_ROOT / f"runs/phase5_matrix/A3_x2_s{s}" for s in SEEDS],
        "A3_x4": [REPO_ROOT / f"runs/phase5_matrix/A3_x4_s{s}" for s in SEEDS],
        "A3_x8": [REPO_ROOT / f"runs/phase5_matrix/A3_x8_s{s}" for s in SEEDS],
    }
    loaded = {k: [load_run(p) for p in paths] for k, paths in run_map.items()}

    rows = []
    for key in ["A4_x2", "A4_x4", "A4_x8"]:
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

    df_p6 = pd.DataFrame(rows)
    df_p6.to_csv(diff_dir / "phase6_summary.csv", index=False)

    # Paired patient-level bootstrap (B=5000)
    a0_dfs = [r["oof_df"] for r in loaded["A0_v2"]]
    boot_primary = {}
    for exp in (2, 4, 8):
        c_dfs = [r["oof_df"] for r in loaded[f"A4_x{exp}"]]
        boot_primary[f"A4_x{exp}_vs_A0_v2"] = paired_patient_bootstrap(c_dfs, a0_dfs, n_boot=5000)

    p_vals = [boot_primary[k]["p_value_exploratory"] for k in boot_primary]
    for k, qv in zip(boot_primary.keys(), benjamini_hochberg(p_vals)):
        boot_primary[k]["q_value_bh_fdr"] = qv

    boot_controls = {}
    for exp in (2, 4, 8):
        c_dfs = [r["oof_df"] for r in loaded[f"A4_x{exp}"]]
        for ref_m in ("A0-R", "A1", "A3"):
            r_dfs = [r["oof_df"] for r in loaded[f"{ref_m}_x{exp}"]]
            boot_controls[f"A4_x{exp}_vs_{ref_m}_x{exp}"] = paired_patient_bootstrap(c_dfs, r_dfs, n_boot=5000)

    (diff_dir / "phase6_bootstrap.json").write_text(json.dumps({"primary_vs_A0_v2": boot_primary, "controls": boot_controls}, indent=2))

    # Update cumulative summary
    p3_df = pd.read_csv(REPO_ROOT / "runs/phase3_analysis/phase3_summary.csv")
    p4_df = pd.read_csv(REPO_ROOT / "runs/phase4_mixup/phase4_summary.csv")
    p5_df = pd.read_csv(REPO_ROOT / "runs/phase5_vae/phase5_summary.csv")
    cum_df = pd.concat([p3_df, p4_df, p5_df, df_p6], ignore_index=True, sort=False)
    cum_df.to_csv(REPO_ROOT / "runs/cumulative_summary.csv", index=False)

    cum_json = json.loads((REPO_ROOT / "runs/cumulative_summary.json").read_text())
    cum_json["phase5_summary"] = p5_df.to_dict(orient="records")
    cum_json["phase6_summary"] = rows
    cum_json["phase6_bootstrap"] = {"primary_vs_A0_v2": boot_primary, "controls": boot_controls}
    (REPO_ROOT / "runs/cumulative_summary.json").write_text(json.dumps(cum_json, indent=2))

    # Figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    exps = [2, 4, 8]
    a0_v = float(p4_df[p4_df["config"] == "A0_v2"].iloc[0]["pooled_oof_roc_auc"])

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for label, df_src, pat in [
        ("A0-R (Replication)", p3_df, "A0-R_x"),
        ("A1 (Conventional 3D)", p3_df, "A1_x"),
        ("A3 (VAE Interp)", p5_df, "A3_x"),
        ("A4 (Latent Diffusion)", df_p6, "A4_x"),
    ]:
        ys = [float(df_src[df_src["config"] == f"{pat}{e}"].iloc[0]["pooled_oof_roc_auc"]) for e in exps]
        es = [float(df_src[df_src["config"] == f"{pat}{e}"].iloc[0]["seed_std_oof_roc_auc"]) for e in exps]
        ax.errorbar(exps, ys, yerr=es, marker="o", capsize=4, linewidth=1.8, label=label)
    ax.axhline(a0_v, color="black", linestyle="--", label=f"A0_v2 ({a0_v:.3f})")
    ax.axhline(0.5, color="gray", linestyle=":", label="Chance (0.500)")
    ax.set_xticks(exps); ax.set_xticklabels([f"{e}x" for e in exps])
    ax.set_xlabel("Dataset Expansion Factor"); ax.set_ylabel("Pooled OOF ROC-AUC (Mean +/- Seed SD)")
    ax.set_title("A4 Latent Diffusion vs A0-R, A1, and A3 (3 Seeds, N=72)")
    ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "a4_roc_auc_vs_expansion")

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    cx = np.arange(len(cum_df))
    ax.bar(cx, cum_df["pooled_oof_roc_auc"], yerr=cum_df["seed_std_oof_roc_auc"], capsize=3)
    ax.axhline(0.5, color="gray", linestyle=":")
    ax.set_xticks(cx); ax.set_xticklabels(cum_df["config"], rotation=35, ha="right")
    ax.set_ylim(0.4, 0.65); ax.set_ylabel("Pooled OOF ROC-AUC (Mean +/- Seed SD)")
    ax.set_title("Cumulative OV-Augment Comparison: A0 through A4")
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "cumulative_ov_augment_p6")

    print(df_p6[["config", "mean_fold_roc_auc", "seed_std_fold_roc_auc", "pooled_oof_roc_auc", "seed_std_oof_roc_auc", "pr_auc_mean", "brier_mean", "train_5fold_sec_mean"]].to_string(index=False))
    print("\n=== Primary Bootstrap (vs A0_v2) ===")
    print(json.dumps(boot_primary, indent=2))
    print("\n=== Control Bootstrap ===")
    print(json.dumps(boot_controls, indent=2))


if __name__ == "__main__":
    main()

