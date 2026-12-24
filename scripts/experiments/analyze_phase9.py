#!/usr/bin/env python3
"""Phase 9: Analyze 20-seed stability, train-vs-eval gap, 99-permutation null, and penultimate embeddings."""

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
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase9_gpu_diagnostics import SEEDS_20


CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")


def analyze_20seed_stability(phase9_dir: Path) -> Dict[str, Any]:
    stab_dir = phase9_dir / "stability_20seed"
    rows = []
    for seed in SEEDS_20:
        for b in ["480", "960", "1920"]:
            oof_probs, oof_lbls = [], []
            tr_aucs, va_aucs, tr_losses, va_briers = [], [], [], []
            for f in range(5):
                rec = json.loads((stab_dir / f"s{seed}_f{f}.json").read_text())
                bd = rec["budgets"][b]
                tr_aucs.append(bd["train_patient_level"]["roc_auc"])
                va_aucs.append(bd["val_patient_level"]["roc_auc"])
                va_briers.append(bd["val_patient_level"]["brier_score"])
                tr_losses.append(bd["final_train_loss"])
                for p in bd["val_patient_table"]:
                    oof_probs.append(p["predicted_prob"])
                    oof_lbls.append(p["true_label"])
            rows.append({
                "seed": seed,
                "budget": int(b),
                "pooled_oof_auc": float(roc_auc_score(oof_lbls, oof_probs)),
                "mean_fold_auc": float(np.mean(va_aucs)),
                "train_auc_mean": float(np.mean(tr_aucs)),
                "train_loss_mean": float(np.mean(tr_losses)),
                "val_brier_mean": float(np.mean(va_briers)),
                "fold_aucs": va_aucs,
            })

    df = pd.DataFrame(rows)
    summary = {}
    per_fold_summary = {}
    for b in [480, 960, 1920]:
        sub = df[df["budget"] == b]
        oof = sub["pooled_oof_auc"].values
        mfold = sub["mean_fold_auc"].values
        summary[str(b)] = {
            "n_seeds": len(sub),
            "pooled_oof": {
                "mean": round(float(np.mean(oof)), 4),
                "std": round(float(np.std(oof, ddof=1)), 4),
                "median": round(float(np.median(oof)), 4),
                "min": round(float(np.min(oof)), 4),
                "max": round(float(np.max(oof)), 4),
                "iqr": round(float(np.percentile(oof, 75) - np.percentile(oof, 25)), 4),
                "frac_gt_050": round(float(np.mean(oof > 0.50)), 4),
                "frac_gt_055": round(float(np.mean(oof > 0.55)), 4),
            },
            "mean_fold": {
                "mean": round(float(np.mean(mfold)), 4),
                "std": round(float(np.std(mfold, ddof=1)), 4),
                "median": round(float(np.median(mfold)), 4),
                "min": round(float(np.min(mfold)), 4),
                "max": round(float(np.max(mfold)), 4),
                "iqr": round(float(np.percentile(mfold, 75) - np.percentile(mfold, 25)), 4),
            },
            "train_auc_mean": round(float(sub["train_auc_mean"].mean()), 4),
            "train_loss_mean": round(float(sub["train_loss_mean"].mean()), 4),
            "val_brier_mean": round(float(sub["val_brier_mean"].mean()), 4),
        }
        f_mat = np.array(sub["fold_aucs"].tolist())  # (20, 5)
        per_fold_summary[str(b)] = [
            {
                "fold": f,
                "mean": round(float(f_mat[:, f].mean()), 4),
                "std": round(float(f_mat[:, f].std(ddof=1)), 4),
                "min": round(float(f_mat[:, f].min()), 4),
                "max": round(float(f_mat[:, f].max()), 4),
            }
            for f in range(5)
        ]
    return {"df": df, "summary": summary, "per_fold": per_fold_summary}


def analyze_permutations(phase9_dir: Path, obs_s42_oof: float, obs_20seed_oof: float) -> Dict[str, Any]:
    perm_files = sorted((phase9_dir / "permutations").glob("perm_*.json"))
    perms = [json.loads(p.read_text()) for p in perm_files]
    null_oof = np.array([p["pooled_oof_roc_auc"] for p in perms])
    null_fold = np.array([p["mean_fold_roc_auc"] for p in perms])
    n = len(null_oof)
    p_s42 = float((1 + np.sum(null_oof >= obs_s42_oof)) / (1 + n))
    p_mean = float((1 + np.sum(null_oof >= obs_20seed_oof)) / (1 + n))
    return {
        "n_permutations": n,
        "null_pooled_oof_mean": round(float(null_oof.mean()), 4),
        "null_pooled_oof_std": round(float(null_oof.std(ddof=1)), 4),
        "null_pooled_oof_min_max": [round(float(null_oof.min()), 4), round(float(null_oof.max()), 4)],
        "null_mean_fold_mean": round(float(null_fold.mean()), 4),
        "obs_s42_pooled_oof": round(obs_s42_oof, 4),
        "perm_p_value_vs_s42": round(p_s42, 4),
        "obs_20seed_mean_pooled_oof": round(obs_20seed_oof, 4),
        "perm_p_value_vs_20seed_mean": round(p_mean, 4),
        "null_oof_values": null_oof.tolist(),
    }


def analyze_embeddings(phase9_dir: Path) -> Dict[str, Any]:
    pindex = json.loads((CM_ROOT / "data/processed/patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data/manifests/manifest_v1.json").read_text())
    smap = {s["series_id"]: s for s in manifest["series"]}
    pat_mfg = {}
    for pid, pinfo in pindex.items():
        if pinfo.get("volumes"):
            sid = pinfo["volumes"][0]["series_id"]
            pat_mfg[pid] = str(smap.get(sid, {}).get("manufacturer", "UNKNOWN"))

    fold_stats = []
    f0_pca_data = None
    for f in range(5):
        d = torch.load(phase9_dir / "embeddings_s42" / f"fold_{f}_emb.pt", map_location="cpu", weights_only=False)
        X_tr = d["train_emb"].numpy()
        y_tr = np.array(d["train_labels"])
        X_va = d["val_emb"].numpy()
        y_va = np.array(d["val_labels"])
        p_va = np.array(d["val_pids"])

        # Normalize embeddings for cosine similarity
        Xn = X_va / (np.linalg.norm(X_va, axis=1, keepdims=True) + 1e-8)
        sim_mat = Xn @ Xn.T
        within_cls, between_cls, within_pat, between_pat = [], [], [], []
        for i in range(len(Xn)):
            for j in range(i + 1, len(Xn)):
                if y_va[i] == y_va[j]:
                    within_cls.append(sim_mat[i, j])
                else:
                    between_cls.append(sim_mat[i, j])
                if p_va[i] == p_va[j]:
                    within_pat.append(sim_mat[i, j])
                else:
                    between_pat.append(sim_mat[i, j])

        # Manufacturer centroid distance on val embeddings (GE vs SIEMENS)
        mfgs = np.array([pat_mfg.get(str(p), "OTHER") for p in p_va])
        ge_mask = mfgs == "GE MEDICAL SYSTEMS"
        si_mask = mfgs == "SIEMENS"
        mfg_dist = float(np.linalg.norm(X_va[ge_mask].mean(axis=0) - X_va[si_mask].mean(axis=0))) if (ge_mask.any() and si_mask.any()) else None
        cls_dist = float(np.linalg.norm(X_va[y_va == 0].mean(axis=0) - X_va[y_va == 1].mean(axis=0)))

        fold_stats.append({
            "fold": f,
            "within_class_cos": round(float(np.mean(within_cls)), 4),
            "between_class_cos": round(float(np.mean(between_cls)), 4),
            "within_patient_cos": round(float(np.mean(within_pat)), 4) if within_pat else None,
            "between_patient_cos": round(float(np.mean(between_pat)), 4),
            "val_class_centroid_l2": round(cls_dist, 4),
            "val_ge_vs_siemens_centroid_l2": round(mfg_dist, 4) if mfg_dist is not None else None,
        })

        if f == 0:
            pca = PCA(n_components=2, random_state=42)
            pca.fit(X_tr)
            Z_va = pca.transform(X_va)
            f0_pca_data = {"Z_va": Z_va, "y_va": y_va, "mfgs": mfgs}

    return {"fold_stats": fold_stats, "f0_pca": f0_pca_data}


def make_figures(stab: Dict[str, Any], perm: Dict[str, Any], emb: Dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    df = stab["df"]

    # Fig 1: 20-seed stability
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].boxplot([df[df["budget"] == b]["pooled_oof_auc"].values for b in [480, 960, 1920]], labels=["480", "960", "1920"])
    axes[0].axhline(0.50, color="red", linestyle="--", label="Chance (0.50)")
    axes[0].set_xlabel("Optimizer Steps")
    axes[0].set_ylabel("Pooled OOF ROC-AUC (20 seeds)")
    axes[0].set_title("A0_v2 Pooled OOF ROC-AUC Across 20 Seeds")
    axes[0].legend()

    f_mat_480 = np.array(df[df["budget"] == 480]["fold_aucs"].tolist())
    axes[1].boxplot([f_mat_480[:, i] for i in range(5)], labels=[f"Fold {i}" for i in range(5)])
    axes[1].axhline(0.50, color="red", linestyle="--")
    axes[1].set_ylabel("Validation Fold ROC-AUC (20 seeds)")
    axes[1].set_title("Per-Fold Instability at 480 Steps (20 Seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_20seed_stability.png", dpi=200)
    fig.savefig(fig_dir / "fig1_20seed_stability.pdf")
    plt.close(fig)

    # Fig 2: Train vs Eval gap
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    bs = [480, 960, 1920]
    axes[0].plot(bs, [stab["summary"][str(b)]["train_auc_mean"] for b in bs], marker="o", label="Train Patient AUC", color="tab:blue")
    axes[0].plot(bs, [stab["summary"][str(b)]["pooled_oof"]["mean"] for b in bs], marker="s", label="Val Pooled OOF AUC", color="tab:red")
    axes[0].axhline(0.50, color="gray", linestyle="--")
    axes[0].set_xticks(bs)
    axes[0].set_xlabel("Optimizer Steps")
    axes[0].set_ylabel("ROC-AUC (20-seed mean)")
    axes[0].set_title("Training vs Outer Validation Discrimination")
    axes[0].legend()

    axes[1].plot(bs, [stab["summary"][str(b)]["train_loss_mean"] for b in bs], marker="^", color="tab:green", label="Train BCE Loss")
    axes[1].plot(bs, [stab["summary"][str(b)]["val_brier_mean"] for b in bs], marker="D", color="tab:orange", label="Val Brier Score")
    axes[1].set_xticks(bs)
    axes[1].set_xlabel("Optimizer Steps")
    axes[1].set_title("Optimization Loss vs Validation Calibration")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_train_vs_eval_gap.png", dpi=200)
    fig.savefig(fig_dir / "fig2_train_vs_eval_gap.pdf")
    plt.close(fig)

    # Fig 3: Permutation null
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(perm["null_oof_values"], bins=15, color="lightgray", edgecolor="black", alpha=0.85, label="Permuted Null (N=99)")
    ax.axvline(perm["obs_s42_pooled_oof"], color="tab:blue", linewidth=2, linestyle="-", label=f"Observed A0 s42 ({perm['obs_s42_pooled_oof']:.4f}, p={perm['perm_p_value_vs_s42']:.3f})")
    ax.axvline(perm["obs_20seed_mean_pooled_oof"], color="tab:red", linewidth=2, linestyle="--", label=f"20-seed A0 Mean ({perm['obs_20seed_mean_pooled_oof']:.4f}, p={perm['perm_p_value_vs_20seed_mean']:.3f})")
    ax.axvline(0.6189, color="tab:green", linewidth=2, linestyle=":", label="Simple LogReg Baseline (0.6189)")
    ax.set_xlabel("Pooled OOF ROC-AUC (480 steps)")
    ax.set_ylabel("Count")
    ax.set_title("Patient-Level Label Permutation Test (N=99)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_permutation_null.png", dpi=200)
    fig.savefig(fig_dir / "fig3_permutation_null.pdf")
    plt.close(fig)

    # Fig 4: Embeddings PCA (Fold 0)
    pdat = emb["f0_pca"]
    if pdat is not None:
        Z = pdat["Z_va"]
        y = pdat["y_va"]
        mfgs = pdat["mfgs"]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
        for cls, col, lbl in [(0, "tab:blue", "Class 0 (>5y)"), (1, "tab:red", "Class 1 (<=5y)")]:
            m = y == cls
            axes[0].scatter(Z[m, 0], Z[m, 1], color=col, label=lbl, alpha=0.8)
        axes[0].set_title("Fold-0 Val Embeddings PCA by Survival Class")
        axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2"); axes[0].legend()

        for mfg, col in [("GE MEDICAL SYSTEMS", "tab:green"), ("SIEMENS", "tab:purple"), ("OTHER", "gray")]:
            m = mfgs == mfg if mfg != "OTHER" else ~np.isin(mfgs, ["GE MEDICAL SYSTEMS", "SIEMENS"])
            if m.any():
                axes[1].scatter(Z[m, 0], Z[m, 1], color=col, label=mfg.split()[0], alpha=0.8)
        axes[1].set_title("Fold-0 Val Embeddings PCA by CT Manufacturer")
        axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2"); axes[1].legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_embeddings_pca.png", dpi=200)
        fig.savefig(fig_dir / "fig4_embeddings_pca.pdf")
        plt.close(fig)


def main() -> None:
    phase9_dir = REPO_ROOT / "runs" / "phase9"
    stab = analyze_20seed_stability(phase9_dir)
    obs_s42 = float(stab["df"][(stab["df"]["seed"] == 42) & (stab["df"]["budget"] == 480)]["pooled_oof_auc"].iloc[0])
    obs_20m = float(stab["summary"]["480"]["pooled_oof"]["mean"])
    perm = analyze_permutations(phase9_dir, obs_s42, obs_20m)
    emb = analyze_embeddings(phase9_dir)
    make_figures(stab, perm, emb, phase9_dir / "figures")

    out = {
        "stability_20seed": stab["summary"],
        "stability_per_fold": stab["per_fold"],
        "permutation_test": {k: v for k, v in perm.items() if k != "null_oof_values"},
        "embedding_analysis": emb["fold_stats"],
    }
    (phase9_dir / "phase9_gpu_analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

