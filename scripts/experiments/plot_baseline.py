#!/usr/bin/env python3
"""
scripts/experiments/plot_baseline.py

Generates publication-quality PNG (300 DPI) and PDF figures for a completed
5-fold OV-Augment baseline run, clearly distinguishing pooled OOF metrics
from mean fold-level metrics.
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 5-fold baseline figures")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir
    fig_dir = run_dir / "figures"
    summary = json.loads((run_dir / "summary.json").read_text())
    oof_df = pd.read_csv(run_dir / "oof_predictions_patient.csv")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    folds = [f["fold"] for f in summary["per_fold"]]

    # 1. Training loss curves for all 5 folds
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for f in folds:
        m = json.loads((run_dir / f"fold_{f}" / "metrics.json").read_text())
        steps = [h["optimizer_step"] for h in m["history"]]
        losses = [h["mean_loss"] for h in m["history"]]
        ax.plot(steps, losses, marker="o", markersize=3, linewidth=1.5, label=f"Fold {f}")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Mean Epoch Training Loss (BCE)")
    ax.set_title("A0 Baseline: Training Loss Curves (5 Folds, 480 Steps)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "training_loss_curves")

    # 2. Per-fold ROC curves
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    fold_aucs = []
    for f in folds:
        fdf = pd.read_csv(run_dir / f"fold_{f}" / "predictions_patient.csv")
        fpr, tpr, _ = roc_curve(fdf["true_label"], fdf["predicted_prob"])
        auc_val = roc_auc_score(fdf["true_label"], fdf["predicted_prob"])
        fold_aucs.append(auc_val)
        ax.plot(fpr, tpr, linewidth=1.6, label=f"Fold {f} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Per-Fold Patient ROC Curves (Mean Fold AUC = {np.mean(fold_aucs):.3f})")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "per_fold_roc_curves")

    # 3. Pooled OOF ROC curve
    y_true = oof_df["true_label"].to_numpy()
    y_prob = oof_df["predicted_prob"].to_numpy()
    fpr_oof, tpr_oof, _ = roc_curve(y_true, y_prob)
    auc_oof = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot(fpr_oof, tpr_oof, color="#1f77b4", linewidth=2.2, label=f"Pooled OOF (AUC = {auc_oof:.3f}, N=72)")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Pooled Out-of-Fold Patient ROC (OOF AUC = {auc_oof:.3f} vs Mean Fold = {np.mean(fold_aucs):.3f})")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "pooled_oof_roc_curve")

    # 4. Precision-Recall curve (Pooled OOF)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap_oof = average_precision_score(y_true, y_prob)
    prev = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    ax.plot(rec, prec, color="#2ca02c", linewidth=2.2, label=f"Pooled OOF (PR-AUC = {ap_oof:.3f})")
    ax.axhline(prev, color="gray", linestyle="--", linewidth=1.0, label=f"Prevalence ({prev:.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title("Pooled Out-of-Fold Precision-Recall Curve (N = 72)")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "precision_recall_curve")

    # 5. Confusion Matrix (Pooled OOF at threshold=0.5)
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    ax.set_title("Pooled OOF Confusion Matrix (Threshold = 0.50)")
    _save_fig(fig, fig_dir, "confusion_matrix")

    # 6. Calibration plot (Pooled OOF)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=5, strategy="quantile")
    brier = summary["oof_patient_level"]["brier_score"]
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot(prob_pred, prob_true, marker="s", linewidth=2.0, color="#d62728", label=f"A0 Baseline (Brier = {brier:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title("Pooled OOF Calibration Curve (5 Quantile Bins)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    _save_fig(fig, fig_dir, "calibration_plot")

    # 7. Per-fold performance comparison
    pr_aucs = [f["patient_level"]["pr_auc"] for f in summary["per_fold"]]
    baccs = [f["patient_level"]["balanced_accuracy"] for f in summary["per_fold"]]
    x = np.arange(len(folds))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.bar(x - w, fold_aucs, width=w, label=f"ROC-AUC (Mean={np.mean(fold_aucs):.3f})")
    ax.bar(x, pr_aucs, width=w, label=f"PR-AUC (Mean={np.mean(pr_aucs):.3f})")
    ax.bar(x + w, baccs, width=w, label=f"Bal. Acc (Mean={np.mean(baccs):.3f})")
    ax.axhline(auc_oof, color="#1f77b4", linestyle=":", linewidth=1.4, label=f"Pooled OOF ROC-AUC ({auc_oof:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Fold Patient-Level Performance vs Pooled OOF ROC-AUC")
    ax.legend(loc="upper right", frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    _save_fig(fig, fig_dir, "per_fold_performance")

    print(f"[plot] Generated 7 PNG+PDF figure pairs in {fig_dir}")


if __name__ == "__main__":
    main()

