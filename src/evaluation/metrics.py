"""
src/evaluation/metrics.py

Provenance: Ported from Cancer-Mamba (evaluation/metrics.py) with added Brier score
and structured per-volume / per-patient export for bootstrap comparisons.
"""

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
import torch


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Computes ROC-AUC, PR-AUC, Brier score, F1, balanced accuracy, sensitivity, specificity."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    num_samples = len(y_true)
    num_pos = int(np.sum(y_true == 1))
    num_neg = int(np.sum(y_true == 0))

    if num_pos > 0 and num_neg > 0:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))) if num_samples > 0 else float("nan")
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    bacc = float(balanced_accuracy_score(y_true, y_pred)) if num_samples > 0 else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "brier_score": round(brier, 4) if not np.isnan(brier) else None,
        "f1": round(f1, 4),
        "balanced_accuracy": round(bacc, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "num_samples": num_samples,
        "num_positive": num_pos,
        "num_negative": num_neg,
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }


def evaluate_predictions(
    predictions: List[Dict[str, Any]],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Aggregates per-volume logits to patient-level mean-logit predictions and computes
    both patient-level (primary) and volume-level (secondary) metrics.
    """
    if not predictions:
        return {"patient_level": {}, "volume_level": {}, "patient_table": [], "volume_table": []}

    vol_y_true = []
    vol_y_prob = []
    volume_table = []
    patient_logits = defaultdict(list)
    patient_labels = {}

    for p in predictions:
        pid = p["patient_id"]
        logit = float(p["logit"].item()) if isinstance(p["logit"], torch.Tensor) else float(p["logit"])
        label = int(round(float(p["label"])))
        prob = float(1.0 / (1.0 + np.exp(-logit)))

        vol_y_true.append(label)
        vol_y_prob.append(prob)
        volume_table.append({
            "patient_id": pid,
            "volume_id": p.get("volume_id", p.get("study_series_id", "")),
            "true_label": label,
            "logit": round(logit, 6),
            "predicted_prob": round(prob, 6),
        })

        patient_logits[pid].append(logit)
        if pid not in patient_labels:
            patient_labels[pid] = label

    vol_metrics = compute_binary_classification_metrics(
        np.array(vol_y_true), np.array(vol_y_prob), threshold=threshold
    )

    pat_y_true = []
    pat_y_prob = []
    patient_table = []

    for pid in sorted(patient_logits.keys()):
        true_label = patient_labels[pid]
        mean_logit = float(np.mean(patient_logits[pid]))
        mean_prob = float(1.0 / (1.0 + np.exp(-mean_logit)))

        pat_y_true.append(true_label)
        pat_y_prob.append(mean_prob)
        patient_table.append({
            "patient_id": pid,
            "true_label": true_label,
            "mean_logit": round(mean_logit, 6),
            "predicted_prob": round(mean_prob, 6),
            "predicted_class": int(mean_prob >= threshold),
            "num_volumes": len(patient_logits[pid]),
        })

    pat_metrics = compute_binary_classification_metrics(
        np.array(pat_y_true), np.array(pat_y_prob), threshold=threshold
    )

    return {
        "patient_level": pat_metrics,
        "volume_level": vol_metrics,
        "patient_table": patient_table,
        "volume_table": volume_table,
    }

