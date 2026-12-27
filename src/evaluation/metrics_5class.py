"""5-class classification metrics: macro-F1 (primary), accuracy, balanced accuracy, per-class recall/F1, confusion."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

from src.data.dataset import CLASSES


def compute_5class_metrics(y_true: np.ndarray, logits: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    y_pred = np.argmax(logits, axis=1)

    labels = list(range(len(CLASSES)))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    per_cls_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_cls_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "per_class_f1": {CLASSES[i]: round(float(per_cls_f1[i]), 6) for i in labels},
        "per_class_recall": {CLASSES[i]: round(float(per_cls_rec[i]), 6) for i in labels},
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true)),
    }

