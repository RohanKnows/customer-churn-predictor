"""Model metrics, including business-facing ones (lift and capture rate)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def best_f1_threshold(y_true, proba) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def capture_at_top(y_true, proba, fraction: float = 0.2) -> float:
    """Share of all churners found when contacting the riskiest `fraction` of customers."""
    y_true = np.asarray(y_true)
    n = max(1, round(len(y_true) * fraction))
    top = np.argsort(-np.asarray(proba))[:n]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def classification_report(y_true, proba, threshold: float) -> dict:
    pred = np.asarray(proba) >= threshold
    capture = capture_at_top(y_true, proba, 0.2)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "threshold": threshold,
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "capture_top20": capture,
        "lift_top20": capture / 0.2,
        "base_rate": float(np.mean(y_true)),
    }
