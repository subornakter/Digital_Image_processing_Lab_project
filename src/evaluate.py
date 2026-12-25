"""Binary classifier metrics and machine-readable evaluation persistence."""

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(
    estimator: object,
    X: object,
    labels: Iterable[object],
    decision_threshold: Optional[float] = None,
) -> Dict[str, object]:
    """Return classification metrics, confusion counts, and ROC curve coordinates."""
    from src.models import encode_labels, positive_class_scores

    y_true = encode_labels(labels)
    y_score = positive_class_scores(estimator, X)
    if decision_threshold is None:
        y_pred = np.asarray(estimator.predict(X), dtype=np.int64)
    else:
        if not np.isfinite(decision_threshold) or not 0 <= decision_threshold <= 1:
            raise ValueError("decision_threshold must be between 0 and 1.")
        y_pred = (y_score >= decision_threshold).astype(np.int64)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "confusion_matrix_labels": ["real", "fake"],
        "roc_curve": {
            "false_positive_rate": fpr.tolist(),
            "true_positive_rate": tpr.tolist(),
            "thresholds": [
                float(value) if np.isfinite(value) else None for value in thresholds
            ],
        },
        "sample_count": int(y_true.size),
    }
    if decision_threshold is not None:
        metrics["decision_threshold"] = float(decision_threshold)
    return metrics


def save_metrics(metrics: Dict[str, object], output_path: Path) -> Path:
    """Write JSON-safe metric data with parent directories created."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)
    return path
