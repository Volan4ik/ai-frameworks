"""Common metrics and result persistence for the five laboratory works."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate metrics suited to a moderately imbalanced binary target."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }
    if y_score is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    return metrics


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate complementary absolute, quadratic and relative metrics."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
        "r2": r2_score(y_true, y_pred),
    }


def result_row(
    lab: int,
    algorithm: str,
    task: str,
    implementation: str,
    variant: str,
    metrics: dict[str, float],
) -> dict[str, object]:
    """Build one normalized row for the cross-laboratory comparison."""
    return {
        "lab": lab,
        "algorithm": algorithm,
        "task": task,
        "implementation": implementation,
        "variant": variant,
        **{key: round(float(value), 6) for key, value in metrics.items()},
    }


def save_lab_results(lab: int, rows: list[dict[str, object]]) -> Path:
    """Save one laboratory's results without committing generated data."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"lab{lab:02d}_results.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def probability_for_positive_class(model: object, X: np.ndarray) -> np.ndarray | None:
    """Return positive-class scores when a model exposes probabilities."""
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = model.predict_proba(X)
    return np.asarray(probabilities)[:, 1]

