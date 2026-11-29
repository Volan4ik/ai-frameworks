"""Leakage-safe cross-validation and experiment-reporting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.data import RANDOM_STATE, RawTask, make_preprocessor


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def cv_for(task: str):
    """Return the common five-fold splitter for a task."""
    if task == "classification":
        return StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    if task == "regression":
        return KFold(5, shuffle=True, random_state=RANDOM_STATE)
    raise ValueError(f"Unknown task: {task}")


def scoring_for(task: str) -> str:
    if task == "classification":
        return "f1"
    if task == "regression":
        return "neg_mean_absolute_error"
    raise ValueError(f"Unknown task: {task}")


def model_pipeline(raw: RawTask, model: object) -> Pipeline:
    """Put all learned preprocessing inside the estimator pipeline."""
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(raw.X_train)),
            ("model", model),
        ]
    )


def primary_cv_score(model: object, raw: RawTask, task: str) -> float:
    """Return mean F1 or positive MAE from leakage-safe cross-validation."""
    scores = cross_val_score(
        model_pipeline(raw, model),
        raw.X_train,
        raw.y_train,
        scoring=scoring_for(task),
        cv=cv_for(task),
        n_jobs=-1,
    )
    mean = float(np.mean(scores))
    return mean if task == "classification" else -mean


def display_search_score(score: float, task: str) -> float:
    """Convert sklearn's negative MAE convention to a positive report value."""
    return float(score if task == "classification" else -score)


def grouped_search_score(search: object, parameter: str, value: object, task: str) -> float:
    """Return the best CV result among candidates with a parameter value."""
    frame = pd.DataFrame(search.cv_results_)
    column = f"param_{parameter}"
    if value is None:
        subset = frame[frame[column].isna()]
    else:
        subset = frame[frame[column] == value]
    if subset.empty:
        raise ValueError(f"No candidates for {parameter}={value!r}")
    return display_search_score(float(subset["mean_test_score"].max()), task)


def hypothesis_result(
    lab: int,
    task: str,
    hypothesis: str,
    metric: str,
    baseline_cv: float,
    alternative_cv: float,
    evidence: str,
) -> dict[str, object]:
    """Build a human-readable hypothesis check with a directional delta."""
    delta = (
        alternative_cv - baseline_cv
        if metric == "f1"
        else baseline_cv - alternative_cv
    )
    return {
        "lab": lab,
        "task": task,
        "hypothesis": hypothesis,
        "metric": metric,
        "baseline_cv": round(float(baseline_cv), 6),
        "alternative_cv": round(float(alternative_cv), 6),
        "improvement": round(float(delta), 6),
        "supported": bool(delta > 0),
        "evidence": evidence,
    }


def save_experiment_details(
    lab: int,
    hypotheses: list[dict[str, object]],
    selection: dict[str, Any],
) -> None:
    """Persist hypothesis checks and selected hyperparameters for notebooks."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hypotheses).to_csv(
        RESULTS_DIR / f"lab{lab:02d}_hypotheses.csv", index=False
    )
    with (RESULTS_DIR / f"lab{lab:02d}_selection.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(selection, file, ensure_ascii=False, indent=2, default=str)


def selection_record(search: object, task: str) -> dict[str, object]:
    """Extract clean best parameters and the primary CV score."""
    parameters = {
        key.removeprefix("model__"): value
        for key, value in search.best_params_.items()
    }
    return {
        "metric": "f1" if task == "classification" else "mae",
        "best_cv_score": round(display_search_score(search.best_score_, task), 6),
        "best_params": parameters,
    }

