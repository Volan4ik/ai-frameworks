"""Loading, splitting and preprocessing shared by all experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass
class PreparedTask:
    """A train/test split transformed into a dense numerical feature space."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: np.ndarray
    preprocessor: ColumnTransformer


@dataclass
class RawTask:
    """A fixed split that has not been fitted or transformed yet."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_classification_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load insurance records and separate the binary claim target."""
    frame = pd.read_csv(RAW_DIR / "car_insurance.csv")
    target = frame.pop("OUTCOME").astype(int)
    frame = frame.drop(columns="ID")
    frame["POSTAL_CODE"] = frame["POSTAL_CODE"].astype(str)
    return frame, target


def load_regression_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load Toyota advertisements and separate their advertised price."""
    frame = pd.read_csv(RAW_DIR / "toyota.csv")
    target = frame.pop("price").astype(float)
    return frame, target


def add_shared_features(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    """Add interpretable features used by the improved experiment variants."""
    result = frame.copy()
    if task == "classification":
        result["RISK_EVENTS"] = (
            result["SPEEDING_VIOLATIONS"]
            + result["DUIS"]
            + result["PAST_ACCIDENTS"]
        )
    elif task == "regression":
        # The listings were collected in 2020, so using the current year would
        # make the same car appear older every time the notebook is rerun.
        result["vehicleAge"] = 2020 - result["year"]
        result["mileagePerYear"] = result["mileage"] / result["vehicleAge"].clip(lower=1)
    else:
        raise ValueError(f"Unknown task: {task}")
    return result


def make_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Create an unfitted transformer for the columns present in ``frame``."""
    categorical = frame.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical = frame.columns.difference(categorical).tolist()

    numerical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numerical_pipeline, numerical),
            ("categorical", categorical_pipeline, categorical),
        ],
        verbose_feature_names_out=False,
    )


def split_task(task: str, improved_features: bool = False) -> RawTask:
    """Create the fixed raw split used for every model in a task."""
    if task == "classification":
        X, y = load_classification_data()
        stratify = y
    elif task == "regression":
        X, y = load_regression_data()
        stratify = None
    else:
        raise ValueError(f"Unknown task: {task}")

    if improved_features:
        X = add_shared_features(X, task)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )
    return RawTask(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def prepare_task(task: str, improved_features: bool = False) -> PreparedTask:
    """Fit preprocessing on the training split for a custom model's final fit.

    Hyperparameter selection for sklearn models uses :func:`split_task` and a
    full sklearn Pipeline, so preprocessing is refitted independently inside
    every cross-validation fold.
    """
    raw = split_task(task, improved_features=improved_features)
    preprocessor = make_preprocessor(raw.X_train)
    X_train_transformed = preprocessor.fit_transform(raw.X_train).astype(float)
    X_test_transformed = preprocessor.transform(raw.X_test).astype(float)
    return PreparedTask(
        X_train=X_train_transformed,
        X_test=X_test_transformed,
        y_train=raw.y_train.to_numpy(),
        y_test=raw.y_test.to_numpy(),
        feature_names=preprocessor.get_feature_names_out(),
        preprocessor=preprocessor,
    )

