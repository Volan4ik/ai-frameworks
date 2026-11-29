"""Educational linear and logistic regression implementations."""

from __future__ import annotations

import numpy as np


class LinearRegressor:
    """Ordinary least squares or ridge regression via a closed-form solution."""

    def __init__(self, l2: float = 0.0):
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        self.l2 = l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.column_stack([np.ones(len(X)), X])
        if self.l2 == 0:
            coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        else:
            penalty = np.eye(design.shape[1]) * self.l2
            penalty[0, 0] = 0.0
            coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        self.intercept_ = coefficients[0]
        self.coef_ = coefficients[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class LogisticClassifier:
    """Binary logistic regression optimized with full-batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 3000,
        l2: float = 1.0,
        class_weight: str | None = None,
        tolerance: float = 1e-8,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if class_weight not in {None, "balanced"}:
            raise ValueError("class_weight must be None or 'balanced'")
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2 = l2
        self.class_weight = class_weight
        self.tolerance = tolerance

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        values = np.clip(values, -35, 35)
        return 1.0 / (1.0 + np.exp(-values))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        classes = np.unique(y)
        if not np.array_equal(classes, [0, 1]):
            raise ValueError("LogisticClassifier expects labels 0 and 1")

        weights = np.ones(len(y))
        if self.class_weight == "balanced":
            counts = np.bincount(y.astype(int))
            weights = len(y) / (2 * counts[y.astype(int)])

        coefficients = np.zeros(X.shape[1])
        intercept = 0.0
        for iteration in range(self.max_iter):
            probabilities = self._sigmoid(X @ coefficients + intercept)
            error = (probabilities - y) * weights
            gradient = X.T @ error / weights.sum() + self.l2 * coefficients / len(y)
            intercept_gradient = error.sum() / weights.sum()
            step = self.learning_rate * gradient
            coefficients -= step
            intercept -= self.learning_rate * intercept_gradient
            if np.linalg.norm(step) < self.tolerance:
                break

        self.classes_ = classes.astype(int)
        self.coef_ = coefficients[None, :]
        self.intercept_ = np.array([intercept])
        self.n_iter_ = iteration + 1
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        positive = self._sigmoid(np.asarray(X) @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

