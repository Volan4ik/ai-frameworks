"""Gradient boosting with the project's custom regression trees."""

from __future__ import annotations

import numpy as np

from src.models.decision_tree import DecisionTreeRegressor


class _BaseGradientBoosting:
    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 2,
        min_samples_leaf: int = 5,
        subsample: float = 1.0,
        random_state: int | None = None,
    ):
        if not 0 < learning_rate:
            raise ValueError("learning_rate must be positive")
        if not 0 < subsample <= 1:
            raise ValueError("subsample must be in (0, 1]")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def _fit_tree(
        self,
        X: np.ndarray,
        residual: np.ndarray,
        rng: np.random.Generator,
    ) -> DecisionTreeRegressor:
        sample_size = max(2, int(len(X) * self.subsample))
        indices = (
            rng.choice(len(X), size=sample_size, replace=False)
            if sample_size < len(X)
            else np.arange(len(X))
        )
        tree = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
        )
        tree.fit(X[indices], residual[indices])
        return tree


class GradientBoostingRegressor(_BaseGradientBoosting):
    """Squared-error gradient boosting regressor."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.init_ = float(np.mean(y))
        prediction = np.full(len(y), self.init_)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            tree = self._fit_tree(X, y - prediction, rng)
            prediction += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        prediction = np.full(len(X), self.init_)
        for tree in self.estimators_:
            prediction += self.learning_rate * tree.predict(X)
        return prediction


class GradientBoostingClassifier(_BaseGradientBoosting):
    """Binary log-loss gradient boosting using trees fitted to residuals."""

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        values = np.clip(values, -35, 35)
        return 1 / (1 + np.exp(-values))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("GradientBoostingClassifier expects labels 0 and 1")
        rng = np.random.default_rng(self.random_state)
        prior = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        self.init_ = float(np.log(prior / (1 - prior)))
        scores = np.full(len(y), self.init_)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            probabilities = self._sigmoid(scores)
            tree = self._fit_tree(X, y - probabilities, rng)
            scores += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
        self.classes_ = np.array([0, 1])
        return self

    def _decision_function(self, X: np.ndarray) -> np.ndarray:
        scores = np.full(len(X), self.init_)
        for tree in self.estimators_:
            scores += self.learning_rate * tree.predict(X)
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        positive = self._sigmoid(self._decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

