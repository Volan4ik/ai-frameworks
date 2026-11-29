"""Random forests built from the project's custom CART trees."""

from __future__ import annotations

import numpy as np

from src.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestClassifier:
    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int | None = 12,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        class_weight: str | None = None,
        random_state: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            indices = rng.integers(0, len(X), size=len(X))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                class_weight=self.class_weight,
                random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
            )
            tree.fit(X[indices], y[indices])
            self.estimators_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probabilities = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            tree_probabilities = tree.predict_proba(X)
            for tree_index, value in enumerate(tree.classes_):
                forest_index = int(np.flatnonzero(self.classes_ == value)[0])
                probabilities[:, forest_index] += tree_probabilities[:, tree_index]
        return probabilities / self.n_estimators

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RandomForestRegressor:
    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int | None = 12,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        random_state: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            indices = rng.integers(0, len(X), size=len(X))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
            )
            tree.fit(X[indices], y[indices])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions = np.vstack([tree.predict(X) for tree in self.estimators_])
        return predictions.mean(axis=0)

