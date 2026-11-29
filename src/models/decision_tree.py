"""A compact CART implementation for classification and regression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class _Node:
    value: float | int | None = None
    probabilities: np.ndarray | None = None
    feature: int | None = None
    threshold: float | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class _BaseDecisionTree:
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _feature_indices(self) -> np.ndarray:
        total = self.n_features_in_
        if self.max_features is None:
            count = total
        elif self.max_features == "sqrt":
            count = max(1, int(np.sqrt(total)))
        elif self.max_features == "log2":
            count = max(1, int(np.log2(total)))
        elif isinstance(self.max_features, float):
            count = max(1, int(total * self.max_features))
        else:
            count = min(total, int(self.max_features))
        return self._rng.choice(total, size=count, replace=False)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if self.min_samples_leaf < 1 or self.min_samples_split < 2:
            raise ValueError("invalid minimum sample setting")
        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self._prepare_target(y)
        self.root_ = self._grow(X, y, depth=0)
        return self

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        leaf = self._make_leaf(y)
        depth_limit = self.max_depth is not None and depth >= self.max_depth
        if depth_limit or len(y) < self.min_samples_split or self._is_pure(y):
            return leaf
        split = self._best_split(X, y)
        if split is None:
            return leaf
        feature, threshold = split
        left_mask = X[:, feature] <= threshold
        if left_mask.sum() < self.min_samples_leaf or (~left_mask).sum() < self.min_samples_leaf:
            return leaf
        return _Node(
            feature=feature,
            threshold=threshold,
            left=self._grow(X[left_mask], y[left_mask], depth + 1),
            right=self._grow(X[~left_mask], y[~left_mask], depth + 1),
        )

    def _leaf_for_row(self, row: np.ndarray) -> _Node:
        node = self.root_
        while not node.is_leaf:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray([self._leaf_for_row(row).value for row in np.asarray(X)])


class DecisionTreeRegressor(_BaseDecisionTree):
    """CART regression tree minimizing within-node squared error."""

    def _prepare_target(self, y: np.ndarray) -> None:
        pass

    @staticmethod
    def _is_pure(y: np.ndarray) -> bool:
        return np.all(y == y[0])

    @staticmethod
    def _make_leaf(y: np.ndarray) -> _Node:
        return _Node(value=float(np.mean(y)))

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        best_score = np.inf
        best_split = None
        for feature in self._feature_indices():
            order = np.argsort(X[:, feature], kind="mergesort")
            values = X[order, feature]
            targets = y[order].astype(float)
            valid = values[:-1] < values[1:]
            positions = np.arange(1, len(y))
            valid &= positions >= self.min_samples_leaf
            valid &= (len(y) - positions) >= self.min_samples_leaf
            if not np.any(valid):
                continue
            cumulative = np.cumsum(targets)
            cumulative_squared = np.cumsum(targets**2)
            left_count = positions
            right_count = len(y) - positions
            left_sum = cumulative[:-1]
            right_sum = cumulative[-1] - left_sum
            left_sse = cumulative_squared[:-1] - left_sum**2 / left_count
            right_sse = (
                cumulative_squared[-1]
                - cumulative_squared[:-1]
                - right_sum**2 / right_count
            )
            scores = left_sse + right_sse
            scores[~valid] = np.inf
            index = int(np.argmin(scores))
            if scores[index] < best_score:
                best_score = scores[index]
                best_split = (feature, (values[index] + values[index + 1]) / 2)
        return best_split


class DecisionTreeClassifier(_BaseDecisionTree):
    """CART classification tree minimizing weighted Gini impurity."""

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
        class_weight: str | None = None,
    ):
        super().__init__(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
        )
        if class_weight not in {None, "balanced"}:
            raise ValueError("class_weight must be None or 'balanced'")
        self.class_weight = class_weight

    def _prepare_target(self, y: np.ndarray) -> None:
        self.classes_ = np.unique(y)
        self._class_to_index = {value: index for index, value in enumerate(self.classes_)}
        if self.class_weight == "balanced":
            self._class_weights = {
                value: len(y) / (len(self.classes_) * np.sum(y == value))
                for value in self.classes_
            }
        else:
            self._class_weights = {value: 1.0 for value in self.classes_}

    @staticmethod
    def _is_pure(y: np.ndarray) -> bool:
        return np.all(y == y[0])

    def _make_leaf(self, y: np.ndarray) -> _Node:
        counts = np.asarray(
            [
                self._class_weights[value] * np.sum(y == value)
                for value in self.classes_
            ],
            dtype=float,
        )
        probabilities = counts / counts.sum()
        return _Node(
            value=self.classes_[int(np.argmax(counts))], probabilities=probabilities
        )

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        encoded = np.asarray([self._class_to_index[value] for value in y])
        class_count = len(self.classes_)
        best_score = np.inf
        best_split = None
        for feature in self._feature_indices():
            order = np.argsort(X[:, feature], kind="mergesort")
            values = X[order, feature]
            ordered_classes = encoded[order]
            valid = values[:-1] < values[1:]
            positions = np.arange(1, len(y))
            valid &= positions >= self.min_samples_leaf
            valid &= (len(y) - positions) >= self.min_samples_leaf
            if not np.any(valid):
                continue
            row_weights = np.asarray(
                [self._class_weights[self.classes_[index]] for index in ordered_classes]
            )
            one_hot = np.eye(class_count)[ordered_classes] * row_weights[:, None]
            cumulative = np.cumsum(one_hot, axis=0)
            left_counts = cumulative[:-1]
            right_counts = cumulative[-1] - left_counts
            cumulative_weight = np.cumsum(row_weights)
            left_weight = cumulative_weight[:-1]
            right_weight = cumulative_weight[-1] - left_weight
            left_gini = 1 - np.sum((left_counts / left_weight[:, None]) ** 2, axis=1)
            right_gini = 1 - np.sum(
                (right_counts / right_weight[:, None]) ** 2, axis=1
            )
            scores = left_weight * left_gini + right_weight * right_gini
            scores[~valid] = np.inf
            index = int(np.argmin(scores))
            if scores[index] < best_score:
                best_score = scores[index]
                best_split = (feature, (values[index] + values[index + 1]) / 2)
        return best_split

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.vstack([self._leaf_for_row(row).probabilities for row in np.asarray(X)])

