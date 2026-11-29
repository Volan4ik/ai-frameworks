"""A small NumPy implementation of K-nearest neighbours."""

from __future__ import annotations

import numpy as np


class _BaseKNN:
    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        p: int = 2,
        batch_size: int = 32,
    ):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be positive")
        if weights not in {"uniform", "distance"}:
            raise ValueError("weights must be 'uniform' or 'distance'")
        if p not in {1, 2}:
            raise ValueError("this educational implementation supports p=1 or p=2")
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.batch_size = batch_size

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BaseKNN":
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        if self.n_neighbors > len(self.X_train_):
            raise ValueError("n_neighbors exceeds the number of training samples")
        self._train_squared_norms = np.sum(self.X_train_**2, axis=1)
        return self

    def _neighbors(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        for start in range(0, len(X), self.batch_size):
            batch = X[start : start + self.batch_size]
            if self.p == 2:
                distance_values = (
                    np.sum(batch**2, axis=1, keepdims=True)
                    + self._train_squared_norms[None, :]
                    - 2 * batch @ self.X_train_.T
                )
                np.maximum(distance_values, 0, out=distance_values)
            else:
                distance_values = np.sum(
                    np.abs(batch[:, None, :] - self.X_train_[None, :, :]), axis=2
                )
            indices = np.argpartition(
                distance_values, self.n_neighbors - 1, axis=1
            )[:, : self.n_neighbors]
            distances = np.take_along_axis(distance_values, indices, axis=1)
            if self.p == 2:
                distances = np.sqrt(distances)
            yield indices, distances

    def _weights(self, distances: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            return np.ones_like(distances)
        return 1.0 / np.maximum(distances, 1e-12)


class KNNClassifier(_BaseKNN):
    """KNN classifier with uniform or inverse-distance voting."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        super().fit(X, y)
        self.classes_, encoded = np.unique(self.y_train_, return_inverse=True)
        self._encoded_y = encoded
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        chunks = []
        for indices, distances in self._neighbors(X):
            neighbor_classes = self._encoded_y[indices]
            weights = self._weights(distances)
            probabilities = np.zeros((len(indices), len(self.classes_)))
            for class_index in range(len(self.classes_)):
                probabilities[:, class_index] = np.sum(
                    weights * (neighbor_classes == class_index), axis=1
                )
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            chunks.append(probabilities)
        return np.vstack(chunks)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNNRegressor(_BaseKNN):
    """KNN regressor that averages neighbouring target values."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        chunks = []
        for indices, distances in self._neighbors(X):
            targets = self.y_train_[indices].astype(float)
            weights = self._weights(distances)
            chunks.append(np.sum(weights * targets, axis=1) / np.sum(weights, axis=1))
        return np.concatenate(chunks)

