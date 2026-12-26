"""Lab 6: k nearest neighbours."""

from __future__ import annotations

from typing import Self

import numpy as np


def square_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = np.sum(A**2, axis=1)[:, None] + np.sum(B**2, axis=1)[None] - 2 * A @ B.T
    return np.maximum(d, 0)


class Neighbours:
    """Majority of the k nearest points. In a draw the lower class number wins, as in scikit-learn."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        self.X = np.asarray(X, float)
        self.classes, self.codes = np.unique(y, return_inverse=True)
        return self

    def votes(self, X: np.ndarray) -> np.ndarray:
        near = np.argsort(square_distances(np.asarray(X, float), self.X), axis=1, kind="stable")[:, : self.k]
        return np.eye(len(self.classes), dtype=int)[self.codes[near]].sum(axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[self.votes(X).argmax(axis=1)]
