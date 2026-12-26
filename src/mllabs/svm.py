"""Lab 6: support vector machine, trained by sequential minimal optimisation."""

from __future__ import annotations

from itertools import combinations
from typing import Self

import numpy as np

from .neighbours import square_distances


def kernel_matrix(A: np.ndarray, B: np.ndarray, kernel: str, gamma: float) -> np.ndarray:
    if kernel == "linear":
        return A @ B.T
    if kernel == "rbf":
        return np.exp(-gamma * square_distances(A, B))
    raise ValueError(f"unknown kernel {kernel!r}")


def smo(K: np.ndarray, s: np.ndarray, C: float, tol: float = 1e-4, steps: int = 200_000) -> tuple[np.ndarray, float]:
    """Dual problem for labels s of -1 and +1. Changes the two weights that break the conditions most, until none does.

    Returns the weights and the constant of the decision function.
    """
    a = np.zeros(len(s))
    g = -np.ones(len(s))  # gradient of the dual function
    square = np.diag(K)
    for _ in range(steps):
        up = ((s > 0) & (a < C)) | ((s < 0) & (a > 0))
        down = ((s > 0) & (a > 0)) | ((s < 0) & (a < C))
        v = -s * g
        i = int(np.argmax(np.where(up, v, -np.inf)))
        if v[i] - np.min(np.where(down, v, np.inf)) < tol:
            break
        gap = v[i] - v
        curve = np.maximum(square[i] + square - 2 * K[i], 1e-12)
        j = int(np.argmax(np.where(down & (gap > 0), gap**2 / curve, -np.inf)))
        step = gap[j] / curve[j]
        step = min(step, C - a[i] if s[i] > 0 else a[i], a[j] if s[j] > 0 else C - a[j])
        a[i] += s[i] * step
        a[j] -= s[j] * step
        a[[i, j]] = np.clip(a[[i, j]], 0, C)
        g += s * step * (K[i] - K[j])
    v = -s * g
    free = (a > 1e-8 * C) & (a < C * (1 - 1e-8))
    if free.any():
        return a, float(v[free].mean())
    up = ((s > 0) & (a < C)) | ((s < 0) & (a > 0))
    down = ((s > 0) & (a > 0)) | ((s < 0) & (a < C))
    return a, float((v[up].max() + v[down].min()) / 2)


class SVM:
    """One machine for every pair of classes, the class with most wins is the answer."""

    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma: float | None = None):
        self.C, self.kernel, self.gamma = C, kernel, gamma

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        X = np.asarray(X, float)
        self.classes = np.unique(y)
        self.g = self.gamma if self.gamma is not None else 1 / (X.shape[1] * X.var())  # "scale" of scikit-learn
        self.machines = []
        for i, j in combinations(range(len(self.classes)), 2):
            rows = (y == self.classes[i]) | (y == self.classes[j])
            s = np.where(y[rows] == self.classes[i], 1.0, -1.0)
            a, b = smo(kernel_matrix(X[rows], X[rows], self.kernel, self.g), s, self.C)
            keep = a > 0
            self.machines.append((i, j, X[rows][keep], (a * s)[keep], b))
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        """One column per pair, positive for the first class of the pair."""
        X = np.asarray(X, float)
        return np.column_stack([kernel_matrix(X, S, self.kernel, self.g) @ w + b for _, _, S, w, b in self.machines])

    def predict(self, X: np.ndarray) -> np.ndarray:
        votes = np.zeros((len(X), len(self.classes)), int)
        for (i, j, *_), d in zip(self.machines, self.decision(X).T, strict=True):
            votes[:, i] += d > 0
            votes[:, j] += d <= 0
        return self.classes[votes.argmax(axis=1)]
