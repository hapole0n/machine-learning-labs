"""Lab 2: scaling and one-hot columns. The parameters are learned in fit and only used in transform."""

from __future__ import annotations

from typing import Self

import numpy as np


class Standardise:
    """Mean 0 and standard deviation 1 for every column. A constant column becomes zero."""

    def fit(self, X: np.ndarray) -> Self:
        self.mean = X.mean(axis=0)
        spread = X.std(axis=0)
        self.scale = np.where(spread > 0, spread, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.scale + self.mean


def one_hot(labels: np.ndarray, drop_first: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Columns of 0 and 1 and the sorted categories. drop_first avoids columns that add up to one."""
    categories, codes = np.unique(labels, return_inverse=True)
    table = np.eye(len(categories))[codes]
    return (table[:, 1:], categories[1:]) if drop_first else (table, categories)


def powers(X: np.ndarray, degree: int) -> np.ndarray:
    """Products of two columns up to a degree, no constant: a, b, a2, ab, b2, ... For one column: a, a2, ..."""
    X = np.asarray(X, float)
    if X.ndim == 1 or X.shape[1] == 1:
        x = X.reshape(-1)
        return np.column_stack([x**i for i in range(1, degree + 1)])
    if X.shape[1] != 2:
        raise ValueError("powers() takes one or two columns")
    a, b = X.T
    return np.column_stack([a ** (i - j) * b**j for i in range(1, degree + 1) for j in range(i + 1)])
