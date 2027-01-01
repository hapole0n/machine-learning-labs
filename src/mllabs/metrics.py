"""Numbers that say how good an answer is, and how sure that number is."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, rankdata


def confusion(y: np.ndarray, guess: np.ndarray, classes: int | None = None) -> np.ndarray:
    """Rows are the true classes, columns the answers."""
    k = classes or int(max(y.max(), guess.max())) + 1
    return np.bincount(np.asarray(y) * k + np.asarray(guess), minlength=k * k).reshape(k, k)


def accuracy(y: np.ndarray, guess: np.ndarray) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(guess)))


def precision_recall_f1(y: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """One row per class: precision, recall, F1. A class that is never answered gets precision 0."""
    m = confusion(y, guess).astype(float)
    hit = np.diag(m)
    precision = hit / np.maximum(m.sum(axis=0), 1)
    recall = hit / np.maximum(m.sum(axis=1), 1)
    return np.column_stack([precision, recall, 2 * hit / np.maximum(m.sum(axis=0) + m.sum(axis=1), 1)])


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Chance that a random positive gets a higher score than a random negative. A tie counts one half."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    return float((rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def r2(y: np.ndarray, guess: np.ndarray) -> float:
    """Share of the variance that is explained, compared with always answering the mean."""
    return float(1 - np.sum((y - guess) ** 2) / np.sum((y - np.mean(y)) ** 2))


def rmse(y: np.ndarray, guess: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(guess)) ** 2)))


def wilson(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Interval for a share. Unlike the simple formula it does not shrink to nothing at 45 of 45."""
    z = norm.ppf(0.5 + level / 2)
    p, d = hits / n, 1 + z**2 / n
    middle, half = (p + z**2 / (2 * n)) / d, z / d * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return float(max(0.0, middle - half)), float(min(1.0, middle + half))


def match_clusters(y: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    """Gives every cluster at most one class so that most points fit. Returns the class (-1: none) and accuracy."""
    names = np.unique(labels)
    table = np.array([[np.sum((labels == c) & (y == k)) for k in np.unique(y)] for c in names])
    rows, columns = linear_sum_assignment(-table)
    chosen = dict(zip(names[rows].tolist(), np.unique(y)[columns].tolist(), strict=True))
    matched = np.array([chosen.get(int(c), -1) for c in labels])
    return matched, accuracy(y, matched)
