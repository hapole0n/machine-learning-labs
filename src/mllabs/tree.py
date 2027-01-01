"""Lab 5: a decision tree that asks one question about one column in every node."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np


def impurity(counts: np.ndarray, criterion: str = "entropy") -> np.ndarray:
    """Entropy in bits or Gini index of class counts, over the last axis."""
    total = np.maximum(counts.sum(axis=-1, keepdims=True), 1)
    p = counts / total
    if criterion == "gini":
        return 1 - np.sum(p**2, axis=-1)
    return -np.sum(p * np.log2(np.where(p > 0, p, 1)), axis=-1) + 0.0


@dataclass
class Node:
    counts: np.ndarray
    impurity: float
    depth: int
    feature: int = -1
    threshold: float = np.nan
    gain: float = 0.0
    left: Node | None = None
    right: Node | None = None

    @property
    def leaf(self) -> bool:
        return self.left is None


class Tree:
    """Takes the question with the largest drop of impurity. Among equals the first column and lowest threshold win."""

    def __init__(self, max_depth: int | None = None, criterion: str = "entropy", min_leaf: int = 1):
        self.max_depth, self.criterion, self.min_leaf = max_depth, criterion, min_leaf

    def _question(self, X: np.ndarray, codes: np.ndarray, node: Node) -> tuple[float, int, float]:
        best = (1e-12, -1, np.nan)
        n = len(codes)
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="stable")
            x = X[order, j]
            left = np.cumsum(np.eye(self.k)[codes[order]], axis=0)[:-1]
            n_left = np.arange(1, n)
            allowed = (x[1:] > x[:-1]) & (n_left >= self.min_leaf) & (n - n_left >= self.min_leaf)
            if not allowed.any():
                continue
            right = node.counts - left
            after = (n_left * impurity(left, self.criterion) + (n - n_left) * impurity(right, self.criterion)) / n
            gain = np.where(allowed, node.impurity - after, -np.inf)
            i = int(gain.argmax())
            if gain[i] > best[0] + 1e-12:
                best = (float(gain[i]), j, float((x[i] + x[i + 1]) / 2))
        return best

    def _grow(self, X: np.ndarray, codes: np.ndarray, depth: int) -> Node:
        counts = np.bincount(codes, minlength=self.k).astype(float)
        node = Node(counts, float(impurity(counts, self.criterion)), depth)
        if node.impurity == 0 or (self.max_depth is not None and depth >= self.max_depth):
            return node
        gain, j, threshold = self._question(X, codes, node)
        if j < 0:
            return node
        side = X[:, j] <= threshold
        node.feature, node.threshold, node.gain = j, threshold, gain
        node.left = self._grow(X[side], codes[side], depth + 1)
        node.right = self._grow(X[~side], codes[~side], depth + 1)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        self.classes, codes = np.unique(y, return_inverse=True)
        self.k = len(self.classes)
        self.root = self._grow(np.asarray(X, float), codes, 0)
        return self

    def nodes(self) -> list[Node]:
        """All nodes, level by level."""
        level, out = [self.root], []
        while level:
            out += level
            level = [child for node in level if not node.leaf for child in (node.left, node.right)]
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        answer = np.empty(len(X), int)

        def walk(node: Node, rows: np.ndarray) -> None:
            if node.leaf:
                answer[rows] = node.counts.argmax()
                return
            side = X[rows, node.feature] <= node.threshold
            walk(node.left, rows[side])
            walk(node.right, rows[~side])

        walk(self.root, np.arange(len(X)))
        return self.classes[answer]
