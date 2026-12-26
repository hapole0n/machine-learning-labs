"""Lab 5: logistic regression for two or more classes, fitted by Newton's method."""

from __future__ import annotations

from typing import Self

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Logistic:
    """Minimum of |w|2 / 2 + C * (sum of the log losses), the same function as in scikit-learn. The constant is free."""

    def __init__(self, C: float = 1.0, steps: int = 100, tol: float = 1e-10):
        self.C, self.steps, self.tol = C, steps, tol

    def _probabilities(self, A: np.ndarray, W: np.ndarray) -> np.ndarray:
        scores = A @ W
        return softmax(np.column_stack([np.zeros(len(A)), scores]) if self.binary else scores)

    def _loss(self, A: np.ndarray, target: np.ndarray, W: np.ndarray) -> float:
        p = np.sum(self._probabilities(A, W) * target, axis=1)
        return float(0.5 * np.sum(W[1:] ** 2) - self.C * np.sum(np.log(np.maximum(p, 1e-300))))

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        self.classes, codes = np.unique(y, return_inverse=True)
        k = len(self.classes)
        self.binary = k == 2
        A = np.column_stack([np.ones(len(X)), X])
        target = np.eye(k)[codes]
        first = 1 if self.binary else 0  # two classes need one row of weights
        d, m = A.shape[1], k - first
        W = np.zeros((d, m))
        punish = np.r_[0.0, np.ones(d - 1)]
        loss = self._loss(A, target, W)
        self.losses = [loss]
        for _ in range(self.steps):
            P = self._probabilities(A, W)[:, first:]
            gradient = punish[:, None] * W + self.C * A.T @ (P - target[:, first:])
            H = np.zeros((d * m, d * m))
            for i in range(m):
                for j in range(i, m):
                    weight = P[:, i] * ((i == j) - P[:, j])
                    block = self.C * (A * weight[:, None]).T @ A + (i == j) * np.diag(punish)
                    H[i * d : (i + 1) * d, j * d : (j + 1) * d] = block
                    H[j * d : (j + 1) * d, i * d : (i + 1) * d] = block.T
            # the constants of several classes may move together, therefore a least squares solution
            step = np.linalg.lstsq(H, gradient.T.ravel(), rcond=1e-12)[0].reshape(m, d).T
            size, decrease = 1.0, float(np.sum(gradient * step))
            while (new := self._loss(A, target, W - size * step)) > loss - 1e-4 * size * decrease and size > 1e-10:
                size /= 2
            W = W - size * step
            self.losses.append(new)
            done = decrease < self.tol
            loss = new
            if done:
                break
        self.constant, self.coef = W[0], W[1:]
        self._W = W
        return self

    def probabilities(self, X: np.ndarray) -> np.ndarray:
        return self._probabilities(np.column_stack([np.ones(len(X)), X]), self._W)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[self.probabilities(X).argmax(axis=1)]
