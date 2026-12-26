"""A small neural network. It was not a part of the labs, it continues the logistic regression of lab 5."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Self

import numpy as np

from .logistic import softmax


class Network:
    """Layers with tanh, softmax at the end, trained with Adam on small batches. Input columns are used as they are.

    map_layer=True leaves the last hidden layer without tanh. With two neurons its output is a flat map of the data.
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (32,),
        epochs: int = 60,
        rate: float = 0.005,
        decay: float = 1e-3,
        batch: int = 32,
        seed: int = 0,
        map_layer: bool = False,
    ):
        self.hidden, self.epochs, self.rate, self.decay = tuple(hidden), epochs, rate, decay
        self.batch, self.seed, self.map_layer = batch, seed, map_layer

    def start(self, inputs: int, classes: int, rng: np.random.Generator) -> None:
        sizes = (inputs, *self.hidden, classes)
        self.W = [rng.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in pairwise(sizes)]
        self.b = [np.zeros(size) for size in sizes[1:]]

    def layers(self, X: np.ndarray) -> list[np.ndarray]:
        """Output of every layer: the input first, the scores of the classes last."""
        out = [np.asarray(X, float)]
        for i, (W, b) in enumerate(zip(self.W, self.b, strict=True)):
            z = out[-1] @ W + b
            out.append(np.tanh(z) if self._bends(i) else z)
        return out

    def _bends(self, i: int) -> bool:
        """Does layer number i end with tanh? The scores of the classes and a map layer do not."""
        return i < len(self.W) - (2 if self.map_layer else 1)

    def loss_and_gradient(self, X: np.ndarray, target: np.ndarray) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Mean log loss plus decay / 2 * |W|2, and its derivatives from backpropagation."""
        out = self.layers(X)
        P = softmax(out[-1])
        loss = -np.mean(np.log(np.maximum(np.sum(P * target, axis=1), 1e-300)))
        loss += self.decay / 2 * sum(np.sum(W**2) for W in self.W)
        error = (P - target) / len(X)
        dW, db = [], []
        for i in range(len(self.W) - 1, -1, -1):
            dW.insert(0, out[i].T @ error + self.decay * self.W[i])
            db.insert(0, error.sum(axis=0))
            if i:
                error = error @ self.W[i].T * ((1 - out[i] ** 2) if self._bends(i - 1) else 1)
        return float(loss), dW, db

    def fit(self, X: np.ndarray, y: np.ndarray, watch: Callable[[int, Network], None] | None = None) -> Self:
        """watch(step, network) is called at the start and after every batch, for films and curves."""
        rng = np.random.default_rng(self.seed)
        self.classes, codes = np.unique(y, return_inverse=True)
        target = np.eye(len(self.classes))[codes]
        self.start(X.shape[1], len(self.classes), rng)
        weights = self.W + self.b
        m, v = [np.zeros_like(w) for w in weights], [np.zeros_like(w) for w in weights]
        step = 0
        if watch:
            watch(0, self)
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            for k in range(0, len(X), self.batch):
                rows = order[k : k + self.batch]
                _, dW, db = self.loss_and_gradient(X[rows], target[rows])
                step += 1
                for w, g, a, c in zip(weights, dW + db, m, v, strict=True):
                    a += 0.1 * (g - a)
                    c += 0.001 * (g**2 - c)
                    w -= self.rate * (a / (1 - 0.9**step)) / (np.sqrt(c / (1 - 0.999**step)) + 1e-8)
                if watch:
                    watch(step, self)
        return self

    def probabilities(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.layers(X)[-1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[self.layers(X)[-1].argmax(axis=1)]
