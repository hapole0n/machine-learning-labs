"""Lab 7: k-means, hierarchical clustering and principal components."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .neighbours import square_distances


@dataclass(frozen=True)
class KMeans:
    labels: np.ndarray
    centres: np.ndarray
    wcss: float
    path: tuple[np.ndarray, ...]  # centres before every step


def spread_start(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: every next centre is a point drawn with a chance proportional to its squared distance."""
    centres = [X[rng.integers(len(X))]]
    while len(centres) < k:
        d = square_distances(X, np.array(centres)).min(axis=1)
        centres.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(centres)


def kmeans(X: np.ndarray, start: np.ndarray, steps: int = 300) -> KMeans:
    """Lloyd's steps from given centres until no point changes its cluster. An empty cluster keeps its centre."""
    centres, labels, path = np.array(start, float), None, []
    for _ in range(steps):
        path.append(centres.copy())
        new = square_distances(X, centres).argmin(axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        centres = np.array(
            [X[labels == j].mean(axis=0) if np.any(labels == j) else centres[j] for j in range(len(start))]
        )
    wcss = float(np.sum((X - centres[labels]) ** 2))
    return KMeans(labels, centres, wcss, tuple(path))


def best_kmeans(X: np.ndarray, k: int, starts: int, seed: int = 0) -> tuple[KMeans, np.ndarray]:
    """The best of many starts and the error of every start."""
    rng = np.random.default_rng(seed)
    runs = [kmeans(X, spread_start(X, k, rng)) for _ in range(starts)]
    errors = np.array([r.wcss for r in runs])
    return runs[int(errors.argmin())], errors


def linkage(X: np.ndarray, method: str = "ward") -> np.ndarray:
    """Joins the two closest clusters until one is left. Rows as in scipy: cluster, cluster, distance, size.

    Distances to a joined cluster follow the formula of Lance and Williams.
    """
    n = len(X)
    D = square_distances(X, X) if method == "ward" else np.sqrt(square_distances(X, X))
    np.fill_diagonal(D, np.inf)
    size, name, rows = np.ones(n), np.arange(n), []
    for step in range(n - 1):
        i, j = sorted(np.unravel_index(D.argmin(), D.shape))
        d, a, b = D[i, j], size[i], size[j]
        if method == "ward":
            merged = ((a + size) * D[i] + (b + size) * D[j] - size * d) / (a + b + size)
        elif method == "average":
            merged = (a * D[i] + b * D[j]) / (a + b)
        elif method == "complete":
            merged = np.maximum(D[i], D[j])
        elif method == "single":
            merged = np.minimum(D[i], D[j])
        else:
            raise ValueError(f"unknown method {method!r}")
        merged[~np.isfinite(D[i]) | ~np.isfinite(D[j])] = np.inf
        D[i], D[:, i] = merged, merged
        D[j], D[:, j] = np.inf, np.inf
        rows.append([*sorted((name[i], name[j])), np.sqrt(d) if method == "ward" else d, a + b])
        size[i], name[i] = a + b, n + step
    return np.array(rows, float)


def cut(Z: np.ndarray, clusters: int) -> np.ndarray:
    """Labels after all but the last clusters - 1 joins, numbered in the order in which they appear."""
    n = len(Z) + 1
    member = {i: [i] for i in range(n)}
    for step, (a, b, *_) in enumerate(Z[: n - clusters]):
        member[n + step] = member.pop(int(a)) + member.pop(int(b))
    labels = np.empty(n, int)
    for c, rows in enumerate(sorted(member.values(), key=min)):
        labels[rows] = c
    return labels


@dataclass(frozen=True)
class Components:
    mean: np.ndarray
    axes: np.ndarray
    variance: np.ndarray

    @property
    def share(self) -> np.ndarray:
        return self.variance / self.variance.sum()

    def transform(self, X: np.ndarray, count: int | None = None) -> np.ndarray:
        return (X - self.mean) @ self.axes[:count].T


def pca(X: np.ndarray) -> Components:
    """Principal components. The largest number of every axis is made positive, so the signs are always the same."""
    mean = X.mean(axis=0)
    _, s, V = np.linalg.svd(X - mean, full_matrices=False)
    V = V * np.sign(V[np.arange(len(V)), np.abs(V).argmax(axis=1)])[:, None]
    return Components(mean, V, s**2 / (len(X) - 1))
