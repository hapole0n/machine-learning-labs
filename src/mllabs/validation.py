"""How a result is measured: folds, repeated cross validation, choice inside the folds, intervals."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from scipy.stats import t as student

Fold = tuple[np.ndarray, np.ndarray]


def random_split(n: int, test: int, rng: np.random.Generator) -> Fold:
    """One split like in the labs: `test` cases are drawn without looking at the classes."""
    order = rng.permutation(n)
    return order[test:], order[:test]


def stratified_folds(y: np.ndarray, folds: int, rng: np.random.Generator) -> Iterator[Fold]:
    """Folds in which every class has its share."""
    part = np.empty(len(y), int)
    shift = 0
    for c in np.unique(y):
        index = rng.permutation(np.flatnonzero(y == c))
        part[index] = (np.arange(len(index)) + shift) % folds
        shift += len(index)
    for k in range(folds):
        yield np.flatnonzero(part != k), np.flatnonzero(part == k)


def random_folds(n: int, folds: int, rng: np.random.Generator) -> Iterator[Fold]:
    part = rng.permutation(np.arange(n) % folds)
    for k in range(folds):
        yield np.flatnonzero(part != k), np.flatnonzero(part == k)


def group_folds(groups: np.ndarray, folds: int | None = None) -> Iterator[Fold]:
    """A group is never on both sides. Without `folds` every group is left out once."""
    names = np.unique(groups)
    for held in np.array_split(names, folds or len(names)):
        test = np.isin(groups, held)
        yield np.flatnonzero(~test), np.flatnonzero(test)


def repeated_folds(y: np.ndarray, folds: int, repeats: int, seed: int = 0) -> list[Fold]:
    rng = np.random.default_rng(seed)
    return [f for _ in range(repeats) for f in stratified_folds(y, folds, rng)]


def corrected_interval(scores: Sequence[float], test_share: float, level: float = 0.95) -> tuple[float, float]:
    """Interval for the mean of repeated cross validation.

    The folds share training data, so their scores are not independent and the usual interval is too narrow. The
    variance is enlarged as proposed by Nadeau and Bengio (2003): 1/n becomes 1/n + test/train.
    """
    s = np.asarray(scores, float)
    n = len(s)
    half = student.ppf(0.5 + level / 2, n - 1) * np.sqrt(s.var(ddof=1) * (1 / n + test_share / (1 - test_share)))
    return float(s.mean() - half), float(s.mean() + half)


def mean_interval(scores: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    """The usual interval for independent values, for example one score per block of writers."""
    s = np.asarray(scores, float)
    half = student.ppf(0.5 + level / 2, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s))
    return float(s.mean() - half), float(s.mean() + half)


def score_folds(make: Callable[[], object], X: np.ndarray, y: np.ndarray, folds: Sequence[Fold]) -> np.ndarray:
    """Accuracy on every fold for one fixed model."""
    return np.array([np.mean(make().fit(X[a], y[a]).predict(X[b]) == y[b]) for a, b in folds])


def choose(candidates: dict, X: np.ndarray, y: np.ndarray, folds: Sequence[Fold]):
    """Name of the candidate with the best mean on the folds. The first of equals wins: put the simpler ones first."""
    means = {name: score_folds(make, X, y, folds).mean() for name, make in candidates.items()}
    return max(means, key=means.get)


def nested(
    candidates: dict, X: np.ndarray, y: np.ndarray, outer: Sequence[Fold], inner: Callable[[np.ndarray], Sequence[Fold]]
) -> tuple[np.ndarray, list]:
    """Outer folds measure, inner folds choose. The test part of an outer fold never takes part in the choice.

    `inner` gets the row numbers of the outer training part and returns folds over them.
    """
    scores, picks = [], []
    for a, b in outer:
        name = next(iter(candidates)) if len(candidates) == 1 else choose(candidates, X[a], y[a], inner(a))
        scores.append(np.mean(candidates[name]().fit(X[a], y[a]).predict(X[b]) == y[b]))
        picks.append(name)
    return np.array(scores), picks
