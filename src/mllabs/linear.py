"""Labs 3 and 4: least squares with its statistics, ridge, lasso, variance inflation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Fit:
    """Result of least squares. With a constant it is the first coefficient."""

    coef: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    r2: float
    leverage: np.ndarray
    studentised: np.ndarray
    constant: bool

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _design(X, self.constant) @ self.coef


def _design(X: np.ndarray, constant: bool) -> np.ndarray:
    X = np.asarray(X, float)
    X = X.reshape(len(X), -1)
    return np.column_stack([np.ones(len(X)), X]) if constant else X


def ols(X: np.ndarray, y: np.ndarray, constant: bool = True) -> Fit:
    """Ordinary least squares through the QR decomposition.

    Without a constant R2 compares with the answer 0, not with the mean, as statsmodels does. Such an R2 is usually
    much closer to one and cannot be compared with the usual one.
    """
    A = _design(X, constant)
    n, k = A.shape
    Q, R = np.linalg.qr(A)
    coef = np.linalg.solve(R, Q.T @ y)
    residual = y - A @ coef
    inverse = np.linalg.solve(R, np.eye(k))
    ss = residual @ residual
    se = np.sqrt(ss / (n - k) * np.sum(inverse**2, axis=1))
    t = coef / se
    total = np.sum((y - (np.mean(y) if constant else 0)) ** 2)
    h = np.sum(Q**2, axis=1)
    left_out = np.sqrt((ss - residual**2 / (1 - h)) / (n - k - 1))
    return Fit(
        coef,
        se,
        t,
        2 * stats.t.sf(np.abs(t), n - k),
        float(1 - ss / total),
        h,
        residual / (left_out * np.sqrt(1 - h)),
        constant,
    )


def outliers(fit: Fit, alpha: float = 0.05) -> np.ndarray:
    """Rows whose externally studentised residual is too large even after the Bonferroni correction."""
    n, k = len(fit.leverage), len(fit.coef)
    p = 2 * stats.t.sf(np.abs(fit.studentised), n - k - 1) * n
    return np.flatnonzero(p <= alpha)


def vif(X: np.ndarray, constant: bool = True) -> np.ndarray:
    """Variance inflation: 1 / (1 - R2) of every column explained by the others.

    constant=False repeats the lab: the auxiliary regressions have no constant, so a column with a large mean looks
    collinear although it is not.
    """
    return np.array([1 / (1 - ols(np.delete(X, j, axis=1), X[:, j], constant).r2) for j in range(X.shape[1])])


def ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Minimum of |y - Xb - c|2 + alpha |b|2. The constant c is not punished. Returns b and c."""
    mx, my = X.mean(axis=0), np.mean(y)
    U, s, V = np.linalg.svd(X - mx, full_matrices=False)
    coef = V.T @ (s / (s**2 + alpha) * (U.T @ (y - my)))
    return coef, float(my - mx @ coef)


def lasso(
    X: np.ndarray, y: np.ndarray, alpha: float, tol: float = 1e-10, steps: int = 10_000
) -> tuple[np.ndarray, float]:
    """Minimum of |y - Xb - c|2 / (2n) + alpha |b|1 by coordinate descent. Returns b and c."""
    mx, my = X.mean(axis=0), np.mean(y)
    Z, r = X - mx, y - my
    n = len(y)
    square = np.sum(Z**2, axis=0) / n
    b = np.zeros(X.shape[1])
    for _ in range(steps):
        biggest = 0.0
        for j in np.flatnonzero(square):
            old = b[j]
            rho = Z[:, j] @ r / n + square[j] * old
            b[j] = np.sign(rho) * max(abs(rho) - alpha, 0.0) / square[j]
            if b[j] != old:
                r = r - Z[:, j] * (b[j] - old)
                biggest = max(biggest, abs(b[j] - old) * np.sqrt(square[j]))
        if biggest < tol:
            break
    return b, float(my - mx @ b)
