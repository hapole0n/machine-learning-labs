"""Lab 6: autocorrelation of a series and forecasts that are tested on months the model has not seen."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def acf(x: np.ndarray, lags: int) -> np.ndarray:
    """Autocorrelation for the lags 0..lags."""
    z = np.asarray(x, float) - np.mean(x)
    return np.array([z[k:] @ z[: len(z) - k] for k in range(lags + 1)]) / (z @ z)


def pacf(x: np.ndarray, lags: int) -> np.ndarray:
    """Partial autocorrelation from the Yule-Walker equations, solved by the recursion of Durbin and Levinson."""
    r = acf(x, lags)
    out, phi = [1.0], np.zeros(0)
    for k in range(1, lags + 1):
        last = (r[k] - phi @ r[k - 1 : 0 : -1]) / (1 - phi @ r[1:k])
        phi = np.r_[phi - last * phi[::-1], last]
        out.append(last)
    return np.array(out)


def durbin_watson(residual: np.ndarray) -> float:
    """Close to 2: neighbouring residuals are not correlated."""
    return float(np.sum(np.diff(residual) ** 2) / np.sum(residual**2))


def last_year_again(x: np.ndarray, steps: int, season: int = 12) -> np.ndarray:
    """Baseline: the last year once more, moved by the growth between the last two years."""
    growth = x[-season:].mean() - x[-2 * season : -season].mean()
    ahead = np.arange(steps)
    return x[-season:][ahead % season] + growth * (ahead // season + 1)


def rolling_errors(x: np.ndarray, forecast: Callable, first: int, every: int, steps: int = 12) -> np.ndarray:
    """RMSE of forecasts from several starting months. The forecast sees only the months before its start."""
    starts = range(first, len(x) - steps + 1, every)
    return np.array([np.sqrt(np.mean((forecast(x[:s], steps) - x[s : s + steps]) ** 2)) for s in starts])
