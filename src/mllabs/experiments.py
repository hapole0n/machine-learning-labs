"""The experiments behind every number of the README. Each function returns a dictionary that goes to results.json."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable
from functools import partial

import numpy as np

from . import data, metrics, validation
from .cluster import best_kmeans, cut, linkage, pca
from .linear import lasso, ols, ridge, vif
from .logistic import Logistic
from .neighbours import Neighbours
from .network import Network
from .prepare import Standardise, powers
from .series import durbin_watson, last_year_again, rolling_errors
from .svm import SVM
from .tree import Tree


class Pipeline:
    """Scales with the parameters of the training part, then fits the model."""

    def __init__(self, model: object, scale: bool = True):
        self.model, self.scale = model, scale

    def fit(self, X, y):
        if self.scale:
            self.scaler = Standardise().fit(X)
            X = self.scaler.transform(X)
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X) if self.scale else X)


class Majority:
    """Baseline: always the most frequent class."""

    def fit(self, X, y):
        values, counts = np.unique(y, return_counts=True)
        self.answer = values[counts.argmax()]
        return self

    def predict(self, X):
        return np.full(len(X), self.answer)


def _pack(scores: np.ndarray, interval: tuple[float, float], top: float = 1.0) -> dict:
    """Mean and interval. An accuracy cannot be larger than one, errors get top=inf."""
    return {"mean": float(np.mean(scores)), "low": interval[0], "high": min(interval[1], top), "folds": len(scores)}


def lab2() -> dict:
    """Does scaling matter, and does it matter that the scaler has seen the test part?"""
    d = data.wine()
    folds = validation.repeated_folds(d.y, 5, 20)
    everything = Standardise().fit(d.X).transform(d.X)
    models = {"5 neighbours": Neighbours, "SVM": SVM, "logistic regression": Logistic, "tree": Tree}
    out = {}
    for name, make in models.items():
        rows = {
            "raw": validation.score_folds(make, d.X, d.y, folds),
            "scaled": validation.score_folds(lambda make=make: Pipeline(make()), d.X, d.y, folds),
            "scaler saw the test": validation.score_folds(make, everything, d.y, folds),
        }
        out[name] = {k: _pack(s, validation.corrected_interval(s, 0.2)) for k, s in rows.items()}
    return {"data": "wine, 178 bottles", "folds": "5 folds, 20 times", "accuracy": out}


def lab3(points: int = 13, repeats: int = 1000, degrees: int = 8) -> dict:
    """Which degree of a polynomial? Chosen on the training points it is always the highest one."""
    d = data.iris(petals=True)
    x, y = d.X[:, 0], d.X[:, 1]
    rng = np.random.default_rng(0)
    inside, left_out, outside = (np.empty((repeats, degrees)) for _ in range(3))
    for r in range(repeats):
        a, b = validation.random_split(150, 150 - points, rng)
        # no forecasts outside of the measured lengths, there every polynomial of a high degree explodes
        b = b[(x[b] >= x[a].min()) & (x[b] <= x[a].max())]
        z = (x - x[a].mean()) / x[a].std()
        for k in range(1, degrees + 1):
            Q, R = np.linalg.qr(np.vander(z[a], k + 1))
            guess = Q @ (Q.T @ y[a])
            coef = np.linalg.lstsq(R, Q.T @ y[a], rcond=None)[0]
            h = np.minimum(np.sum(Q**2, axis=1), 1 - 1e-9)
            inside[r, k - 1] = metrics.r2(y[a], guess)
            left_out[r, k - 1] = np.sqrt(np.mean(((y[a] - guess) / (1 - h)) ** 2))
            outside[r, k - 1] = metrics.rmse(y[b], np.vander(z[b], k + 1) @ coef)
    rows = np.arange(repeats)
    by_training, by_left_out = inside.argmax(axis=1), left_out.argmin(axis=1)
    return {
        "data": f"iris, width of the petal from its length, {points} random flowers",
        "repeats": repeats,
        "r2_on_the_training_points": np.median(inside, axis=0).tolist(),
        "error_on_other_flowers_cm": np.median(outside, axis=0).tolist(),
        "error_quartiles_cm": np.quantile(outside, [0.25, 0.75], axis=0).T.tolist(),
        "chosen_by_training_r2": {
            "median_degree": float(np.median(by_training) + 1),
            "median_error_cm": float(np.median(outside[rows, by_training])),
        },
        "chosen_by_leaving_one_out": {
            "median_degree": float(np.median(by_left_out) + 1),
            "median_error_cm": float(np.median(outside[rows, by_left_out])),
        },
    }


def lab4(draws: int = 200) -> dict:
    """R2 without a constant, collinearity, and the comparison of ridge and lasso on columns that were not scaled."""
    d = data.diabetes()
    with_constant, without = ols(d.X, d.y), ols(d.X, d.y, constant=False)
    inflation, wrong = vif(d.X), vif(d.X, constant=False)
    keep = list(range(10))
    while vif(d.X[:, keep]).max() > 10:
        keep.pop(int(vif(d.X[:, keep]).argmax()))

    def line(coef_and_constant, X):
        coef, constant = coef_and_constant
        return X @ coef + constant

    models: dict[str, Callable] = {
        "always the mean": lambda X, y, T: np.full(len(T), y.mean()),
        "least squares": lambda X, y, T: ols(X, y).predict(T),
        "least squares without a constant": lambda X, y, T: ols(X, y, constant=False).predict(T),
        "least squares, VIF at most 10": lambda X, y, T: ols(X[:, keep], y).predict(T[:, keep]),
        "ridge, alpha 10": lambda X, y, T: line(ridge(X, y, 10.0), T),
        "lasso, alpha 1": lambda X, y, T: line(lasso(X, y, 1.0, tol=1e-6), T),
    }
    rng = np.random.default_rng(0)
    folds = [f for _ in range(20) for f in validation.random_folds(len(d.y), 5, rng)]
    errors = {}
    for name, model in models.items():
        s = []
        for a, b in folds:
            scaler = Standardise().fit(d.X[a]) if "without" not in name else None
            X, T = (scaler.transform(d.X[a]), scaler.transform(d.X[b])) if scaler else (d.X[a], d.X[b])
            s.append(metrics.rmse(d.y[b], model(X, d.y[a], T)))
        errors[name] = _pack(np.array(s), validation.corrected_interval(s, 0.2), top=np.inf)
    return {
        "data": "diabetes, 442 patients, ten measurements",
        "folds": "5 folds, 20 times",
        "r2_with_constant": with_constant.r2,
        "r2_without_constant_as_printed": without.r2,
        "r2_without_constant_against_the_mean": metrics.r2(d.y, without.predict(d.X)),
        "vif": dict(zip(d.features, inflation.tolist(), strict=True)),
        "vif_without_constant": dict(zip(d.features, wrong.tolist(), strict=True)),
        "columns_with_vif_at_most_10": [d.features[i] for i in keep],
        "rmse": errors,
        "powers_up_to_49": _powers_up_to_49(draws),
    }


def _powers_up_to_49(draws: int) -> dict:
    """13 invented points on a known curve, ten for training, like in the lab. Error against the curve itself."""
    from sklearn.linear_model import Lasso, Ridge

    hours = np.r_[0.5, np.arange(1, 13)]
    grid = np.linspace(0.5, 12, 200)
    rng = np.random.default_rng(0)
    errors = {k: [] for k in ("ridge, raw", "lasso, raw", "ridge, scaled", "lasso, scaled", "plain cubic")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(draws):
            a = np.sort(rng.permutation(13)[:10])
            y = data.s_curve(hours[a]) + rng.normal(0, 2, 10)
            X, T = powers(hours[a], 49), powers(grid, 49)
            s = Standardise().fit(X)
            for name, make in (("ridge", Ridge), ("lasso", Lasso)):
                for scale, A, B in (("raw", X, T), ("scaled", s.transform(X), s.transform(T))):
                    guess = make(alpha=0.001).fit(A, y).predict(B)
                    errors[f"{name}, {scale}"].append(metrics.rmse(data.s_curve(grid), guess))
            cubic = np.polyval(np.polyfit(hours[a], y, 3), grid)
            errors["plain cubic"].append(metrics.rmse(data.s_curve(grid), cubic))
    return {
        "draws": draws,
        "median_error_points": {k: float(np.median(v)) for k, v in errors.items()},
        "quartiles": {k: np.quantile(v, [0.25, 0.75]).tolist() for k, v in errors.items()},
    }


def lab5() -> dict:
    """Curved border of a logistic regression with different C, and trees of different depth."""
    d = data.cancer(("mean radius", "mean texture"))
    folds = validation.repeated_folds(d.y, 5, 10)

    class Curved:
        def __init__(self, C, degree=6):
            self.C, self.degree = C, degree

        def fit(self, X, y):
            self.first = Standardise().fit(X)
            P = powers(self.first.transform(X), self.degree)
            self.second = Standardise().fit(P)
            self.model = Logistic(self.C).fit(self.second.transform(P), y)
            return self

        def predict(self, X):
            return self.model.predict(self.second.transform(powers(self.first.transform(X), self.degree)))

    border = {}
    for name, make in {
        "straight line, C = 1": partial(Curved, 1.0, 1),
        "degree 6, C = 0.002": partial(Curved, 0.002),
        "degree 6, C = 1": partial(Curved, 1.0),
        "degree 6, C = 10000": partial(Curved, 10_000.0),
    }.items():
        s = validation.score_folds(make, d.X, d.y, folds)
        trained = float(np.mean([np.mean(make().fit(d.X[a], d.y[a]).predict(d.X[a]) == d.y[a]) for a, _ in folds]))
        border[name] = {"training": trained, **_pack(s, validation.corrected_interval(s, 0.2))}
    f = data.iris()
    folds = validation.repeated_folds(f.y, 5, 20)
    depth = {}
    for k in (1, 2, 3, 4, None):
        s = validation.score_folds(partial(Tree, k), f.X, f.y, folds)
        fits = [Tree(k).fit(f.X[a], f.y[a]) for a, _ in folds]
        trained = float(np.mean([np.mean(t.predict(f.X[a]) == f.y[a]) for t, (a, _) in zip(fits, folds, strict=True)]))
        depth["no limit" if k is None else str(k)] = {
            "training": trained,
            "leaves": float(np.mean([sum(n.leaf for n in t.nodes()) for t in fits])),
            **_pack(s, validation.corrected_interval(s, 0.2)),
        }
    return {
        "border": {
            "data": "breast cancer, mean radius and texture, 569 tumours",
            "folds": "5 folds, 10 times",
            **border,
        },
        "tree_depth": {"data": "iris, four measurements", "folds": "5 folds, 20 times", **depth},
    }


LAB6 = {
    "SVM linear, C = 1": lambda: Pipeline(SVM(1.0, "linear")),
    "SVM rbf, C = 0.01": lambda: Pipeline(SVM(0.01)),
    "SVM rbf, C = 1": lambda: Pipeline(SVM(1.0)),
    "SVM rbf, C = 10": lambda: Pipeline(SVM(10.0)),
    "SVM rbf, C = 100": lambda: Pipeline(SVM(100.0)),
    "7 neighbours": lambda: Pipeline(Neighbours(7)),
    "5 neighbours": lambda: Pipeline(Neighbours(5)),
    "1 neighbour": lambda: Pipeline(Neighbours(1)),
}


def lab6_splits(splits: int = 2000) -> dict:
    """The lab had one split with 45 test flowers and chose K and C on it. The same with many other splits."""
    from sklearn.model_selection import train_test_split

    d = data.iris(petals=True)
    a, b = train_test_split(np.arange(150), test_size=0.3, random_state=0)
    of_the_lab = {n: int(np.sum(m().fit(d.X[a], d.y[a]).predict(d.X[b]) == d.y[b])) for n, m in LAB6.items()}
    rng = np.random.default_rng(0)
    right = np.empty((splits, len(LAB6)), int)
    for r in range(splits):
        a, b = validation.random_split(150, 45, rng)
        right[r] = [np.sum(m().fit(d.X[a], d.y[a]).predict(d.X[b]) == d.y[b]) for m in LAB6.values()]
    outer = validation.repeated_folds(d.y, 5, 10, seed=1)
    honest, picks = validation.nested(
        LAB6, d.X, d.y, outer, lambda rows: validation.repeated_folds(d.y[rows], 5, 2, seed=2)
    )
    return {
        "data": "iris, length and width of the petal, 105 flowers for training and 45 for the test",
        "splits": splits,
        "models": {
            name: {
                "right_in_the_lab_of_45": of_the_lab[name],
                "interval_of_the_lab_result": metrics.wilson(of_the_lab[name], 45),
                "mean": float(right[:, i].mean() / 45),
                "middle_95_percent": (np.quantile(right[:, i], [0.025, 0.975]) / 45).tolist(),
                "share_of_splits_with_45_of_45": float(np.mean(right[:, i] == 45)),
            }
            for i, name in enumerate(LAB6)
        },
        "histogram_5_neighbours": np.bincount(right[:, list(LAB6).index("5 neighbours")], minlength=46).tolist(),
        "best_of_eight_on_the_test": {
            "mean": float(right.max(axis=1).mean() / 45),
            "share_of_splits_with_45_of_45": float(np.mean(right.max(axis=1) == 45)),
        },
        "chosen_inside_the_training_part": {
            **_pack(honest, validation.corrected_interval(honest, 0.2)),
            "choices": dict(Counter(picks).most_common()),
        },
    }


class Arima:
    """Forecast from an ARIMA model of the logarithm, fitted by statsmodels. Counts the fits that did not converge."""

    def __init__(self, order: tuple, seasonal: tuple = (0, 0, 0, 0), limit: int = 100):
        self.order, self.seasonal, self.limit = order, seasonal, limit
        self.fits, self.unfinished = 0, 0

    def __call__(self, past: np.ndarray, steps: int) -> np.ndarray:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        fit = SARIMAX(np.log(past), order=self.order, seasonal_order=self.seasonal).fit(disp=0, maxiter=self.limit)
        self.fits += 1
        self.unfinished += not fit.mle_retvals["converged"]
        return np.exp(fit.forecast(steps))


def lab6_series() -> dict:
    """The ARIMA(3,1,2) that won in the lab, on carbon dioxide, tested on years that it has not seen."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    x = data.co2()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        residual = SARIMAX(np.log(x), order=(3, 1, 2)).fit(disp=0, maxiter=100).resid
        orders = {
            "ARIMA(3,1,2), as in the lab": ((3, 1, 2),),
            "seasonal ARIMA(0,1,1)(0,1,1)12": ((0, 1, 1), (0, 1, 1, 12)),
        }
        rules = {name: Arima(*order) for name, order in orders.items()}
        errors = {
            name: rolling_errors(x, f, 120, 24)
            for name, f in {"last year again plus growth": last_year_again, **rules}.items()
        }
        longer = {name: Arima(*order, limit=1000) for name, order in orders.items()}
        convergence = {
            name: {
                "fits": rules[name].fits,
                "not_converged_after_100_steps": rules[name].unfinished,
                "rmse_ppm_with_1000_steps": float(rolling_errors(x, f, 120, 24).mean()),
                "not_converged_after_1000_steps": f.unfinished,
            }
            for name, f in longer.items()
        }
    return {
        "data": "CO2 at Mauna Loa, 525 months from April 1958 to December 2001",
        "test": "the next 12 months from every second year, always after the months used for the fit",
        "rmse_ppm": {
            k: {"mean": float(e.mean()), "largest": float(e.max()), "starts": len(e)} for k, e in errors.items()
        },
        "each_start": {k: e.tolist() for k, e in errors.items()},
        "convergence": convergence,
        "inside_the_sample": {
            "rmse_of_the_logarithm": metrics.rmse(residual, 0 * residual),
            "rmse_without_the_first_month": metrics.rmse(residual[1:], 0 * residual[1:]),
            "durbin_watson": durbin_watson(residual),
            "durbin_watson_without_the_first_month": durbin_watson(residual[1:]),
        },
    }


# WCSS for K = 1..9 from coursework/lab7, one start each
LAB7_WCSS = (450.00, 190.47, 119.14, 98.39, 76.22, 63.57, 54.28, 51.21, 40.18)


def lab7(starts: int = 200) -> dict:
    """Restarts of k-means, the number of clusters, four sets of columns, linkages, principal components."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    d = data.iris()
    three = Standardise().fit(d.X[:, :3]).transform(d.X[:, :3])
    elbow = {}
    for k in range(1, 10):
        best, errors = best_kmeans(three, k, starts)
        elbow[str(k)] = {
            "lab": LAB7_WCSS[k - 1],
            "best": best.wcss,
            "median_start": float(np.median(errors)),
            "share_of_starts_within_1_percent": float(np.mean(errors <= best.wcss * 1.01)),
            "silhouette": float(silhouette_score(three, best.labels)) if k > 1 else None,
        }
    columns = {"sepals": [0, 1], "petals": [2, 3], "three columns of the lab": [0, 1, 2], "all four": [0, 1, 2, 3]}
    sets = {}
    for name, c in columns.items():
        X = Standardise().fit(d.X[:, c]).transform(d.X[:, c])
        labels = best_kmeans(X, 3, starts)[0].labels
        sets[name] = {
            "accuracy": metrics.match_clusters(d.y, labels)[1],
            "adjusted_rand": float(adjusted_rand_score(d.y, labels)),
        }
    links = {}
    for m in ("ward", "complete", "average", "single"):
        labels = cut(linkage(three, m), 3)
        links[m] = {"accuracy": metrics.match_clusters(d.y, labels)[1], "sizes": np.bincount(labels).tolist()}
    return {
        "data": "iris, standardised",
        "starts": starts,
        "elbow": elbow,
        "columns": sets,
        "linkage": links,
        "pca_share": pca(Standardise().fit(d.X).transform(d.X)).share.tolist(),
        "pca_share_without_scaling": pca(d.X).share.tolist(),
    }


def candidates(scale: bool) -> dict[str, dict[str, Callable]]:
    """Models of the comparison with the settings between which the inner folds choose, the simplest first."""

    def wrap(make):
        return lambda: Pipeline(make(), scale)

    return {
        "always the largest class": {"fixed": Majority},
        "tree": {f"depth {k}": wrap(partial(Tree, k)) for k in (2, 4, 8, None)},
        "nearest neighbours": {f"K = {k}": wrap(partial(Neighbours, k)) for k in (15, 9, 5, 3, 1)},
        "logistic regression": {f"C = {c}": wrap(partial(Logistic, c)) for c in (0.01, 0.1, 1.0, 10.0)},
        "neural network, 32 neurons": {"fixed": wrap(partial(Network, (32,), 60))},
        "SVM rbf": {f"C = {c}": wrap(partial(SVM, c)) for c in (0.1, 1.0, 10.0, 100.0)},
    }


def models() -> dict:
    """All classifiers on iris, wine and breast cancer. Settings are chosen inside the training part of every fold."""
    out = {}
    for load in (data.iris, data.wine, data.cancer):
        d = load()
        outer = validation.repeated_folds(d.y, 5, 5)
        table = {}
        for name, grid in candidates(True).items():
            s, picks = validation.nested(
                grid, d.X, d.y, outer, lambda rows, d=d: validation.repeated_folds(d.y[rows], 5, 1, seed=1)
            )
            table[name] = {
                **_pack(s, validation.corrected_interval(s, 0.2)),
                "choices": dict(Counter(picks).most_common()),
            }
        out[d.name] = {"cases": len(d.y), "folds": "5 folds, 5 times", "models": table}
    return out


def writers() -> dict:
    """Digits: random folds put pictures of one person on both sides. Folds of consecutive blocks mostly do not."""
    d = data.digits()
    blocks = data.digit_blocks()
    rng = np.random.default_rng(0)
    out = {}
    for name, grid in candidates(False).items():
        row = {}
        for kind, groups in (("random", rng.permutation(blocks)), ("blocks", blocks)):
            outer = list(validation.group_folds(groups))
            s, picks = validation.nested(
                grid, d.X, d.y, outer, lambda rows, g=groups: list(validation.group_folds(g[rows], 4))
            )
            row[kind] = {
                **_pack(s, validation.corrected_interval(s, 1 / data.WRITERS)),
                "each_fold": s.tolist(),
                "choices": dict(Counter(picks).most_common()),
            }
        out[name] = row
    return {
        "data": "1797 digits of 13 people, 13 folds of 138 or 139 pictures",
        "blocks": "consecutive pictures, an approximation: the file does not say who wrote a digit",
        "models": out,
    }


def film_network(seed: int = 4) -> Network:
    """The network of the first film: two neurons in the last hidden layer. The seed was chosen for a readable map."""
    return Network((64, 32, 2), epochs=60, rate=0.003, decay=1e-3, seed=seed, map_layer=True)


def film_digits() -> tuple[data.Data, np.ndarray, np.ndarray]:
    """Digits, rows for training (the first ten blocks) and for the test (the last three)."""
    blocks = data.digit_blocks()
    return data.digits(), np.flatnonzero(blocks < 10), np.flatnonzero(blocks >= 10)


def film_map(seeds: int = 20) -> dict:
    """The network of the first film with 20 different starts."""
    d, train, test = film_digits()
    right = [
        int(np.sum(film_network(s).fit(d.X[train], d.y[train]).predict(d.X[test]) == d.y[test])) for s in range(seeds)
    ]
    return {
        "test_pictures": len(test),
        "right_in_the_film": right[4],
        "right_of_each_start": right,
        "mean": float(np.mean(right) / len(test)),
        "lowest": min(right) / len(test),
        "highest": max(right) / len(test),
    }


EXPERIMENTS: dict[str, Callable[[], dict]] = {
    "lab2": lab2,
    "lab3": lab3,
    "lab4": lab4,
    "lab5": lab5,
    "lab6": lab6_splits,
    "lab6-series": lab6_series,
    "lab7": lab7,
    "models": models,
    "writers": writers,
    "film-map": film_map,
}
