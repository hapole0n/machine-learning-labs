"""Data sets that come with scikit-learn or statsmodels. Nothing is downloaded, no file of the course is used."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn import datasets

SPECIES = ("setosa", "versicolor", "virginica")
WRITERS = 13  # number of people behind load_digits, from its description


@dataclass(frozen=True)
class Data:
    """Features, labels or a measured target, and names for both."""

    name: str
    X: np.ndarray
    y: np.ndarray
    features: tuple[str, ...]
    classes: tuple[str, ...] = ()


def iris(petals: bool = False) -> Data:
    """150 flowers, three species. petals=True keeps the length and the width of the petal, as in lab 6."""
    d = datasets.load_iris()
    columns = [2, 3] if petals else [0, 1, 2, 3]
    names = ("sepal length", "sepal width", "petal length", "petal width")
    return Data("iris", d.data[:, columns], d.target, tuple(names[i] for i in columns), SPECIES)


def wine() -> Data:
    """178 wines from three growers, 13 chemical measurements in very different units."""
    d = datasets.load_wine()
    return Data("wine", d.data, d.target, tuple(d.feature_names), ("grower 0", "grower 1", "grower 2"))


def cancer(columns: tuple[str, ...] | None = None) -> Data:
    """569 tumours, 30 measurements of cell nuclei. Label 1 is benign, as in scikit-learn."""
    d = datasets.load_breast_cancer()
    names = tuple(str(n) for n in d.feature_names)
    index = list(range(len(names))) if columns is None else [names.index(c) for c in columns]
    return Data("breast cancer", d.data[:, index], d.target, tuple(names[i] for i in index), ("malignant", "benign"))


def digits() -> Data:
    """1797 handwritten digits, 8 x 8 pixels, scaled to 0..1."""
    d = datasets.load_digits()
    return Data("digits", d.data / 16.0, d.target, tuple(d.feature_names), tuple("0123456789"))


def digit_blocks(n: int = 1797, blocks: int = WRITERS) -> np.ndarray:
    """Number of the consecutive block of every digit.

    The file does not say who wrote a digit. It says that 13 people did, and the digits stand in the order in which they
    were collected. Consecutive blocks are therefore only an approximation of the writers.
    """
    return np.arange(n) * blocks // n


def diabetes() -> Data:
    """442 patients, ten measurements in their own units, target: progression of the disease after a year."""
    d = datasets.load_diabetes(scaled=False)
    return Data("diabetes", d.data, d.target, tuple(d.feature_names))


def co2() -> np.ndarray:
    """Monthly means of carbon dioxide at Mauna Loa in ppm, April 1958 to December 2001. Gaps are filled linearly."""
    import statsmodels.api as sm

    monthly = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    return monthly["1958-04":].to_numpy()


def s_curve(hours: np.ndarray) -> np.ndarray:
    """An invented curve in the shape of the second data set of lab 3: test points against hours of study."""
    return 20 + 72 / (1 + np.exp(-(np.asarray(hours, float) - 6.5) / 1.3))
