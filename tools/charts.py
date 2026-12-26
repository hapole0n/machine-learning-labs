"""Draws the charts of the README from results.json: python tools/charts.py"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "style"))

from wykres import GRAY, NAVY, RED, TEAL, okno, plt

from mllabs import data
from mllabs.experiments import _arima
from mllabs.series import last_year_again

ROOT = HERE.parent
ASSETS = ROOT / "docs" / "assets"
R = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))


def compared() -> None:
    """Four data sets, six models, intervals."""
    sets = {k: v["models"] for k, v in R["models"].items()}
    sets["digits, unseen blocks"] = {k: v["blocks"] for k, v in R["writers"]["models"].items()}
    names = list(sets["iris"])
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5), sharey=True)
    for ax, (title, table) in zip(axes, sets.items(), strict=True):
        for i, name in enumerate(names):
            m = {k: v * 100 for k, v in table[name].items() if k in ("mean", "low", "high")}
            colour = GRAY if i == 0 else NAVY
            ax.plot([m["low"], m["high"]], [i, i], color=colour, lw=2.4, solid_capstyle="butt")
            ax.plot(m["mean"], i, "o", color=colour, ms=6)
            ax.text(100.8, i, f"{m['mean']:.1f}", va="center", fontsize=9, color=colour)
        ax.set_title(title)
        ax.set_xlim(75, 100)
        base = table[names[0]]["mean"] * 100
        ax.text(75.4, 0, f"{base:.1f}%, off the scale", va="center", fontsize=8.5, color=GRAY)
        ax.set_xlabel("right answers, %")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    status = ["settings chosen inside the training part", "lines: 95% intervals", "5 x 5 folds, digits: 13 blocks"]
    okno(fig, ASSETS / "models.png", "all models, four data sets", "chart", status=status)


def writers() -> None:
    """Random folds against consecutive blocks, one pair of points for every model."""
    table = {k: v for k, v in R["writers"]["models"].items() if k != "always the largest class"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4), width_ratios=[3, 2])
    for i, (_name, m) in enumerate(table.items()):
        for shift, kind, colour in ((-0.14, "random", RED), (0.14, "blocks", NAVY)):
            v = m[kind]
            a.plot([v["low"] * 100, v["high"] * 100], [i + shift] * 2, color=colour, lw=2.4, solid_capstyle="butt")
            label = {"random": "random folds", "blocks": "consecutive blocks"}[kind] if i == 0 else None
            a.plot(v["mean"] * 100, i + shift, "o", color=colour, ms=6, label=label)
            a.text(v["high"] * 100 + 0.3, i + shift, f"{v['mean'] * 100:.1f}", va="center", fontsize=8.5, color=colour)
    a.set_yticks(range(len(table)), list(table))
    a.invert_yaxis()
    a.set_xlim(None, 101)
    a.set_xlabel("right answers, %")
    a.legend(loc="lower left", fontsize=9)
    a.set_title("Mean of 13 folds with 95% interval")
    v = np.array(table["SVM rbf"]["blocks"]["each_fold"]) * 100
    b.bar(range(1, 14), v, color=TEAL)
    b.axhline(table["SVM rbf"]["random"]["mean"] * 100, color=RED, lw=1.4, ls="--")
    b.set(ylim=(80, 100.5), xticks=range(1, 14), xlabel="block of 138 or 139 digits left out")
    b.set_title("SVM on each block, red: mean of random folds")
    status = ["1797 digits of 13 people", "the file does not say who wrote a digit, blocks are an approximation"]
    okno(fig, ASSETS / "writers.png", "digits: new pictures or new people", "chart", status=status)


def forecast(start: int = 408) -> None:
    """One year that the models have not seen, and the errors of all 17 starts."""
    x = data.co2()
    names = list(R["lab6-series"]["each_start"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lines = [
            last_year_again(x[:start], 12),
            _arima((3, 1, 2))(x[:start], 12),
            _arima((0, 1, 1), (0, 1, 1, 12))(x[:start], 12),
        ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4), width_ratios=[3, 2])
    year = 1958.25 + np.arange(len(x)) / 12
    a.plot(year[start - 36 : start], x[start - 36 : start], color="black", label="measured, used for the fit")
    a.plot(year[start : start + 12], x[start : start + 12], "o", color="black", ms=4, label="measured later")
    for line, colour, name in zip(lines, (TEAL, RED, NAVY), names, strict=True):
        a.plot(year[start : start + 12], line, color=colour, label=name)
    a.set(ylabel="CO2, ppm")
    a.legend(fontsize=8, loc="upper left")
    a.set_ylim(None, a.get_ylim()[1] + 4)
    a.set_title("One of the 17 tests")
    for i, (name, colour) in enumerate(zip(names, (TEAL, RED, NAVY), strict=True)):
        e = R["lab6-series"]["each_start"][name]
        b.plot(e, np.full(len(e), i) + np.linspace(-0.16, 0.16, len(e)), "o", color=colour, ms=5, alpha=0.75)
        b.plot([np.mean(e)] * 2, [i - 0.3, i + 0.3], color="black", lw=1.6)
        b.text(np.mean(e), i - 0.34, f"{np.mean(e):.2f}", ha="center", va="bottom", fontsize=9)
    b.set_yticks(range(3), ["last year\nagain", "ARIMA\nof the lab", "seasonal\nARIMA"])
    b.set(ylim=(2.5, -0.7), xlim=(0, None), xlabel="error over 12 months, ppm")
    b.set_title("All 17 tests and their mean")
    status = ["CO2 at Mauna Loa, 1958 to 2001", "every forecast uses only the months before it"]
    okno(fig, ASSETS / "forecast.png", "lab 6: ARIMA on months it has not seen", "chart", status=status)


def restarts() -> None:
    """Error of k-means: the single start of the lab, a usual start and the best of 200."""
    e = R["lab7"]["elbow"]
    k = np.arange(1, 10)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2))
    a.plot(k, [e[str(i)]["best"] for i in k], "o-", color=NAVY, label="best of 200 starts")
    a.plot(k, [e[str(i)]["lab"] for i in k], "s", color=RED, ms=6, mfc="none", mew=1.6, label="lab, one start")
    a.set(xlabel="number of clusters", ylabel="sum of squares", ylim=(0, 200), xticks=k)
    a.legend()
    a.set_title("The two curves differ most at K = 8")
    s = [e[str(i)]["silhouette"] for i in k[1:]]
    b.bar(k[1:], s, color=[RED if v == max(s) else TEAL for v in s])
    b.set(xlabel="number of clusters", ylim=(0, 0.7), xticks=k[1:])
    for i, v in zip(k[1:], s, strict=True):
        b.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    b.set_title("Silhouette: two clusters, not three")
    okno(
        fig,
        ASSETS / "restarts.png",
        "lab 7: how many clusters",
        "chart",
        status=["iris, three standardised columns as in the lab"],
    )


if __name__ == "__main__":
    for draw in (compared, writers, forecast, restarts):
        draw()
        print(draw.__name__)
