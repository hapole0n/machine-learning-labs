"""The numbers of both README files against results.json."""

import json
from itertools import combinations
from pathlib import Path

import pytest

from mllabs.validation import corrected_interval, mean_interval

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
EN, PL = ((ROOT / f).read_text(encoding="utf-8") for f in ("README.md", "README.pl.md"))
L4, L6, L7, SERIES = R["lab4"], R["lab6"], R["lab7"], R["lab6-series"]["rmse_ppm"]
NESTED = L6["chosen_inside_the_training_part"]
DEPTH = R["lab5"]["tree_depth"]
BASELINE = "always the largest class"
WRITERS = [m for name, m in R["writers"]["models"].items() if name != BASELINE]
TUMOURS = R["models"]["breast cancer"]["models"]
POWERS = L4["powers_up_to_49"]["median_error_points"]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (L6["models"]["5 neighbours"]["mean"] * 100, "{:.1f}%"),
        (L6["models"]["5 neighbours"]["interval_of_the_lab_result"][0] * 100, "{:.1f}%"),
        (L6["models"]["5 neighbours"]["share_of_splits_with_45_of_45"] * 100, "{:.0f}%"),
        (L6["best_of_eight_on_the_test"]["mean"] * 100, "{:.1f}%"),
        (L6["best_of_eight_on_the_test"]["share_of_splits_with_45_of_45"] * 100, "{:.0f}%"),
        (NESTED["mean"] * 100, "{:.1f}%"),
        (NESTED["low"] * 100, "{:.1f}"),
        (NESTED["high"] * 100, "{:.1f}%"),
        (R["lab2"]["accuracy"]["5 neighbours"]["raw"]["mean"] * 100, "{:.1f}%"),
        (R["lab2"]["accuracy"]["5 neighbours"]["scaled"]["mean"] * 100, "{:.1f}%"),
        (R["lab3"]["chosen_by_training_r2"]["median_error_cm"], "{:.2f} cm"),
        (R["lab3"]["error_on_other_flowers_cm"][0], "{:.2f} cm"),
        (L4["r2_without_constant_as_printed"], "{:.3f}"),
        (L4["r2_without_constant_against_the_mean"], "{:.3f}"),
        (POWERS["ridge, raw"], "{:.0f}"),
        (POWERS["ridge, scaled"], "{:.1f}"),
        (POWERS["lasso, scaled"], "{:.1f}"),
        (POWERS["plain cubic"], "{:.1f}"),
        (DEPTH["no limit"]["mean"] * 100, "{:.1f}%"),
        (DEPTH["no limit"]["low"] * 100, "{:.1f}"),
        (DEPTH["no limit"]["high"] * 100, "{:.1f}%"),
        (DEPTH["3"]["mean"] * 100, "{:.1f}%"),
        (SERIES["last year again plus growth"]["mean"], "{:.2f} ppm"),
        (SERIES["ARIMA(3,1,2), as in the lab"]["mean"], "{:.2f}"),
        (SERIES["seasonal ARIMA(0,1,1)(0,1,1)12"]["mean"], "{:.2f} ppm"),
        (L7["elbow"]["8"]["best"], "{:.1f}"),
        (L7["elbow"]["2"]["silhouette"], "{:.2f}"),
        (L7["elbow"]["3"]["silhouette"], "{:.2f}"),
        (L7["pca_share"][0] * 100, "{:.1f}%"),
        (L7["pca_share_without_scaling"][0] * 100, "{:.1f}%"),
        (TUMOURS["tree"]["low"] * 100, "{:.1f}"),
        (TUMOURS["tree"]["high"] * 100, "{:.1f}%"),
        (TUMOURS["neural network, 32 neurons"]["low"] * 100, "{:.1f}"),
        (TUMOURS["neural network, 32 neurons"]["high"] * 100, "{:.1f}%"),
        (R["film-map"]["right_in_the_film"], "{:d}"),
        *[(m[kind]["mean"] * 100, "{:.1f}") for m in WRITERS for kind in ("random", "blocks")],
        (R["film-map"]["lowest"] * 100, "{:.0f}"),
        (R["film-map"]["highest"] * 100, "{:.0f}%"),
    ],
)
def test_number_stands_in_both_languages(value, text):
    shown = text.format(value)
    assert shown in EN
    assert shown.replace(".", ",") in PL


def overlap(a: dict, b: dict) -> bool:
    return a["low"] <= b["high"] and b["low"] <= a["high"]


def test_one_pair_of_trained_models_does_not_overlap():
    """The sentence under models.png: only the tree and the network on the tumours are apart."""
    apart = [
        (name, a, b)
        for name, table in R["models"].items()
        for a, b in combinations([m for m in table["models"] if m != BASELINE], 2)
        if not overlap(table["models"][a], table["models"][b])
    ]
    assert apart == [("breast cancer", "tree", "neural network, 32 neurons")]


def test_intervals_of_the_digits():
    """Widened, because the 13 folds share training data. Both kinds of folds overlap for every model."""
    for m in WRITERS:
        for v in m.values():
            low, high = corrected_interval(v["each_fold"], 1 / 13)
            assert (v["low"], v["high"]) == pytest.approx((low, min(high, 1)), abs=1e-5)
            plain = mean_interval(v["each_fold"])
            assert (high - low) / (plain[1] - plain[0]) == pytest.approx(1.44, abs=0.005)
        assert overlap(m["random"], m["blocks"])


def test_fits_that_do_not_converge():
    """The line about statsmodels under Limits."""
    lab, seasonal = R["lab6-series"]["convergence"].values()
    a, b = lab["not_converged_after_100_steps"], seasonal["not_converged_after_100_steps"]
    assert lab["fits"] == seasonal["fits"] == 17
    assert f"{a} of the 17 fits of ARIMA(3,1,2) and {b} of the 17 seasonal ones" in " ".join(EN.split())
    assert f"{a} z 17 dopasowań ARIMA(3,1,2) i {b} z 17 sezonowych" in " ".join(PL.split())
    assert (a, b) == (lab["not_converged_after_1000_steps"], seasonal["not_converged_after_1000_steps"])
    means = " and ".join(f"{v['rmse_ppm_with_1000_steps']:.2f}" for v in (lab, seasonal))
    assert f"the means ({means} ppm) stay the same" in " ".join(EN.split())
    assert f"średnie ({means.replace('and', 'i').replace('.', ',')} ppm) się nie zmieniają" in " ".join(PL.split())
