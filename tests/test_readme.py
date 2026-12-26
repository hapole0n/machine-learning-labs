"""The numbers of both README files against results.json."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
EN, PL = ((ROOT / f).read_text(encoding="utf-8") for f in ("README.md", "README.pl.md"))
L4, L6, L7, SERIES = R["lab4"], R["lab6"], R["lab7"], R["lab6-series"]["rmse_ppm"]
NESTED = L6["chosen_inside_the_training_part"]
DEPTH = R["lab5"]["tree_depth"]
WRITERS = [m for name, m in R["writers"]["models"].items() if name != "always the largest class"]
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
