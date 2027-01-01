"""Metrics, folds and intervals."""

import numpy as np
import pytest
from sklearn import metrics as sk
from statsmodels.stats.proportion import proportion_confint

from mllabs import data, metrics, validation
from mllabs.experiments import Pipeline
from mllabs.neighbours import Neighbours
from mllabs.series import last_year_again, rolling_errors


def test_metrics_like_sklearn():
    rng = np.random.default_rng(2)
    y, guess, score = rng.integers(3, size=200), rng.integers(3, size=200), rng.integers(10, size=200) / 10
    assert np.array_equal(metrics.confusion(y, guess), sk.confusion_matrix(y, guess))
    assert np.allclose(metrics.precision_recall_f1(y, guess).T, sk.precision_recall_fscore_support(y, guess)[:3])
    assert metrics.auc(y == 1, score) == pytest.approx(sk.roc_auc_score(y == 1, score))
    assert metrics.r2(score, score * 0.9) == pytest.approx(sk.r2_score(score, score * 0.9))


@pytest.mark.parametrize("hits", [0, 30, 45])
def test_wilson_like_statsmodels(hits):
    assert metrics.wilson(hits, 45) == pytest.approx(proportion_confint(hits, 45, method="wilson"))


def test_clusters_get_names():
    matched, share = metrics.match_clusters(np.array([0, 0, 1, 1, 2]), np.array([7, 7, 3, 3, 3]))
    assert matched.tolist() == [0, 0, 1, 1, 1] and share == 0.8


def test_folds_cover_everything_once_and_keep_the_classes():
    y = data.wine().y
    folds = validation.repeated_folds(y, 5, 2)
    assert len(folds) == 10
    for part in (folds[:5], folds[5:]):
        assert sorted(np.concatenate([b for _, b in part])) == list(range(178))
    for a, b in folds:
        assert not set(a) & set(b)
        assert np.bincount(y[b]).min() >= 9


def test_a_group_is_never_on_both_sides():
    groups = data.digit_blocks()
    assert np.bincount(groups).min() >= 138 and len(np.unique(groups)) == 13
    for folds in (validation.group_folds(groups), validation.group_folds(groups, 4)):
        for a, b in folds:
            assert not set(groups[a]) & set(groups[b])


def test_corrected_interval_is_wider():
    s = np.random.default_rng(0).normal(0.9, 0.02, 50)
    low, high = validation.corrected_interval(s, 0.2)
    plain = validation.mean_interval(s)
    assert low < plain[0] < s.mean() < plain[1] < high


def test_nested_choice_does_not_see_the_test():
    """Labels are pure chance. The best of many models on the test looks good, nested validation stays near one half."""
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(120, 3)), rng.integers(2, size=120)
    candidates = {k: (lambda k=k: Neighbours(k)) for k in range(1, 40, 2)}
    outer = validation.repeated_folds(y, 5, 4)
    cheat = np.mean([max(validation.score_folds(m, X, y, [f])[0] for m in candidates.values()) for f in outer])
    seen = []

    def inner(rows):
        seen.append(rows)
        return validation.repeated_folds(y[rows], 4, 1)

    honest, picks = validation.nested(candidates, X, y, outer, inner)
    assert cheat > 0.6
    assert abs(honest.mean() - 0.5) < 0.08
    assert len(picks) == 20
    assert all(np.array_equal(a, rows) for (a, _), rows in zip(outer, seen, strict=True))


def test_forecast_sees_only_the_past():
    x = np.arange(60.0)
    lengths = []

    def forecast(past, steps):
        lengths.append(len(past))
        assert past[-1] == len(past) - 1
        return last_year_again(past, steps)

    assert np.allclose(rolling_errors(x, forecast, 36, 6), 0)
    assert lengths == [36, 42, 48]


def test_pipeline_scales_with_the_training_part_only():
    X = np.array([[0.0], [2.0], [100.0]])
    model = Pipeline(Neighbours(1)).fit(X[:2], np.array([0, 1]))
    assert model.scaler.mean.tolist() == [1.0] and model.scaler.scale.tolist() == [1.0]
    assert model.predict(X).tolist() == [0, 1, 1]
