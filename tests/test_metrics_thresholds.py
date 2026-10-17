"""Hand-computed cases for thresholds and metrics.

Reference sample (label 1 = non-empty, keep when score >= t):
    non-empty scores: 0.9 0.8 0.7 0.6 0.3     (5)
    empty scores:     0.65 0.5 0.2 0.1        (4)
"""

import math

import numpy as np
import pytest

from ctfilter.evaluation.metrics import (
    confusion_at,
    empty_removed_at_recall,
    metrics_at,
    pr_auc,
    pr_auc_empty,
    precision_at,
    recall_at,
    specificity_at,
)
from ctfilter.evaluation.thresholds import apply_threshold, choose_threshold

POS = [0.9, 0.8, 0.7, 0.6, 0.3]
NEG = [0.65, 0.5, 0.2, 0.1]
Y = np.array([1] * len(POS) + [0] * len(NEG))
S = np.array(POS + NEG)


# ---------------------------------------------------------------- thresholds


@pytest.mark.parametrize(
    "target, expected",
    [
        (0.8, 0.6),  # k = ceil(0.8*5) = 4 -> 4th largest non-empty score
        (0.95, 0.3),  # k = ceil(4.75) = 5
        (1.0, 0.3),
        (0.2, 0.9),  # k = 1
        (0.5, 0.7),  # k = ceil(2.5) = 3
    ],
)
def test_choose_threshold_hand_cases(target, expected):
    assert choose_threshold(Y, S, target) == expected


def test_chosen_threshold_meets_target_and_is_highest():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = rng.integers(0, 2, 200)
        y[0] = 1
        s = rng.normal(size=200) + y
        t = choose_threshold(y, s, 0.95)
        assert recall_at(y, s, t) >= 0.95
        higher = np.unique(s[s > t])
        if len(higher):  # the next score up must break the target
            assert recall_at(y, s, higher[0]) < 0.95


def test_choose_threshold_float_tolerance():
    # 0.95 * 20 = 19.000000000000004 in floating point; must need 19 frames, not 20
    y = np.ones(20, dtype=int)
    s = np.arange(20, dtype=float)  # 19th largest is 1.0
    assert choose_threshold(y, s, 0.95) == 1.0
    assert recall_at(y, s, 1.0) == 0.95


def test_choose_threshold_ties_keep_more():
    y = np.array([1, 1, 1, 1, 0, 0])
    s = np.array([0.5, 0.5, 0.5, 0.9, 0.5, 0.1])
    t = choose_threshold(y, s, 0.5)  # k = 2 -> sorted non-empty 0.9, 0.5, ... -> 0.5
    assert t == 0.5
    assert recall_at(y, s, t) == 1.0  # ties above target are all kept
    assert specificity_at(y, s, t) == 0.5  # the tied empty is kept too


def test_choose_threshold_errors():
    with pytest.raises(ValueError, match="no non-empty"):
        choose_threshold([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError, match="target_recall"):
        choose_threshold(Y, S, 0)
    with pytest.raises(ValueError, match="only 0"):
        choose_threshold([1, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match="NaN"):
        choose_threshold([1, 0], [np.nan, 0.2])
    with pytest.raises(ValueError, match="length"):
        choose_threshold([1, 0, 1], [0.1, 0.2])


def test_apply_threshold_is_inclusive():
    assert apply_threshold([0.1, 0.5, 0.9], 0.5).tolist() == [False, True, True]


# ---------------------------------------------------------------- metrics


def test_confusion_and_rates_at_06():
    # t = 0.6 keeps non-empty 0.9 0.8 0.7 0.6 and empty 0.65
    assert confusion_at(Y, S, 0.6) == {
        "kept_non_empty": 4,
        "discarded_non_empty": 1,
        "kept_empty": 1,
        "discarded_empty": 3,
    }
    assert recall_at(Y, S, 0.6) == 0.8
    assert specificity_at(Y, S, 0.6) == 0.75
    assert precision_at(Y, S, 0.6) == 0.8


def test_primary_metric_hand_cases():
    assert empty_removed_at_recall(Y, S, 0.8) == 0.75  # t = 0.6
    assert empty_removed_at_recall(Y, S, 0.95) == 0.5  # t = 0.3 keeps 0.65 and 0.5
    assert empty_removed_at_recall(Y, S, 1.0) == 0.5


def test_primary_metric_perfect_and_constant_scores():
    assert empty_removed_at_recall([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert empty_removed_at_recall([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5]) == 0.0


def test_primary_metric_without_empty_frames_is_nan():
    assert math.isnan(empty_removed_at_recall([1, 1, 1], [0.1, 0.2, 0.3]))


def test_pr_auc_hand_case():
    y, s = [1, 0, 1], [0.9, 0.8, 0.7]
    # non-empty positive: ranks 1 (P=1) and 3 (P=2/3) -> AP = (1 + 2/3) / 2
    assert pr_auc(y, s) == pytest.approx(5 / 6)
    # empty positive, ranked by -score: 0.7 (no), 0.8 (yes, P=1/2) -> AP = 1/2
    assert pr_auc_empty(y, s) == pytest.approx(0.5)


def test_pr_auc_single_class_is_nan():
    assert math.isnan(pr_auc([1, 1], [0.2, 0.3]))
    assert math.isnan(pr_auc_empty([0, 0], [0.2, 0.3]))


def test_metrics_at_summary():
    m = metrics_at(Y, S, 0.6)
    assert (m["n"], m["n_non_empty"], m["n_empty"]) == (9, 5, 4)
    assert (m["recall"], m["empty_removed"], m["precision"]) == (0.8, 0.75, 0.8)
    assert math.isnan(metrics_at([1, 1], [0.1, 0.2], 0.5)["empty_removed"])
