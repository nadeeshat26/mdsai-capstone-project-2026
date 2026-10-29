"""Tests for the paired burst-bootstrap model comparison."""

from __future__ import annotations

import numpy as np
import pytest

from ctfilter.evaluation.bootstrap import burst_bootstrap
from ctfilter.evaluation.compare import comparison_stats, paired_burst_bootstrap
from ctfilter.evaluation.metrics import specificity_at

# 6 non-empty + 4 empty frames in 5 bursts of 2
Y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
G = np.repeat(np.arange(5), 2)
A = np.array([5, 4, 3, 2, 1, 0.5, -1, -2, -3, 0.6])  # 3/4 empties below 0.5
B = np.array([5, 4, 3, 2, 1, 0.5, 2, -2, -3, 0.6])  # 2/4 empties below 0.5


def test_identical_models_give_exact_zero():
    for fa, fb in comparison_stats(0.5, 0.5).values():
        r = paired_burst_bootstrap(Y, A, A, G, fa, fb, n_boot=200, seed=42)
        assert r["diff"] == 0 and r["diff_lo"] == 0 and r["diff_hi"] == 0


def test_hand_computed_point_estimates():
    s = comparison_stats(0.5, 0.5)
    r = paired_burst_bootstrap(Y, A, B, G, *s["empty_removed"], n_boot=100, seed=42)
    assert r["a"] == pytest.approx(0.75) and r["b"] == pytest.approx(0.5)
    assert r["diff"] == pytest.approx(0.25)
    r = paired_burst_bootstrap(Y, A, B, G, *s["recall"], n_boot=100, seed=42)
    assert r["a"] == r["b"] == 1.0 and r["diff"] == 0.0


def test_each_model_uses_its_own_threshold():
    # B shifted down by 10 with a threshold 10 lower is the same decision rule as A
    s = comparison_stats(0.5, -9.5)
    r = paired_burst_bootstrap(Y, A, A - 10, G, *s["empty_removed"], n_boot=100, seed=42)
    assert r["diff"] == 0 and r["diff_lo"] == 0 and r["diff_hi"] == 0


def test_same_resamples_as_unpaired_bootstrap():
    # with a constant model B the paired CI equals the unpaired CI of A shifted by stat(B)
    s = comparison_stats(0.5, 0.5)
    fa, _ = s["empty_removed"]
    const = lambda y, sc: 0.0  # noqa: E731
    p = paired_burst_bootstrap(Y, A, B, G, fa, const, n_boot=300, seed=42)
    u = burst_bootstrap(Y, A, G, fa, n_boot=300, seed=42)
    assert p["diff_lo"] == pytest.approx(u["ci_low"])
    assert p["diff_hi"] == pytest.approx(u["ci_high"])
    assert p["n_valid"] == u["n_valid"]


def test_paired_interval_contains_point_and_is_seeded():
    s = comparison_stats(0.5, 0.5)
    r1 = paired_burst_bootstrap(Y, A, B, G, *s["empty_removed"], n_boot=300, seed=42)
    r2 = paired_burst_bootstrap(Y, A, B, G, *s["empty_removed"], n_boot=300, seed=42)
    assert r1 == r2
    assert r1["diff_lo"] <= r1["diff"] <= r1["diff_hi"]
    assert r1["diff_lo"] >= 0  # A never removes fewer empties than B on any resample


def test_nan_replicates_dropped():
    # one burst holds the only empties -> replicates without it have undefined specificity
    y = np.array([1, 1, 1, 1, 0, 0])
    g = np.array([0, 0, 1, 1, 2, 2])
    s = np.array([3, 2, 1, 0, -1, -2.0])
    f = lambda yy, ss: specificity_at(yy, ss, 0.5)  # noqa: E731
    r = paired_burst_bootstrap(y, s, s, g, f, f, n_boot=200, seed=42)
    assert 0 < r["n_valid"] < 200


def test_length_mismatch_raises():
    s = comparison_stats(0.5, 0.5)
    with pytest.raises(ValueError):
        paired_burst_bootstrap(Y, A, B[:-1], G, *s["recall"])
    with pytest.raises(ValueError):
        paired_burst_bootstrap(Y, A, B, G[:-1], *s["recall"])
