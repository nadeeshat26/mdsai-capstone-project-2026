"""Paired comparison of two models on the same frames (burst bootstrap).

Two models scored on the same split are compared on *the same* bootstrap replicates: each
replicate draws whole bursts with replacement and recomputes both models' statistic, and
the interval is the percentile interval of the differences ``A - B``. Pairing removes the
shared sampling noise (which frames happen to be hard), so the difference interval is much
narrower than comparing the two models' separate intervals.

Each model keeps its own fixed threshold (chosen on ``cis_val``); fixed-threshold
statistics are therefore exactly what each model would deliver in use.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ctfilter.evaluation.bootstrap import burst_indices
from ctfilter.evaluation.metrics import pr_auc_empty, recall_at, specificity_at
from ctfilter.evaluation.thresholds import validate_inputs

Stat = Callable[[np.ndarray, np.ndarray], float]


def paired_burst_bootstrap(
    y_true,
    scores_a,
    scores_b,
    groups,
    stat_a: Stat,
    stat_b: Stat,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Point estimates and the ``1 - alpha`` percentile CI of ``stat_a(A) - stat_b(B)``.

    ``stat_a`` / ``stat_b`` take ``(y_true, scores)`` and return a float (NaN allowed;
    replicates where either is NaN are dropped and counted in ``n_valid``). Uses the same
    resampling scheme and random stream as :func:`ctfilter.evaluation.bootstrap.burst_bootstrap`.
    """
    y, a = validate_inputs(y_true, scores_a)
    _, b = validate_inputs(y_true, scores_b)
    if len(groups) != len(y):
        raise ValueError("groups must have the same length as y_true")
    va, vb = float(stat_a(y, a)), float(stat_b(y, b))
    rows = burst_indices(groups)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(rows), size=len(rows))
        idx = np.concatenate([rows[j] for j in pick])
        diffs[i] = stat_a(y[idx], a[idx]) - stat_b(y[idx], b[idx])
    valid = diffs[~np.isnan(diffs)]
    lo, hi = (
        np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        if len(valid)
        else (np.nan, np.nan)
    )
    return {
        "a": va,
        "b": vb,
        "diff": va - vb,
        "diff_lo": float(lo),
        "diff_hi": float(hi),
        "n_boot": n_boot,
        "n_valid": int(len(valid)),
    }


def comparison_stats(threshold_a: float, threshold_b: float) -> dict[str, tuple[Stat, Stat]]:
    """``(stat_a, stat_b)`` per metric: recall and empty removed at each model's own fixed
    threshold, and PR-AUC with empty as positive (threshold-free). All return NaN when the
    needed class is missing from a replicate."""

    def rec(t: float) -> Stat:
        return lambda y, s: recall_at(y, s, t)

    def spec(t: float) -> Stat:
        return lambda y, s: specificity_at(y, s, t)

    return {
        "recall": (rec(threshold_a), rec(threshold_b)),
        "empty_removed": (spec(threshold_a), spec(threshold_b)),
        "pr_auc_empty": (pr_auc_empty, pr_auc_empty),
    }
