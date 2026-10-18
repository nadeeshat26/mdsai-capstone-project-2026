"""Burst-level bootstrap confidence intervals.

Frames in one burst are near-duplicates, so resampling single images would understate the
uncertainty. Each bootstrap replicate draws whole bursts with replacement (as many bursts as
the sample has) and recomputes the statistic on all their frames. The interval is the
percentile interval of the replicates; replicates where the statistic is undefined (NaN,
e.g. no empty frame drawn) are dropped and counted in ``n_valid``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def burst_indices(groups) -> list[np.ndarray]:
    """Row indices of each group (burst), in order of first appearance."""
    codes, _ = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    cuts = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, cuts)


def burst_bootstrap(
    y_true,
    scores,
    groups,
    stat: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Point estimate and ``1 - alpha`` percentile CI of ``stat(y, s)``, resampling bursts.

    ``stat`` takes ``(y_true, scores)`` arrays and returns a float (may be NaN).
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if not len(y) == len(s) == len(groups):
        raise ValueError("y_true, scores and groups must have the same length")
    point = float(stat(y, s))
    rows = burst_indices(groups)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(rows), size=len(rows))
        idx = np.concatenate([rows[i] for i in pick])
        reps[b] = stat(y[idx], s[idx])
    valid = reps[~np.isnan(reps)]
    lo, hi = (
        np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        if len(valid)
        else (np.nan, np.nan)
    )
    return {
        "value": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": n_boot,
        "n_valid": int(len(valid)),
    }
