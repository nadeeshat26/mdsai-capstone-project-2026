"""Decision thresholds for the keep/discard filter.

Convention used across the project:

- ``y_true``: 1 = non-empty (animal or vehicle, keep), 0 = empty (discard).
- ``scores``: higher means "more likely non-empty" (logits or probabilities).
- A frame is **kept** when ``score >= threshold``.

The threshold is chosen on validation data so that non-empty recall reaches the target
(default 0.95) and is then applied unchanged to every other split.
"""

from __future__ import annotations

import math

import numpy as np


def validate_inputs(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y, s)`` as flat int/float arrays; raise on length mismatch, bad labels, NaN."""
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError(f"y_true and scores differ in length: {y.shape} vs {s.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 (empty) and 1 (non-empty)")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    return y, s


def choose_threshold(y_true, scores, target_recall: float = 0.95) -> float:
    """Highest threshold whose non-empty recall (``score >= t``) is at least ``target_recall``.

    With ``k = ceil(target_recall * n_pos)`` this is the ``k``-th largest non-empty score:
    every non-empty frame scoring at least that value is kept (ties keep more, never fewer),
    and any higher threshold would keep fewer than ``k``. Raises if there are no non-empty frames.
    """
    if not 0 < target_recall <= 1:
        raise ValueError(f"target_recall must be in (0, 1], got {target_recall}")
    y, s = validate_inputs(y_true, scores)
    pos = np.sort(s[y == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("cannot choose a threshold: no non-empty (label 1) frames")
    k = max(1, math.ceil(target_recall * len(pos) - 1e-9))  # tolerance: 0.95 * 20 -> 19
    return float(pos[k - 1])


def apply_threshold(scores, threshold: float) -> np.ndarray:
    """Boolean keep decision: ``score >= threshold``."""
    return np.asarray(scores, dtype=float) >= threshold
