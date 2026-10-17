"""Evaluation metrics for the empty-frame filter.

Same convention as :mod:`ctfilter.evaluation.thresholds`: label 1 = non-empty (keep),
higher score = more likely non-empty, keep when ``score >= threshold``.

- **recall** (sensitivity): share of non-empty frames kept.
- **specificity** = **empty removed**: share of empty frames discarded.
- **precision**: share of kept frames that are non-empty.
- **pr_auc**: average precision with non-empty as the positive class (near 1 on CCT20,
  where 93% of frames are non-empty).
- **pr_auc_empty**: average precision with *empty* as the positive class (score negated);
  more informative for the "find the empties" goal.
- **empty_removed_at_recall** (primary metric): specificity at the highest threshold that
  keeps at least ``target_recall`` of non-empty frames, chosen on the same data.

Metrics that are undefined for a sample (e.g. specificity with no empty frames) return NaN.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from ctfilter.evaluation.thresholds import apply_threshold, choose_threshold, validate_inputs


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def confusion_at(y_true, scores, threshold: float) -> dict[str, int]:
    """Counts at ``threshold``: kept/discarded x non-empty/empty."""
    y, s = validate_inputs(y_true, scores)
    keep = apply_threshold(s, threshold)
    return {
        "kept_non_empty": int((keep & (y == 1)).sum()),  # true positive
        "discarded_non_empty": int((~keep & (y == 1)).sum()),  # missed animal
        "kept_empty": int((keep & (y == 0)).sum()),  # false keep
        "discarded_empty": int((~keep & (y == 0)).sum()),  # empty removed
    }


def recall_at(y_true, scores, threshold: float) -> float:
    """Share of non-empty frames kept."""
    c = confusion_at(y_true, scores, threshold)
    return _ratio(c["kept_non_empty"], c["kept_non_empty"] + c["discarded_non_empty"])


def specificity_at(y_true, scores, threshold: float) -> float:
    """Share of empty frames discarded (empty removed)."""
    c = confusion_at(y_true, scores, threshold)
    return _ratio(c["discarded_empty"], c["discarded_empty"] + c["kept_empty"])


def precision_at(y_true, scores, threshold: float) -> float:
    """Share of kept frames that are non-empty."""
    c = confusion_at(y_true, scores, threshold)
    return _ratio(c["kept_non_empty"], c["kept_non_empty"] + c["kept_empty"])


def pr_auc(y_true, scores) -> float:
    """Average precision, non-empty = positive. NaN if only one class is present."""
    y, s = validate_inputs(y_true, scores)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def pr_auc_empty(y_true, scores) -> float:
    """Average precision, empty = positive (scores negated). NaN if only one class."""
    y, s = validate_inputs(y_true, scores)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(1 - y, -s))


def empty_removed_at_recall(y_true, scores, target_recall: float = 0.95) -> float:
    """Primary metric: specificity at the highest threshold with recall >= ``target_recall``.

    The threshold is chosen on the same ``(y_true, scores)``; to evaluate a threshold
    chosen elsewhere use :func:`specificity_at`. NaN if there are no empty frames.
    """
    t = choose_threshold(y_true, scores, target_recall)
    return specificity_at(y_true, scores, t)


def metrics_at(y_true, scores, threshold: float) -> dict[str, Any]:
    """All threshold metrics plus counts, at a fixed ``threshold``."""
    c = confusion_at(y_true, scores, threshold)
    n_pos = c["kept_non_empty"] + c["discarded_non_empty"]
    n_neg = c["kept_empty"] + c["discarded_empty"]
    return {
        "threshold": float(threshold),
        "n": n_pos + n_neg,
        "n_non_empty": n_pos,
        "n_empty": n_neg,
        "recall": _ratio(c["kept_non_empty"], n_pos),
        "empty_removed": _ratio(c["discarded_empty"], n_neg),
        "precision": _ratio(c["kept_non_empty"], c["kept_non_empty"] + c["kept_empty"]),
        **c,
    }
