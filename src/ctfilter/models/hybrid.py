"""Fusion of the CNN logit with motion features (logistic regression).

**Leakage-free fitting.** The CNN's logits on its own training images are over-confident, so
the fusion model is fitted on validation data (``cis_val``) with grouped cross-fitting:

1. split ``cis_val`` into ``k`` folds by burst (stratified by label, fixed seed), so the frames
   of one burst are never both fitted and scored;
2. every frame gets an *out-of-fold* (OOF) score from the model fitted on the other folds;
   the 95%-recall threshold and the ``cis_val`` metrics use these OOF scores;
3. the model refitted on all of ``cis_val`` scores every other split (``trans_val`` now, the
   test sets in Step 9) with that threshold.

Features (``FEATURE_SETS``): ``cnn_logit``; ``log_changed`` / ``log_blob`` =
``log10(x + eps)`` of the motion fractions (heavily right-skewed); ``has_motion`` (0 for
single-frame bursts, whose motion features are 0 by construction).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# variant -> features; run names: "motion_only", "<cnn>+has_motion", "<cnn>+motion"
FEATURE_SETS: dict[str, list[str]] = {
    "motion_only": ["log_changed", "log_blob", "has_motion"],
    "has_motion": ["cnn_logit", "has_motion"],  # ablation: indicator only, no motion features
    "motion": ["cnn_logit", "log_changed", "log_blob", "has_motion"],
}


def design_matrix(df: pd.DataFrame, columns: Sequence[str], eps: float = 1e-4) -> np.ndarray:
    """Float matrix of ``columns`` from ``df`` (``cnn_logit``, ``changed_frac``,
    ``largest_blob_frac``, ``has_motion``); fails on missing values."""
    derived = {
        "log_changed": lambda d: np.log10(d["changed_frac"] + eps),
        "log_blob": lambda d: np.log10(d["largest_blob_frac"] + eps),
    }
    cols = [derived[c](df) if c in derived else df[c] for c in columns]
    X = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    if not np.isfinite(X).all():
        raise ValueError(f"non-finite values in features {list(columns)}")
    return X


def make_model(C: float = 1.0, max_iter: int = 1000, seed: int = 42) -> Pipeline:
    """Standardise + class-balanced L2 logistic regression."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter, random_state=seed),
    )


def burst_folds(y, groups, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Fold index per row: whole groups (bursts) per fold, stratified by label."""
    y = np.asarray(y)
    folds = np.full(len(y), -1)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        folds[test] = k
    return folds


def cross_fit(
    X: np.ndarray, y, folds: np.ndarray, C: float = 1.0, max_iter: int = 1000, seed: int = 42
) -> np.ndarray:
    """Out-of-fold logits: each fold scored by a model fitted on the other folds."""
    y = np.asarray(y)
    oof = np.full(len(y), np.nan)
    for k in np.unique(folds):
        test = folds == k
        if len(np.unique(y[~test])) < 2:
            raise ValueError(f"fold {k}: training part has a single class")
        m = make_model(C, max_iter, seed).fit(X[~test], y[~test])
        oof[test] = m.decision_function(X[test])
    return oof


def coefficients(model: Pipeline, columns: Sequence[str]) -> dict[str, float]:
    """Standardised coefficients (per 1 SD of each feature) and the intercept."""
    lr = model[-1]
    out = {c: float(w) for c, w in zip(columns, lr.coef_[0], strict=True)}
    out["intercept"] = float(lr.intercept_[0])
    return out
