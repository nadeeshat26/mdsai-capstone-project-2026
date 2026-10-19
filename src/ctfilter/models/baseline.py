"""HOG + logistic-regression baseline.

Pipeline: standardise each HOG feature -> logistic regression with
``class_weight="balanced"`` (empty frames are the minority, so they are up-weighted).
The score of a frame is the logit (``decision_function``): monotone in the probability,
so thresholds and PR curves are unchanged, but it does not saturate at 0/1, which keeps
the 95%-recall threshold well resolved.

C is chosen on validation data by the primary metric (empty removed at 95% recall), with
PR-AUC (empty positive) and then the smaller C as tie-breakers.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ctfilter.evaluation.metrics import empty_removed_at_recall, pr_auc, pr_auc_empty


def make_model(C: float, max_iter: int = 2000, seed: int = 42) -> Pipeline:
    """StandardScaler + balanced logistic regression."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C, class_weight="balanced", max_iter=max_iter, solver="lbfgs", random_state=seed
        ),
    )


def score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Logit of "non-empty" for each row."""
    return model.decision_function(X)


def fit(model: Pipeline, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit in place; return fit time, iterations and whether lbfgs converged."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    lr = model[-1]
    return {
        "fit_seconds": round(time.perf_counter() - start, 2),
        "n_iter": int(np.max(lr.n_iter_)),
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
    }


def tune_c(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: list[float],
    target_recall: float = 0.95,
    max_iter: int = 2000,
    seed: int = 42,
) -> tuple[Pipeline, pd.DataFrame]:
    """Fit one model per C on train, score on validation, return the best model and the grid."""
    rows, models = [], {}
    for c in c_grid:
        model = make_model(c, max_iter, seed)
        info = fit(model, X_train, y_train)
        s = score(model, X_val)
        rows.append(
            {
                "C": c,
                "empty_removed_at_recall": empty_removed_at_recall(y_val, s, target_recall),
                "pr_auc_empty": pr_auc_empty(y_val, s),
                "pr_auc": pr_auc(y_val, s),
                **info,
            }
        )
        models[c] = model
    grid = pd.DataFrame(rows)
    best = grid.sort_values(
        ["empty_removed_at_recall", "pr_auc_empty", "C"], ascending=[False, False, True]
    ).iloc[0]
    grid["selected"] = grid["C"] == best["C"]
    return models[best["C"]], grid
