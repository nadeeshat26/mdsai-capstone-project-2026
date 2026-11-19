"""Step 9 helpers: freeze models / thresholds, verify them, burst-level decisions, RQ2 gaps.

- :func:`freeze_models` records, for every final model, its run folder, weights file, sha256
  and the threshold chosen on validation; :func:`verify_frozen` refuses changed files.
- Burst rule ("keep a burst if any frame's score >= threshold"): a frame inherits its burst's
  decision, which equals thresholding the burst's maximum score (:func:`burst_max_scores`);
  :func:`burst_units` gives one row per burst (label = any non-empty frame).
- :func:`subset_difference`: CI of ``stat(subset A) - stat(subset B)`` with bursts resampled
  within strata (e.g. ``cis_test`` vs ``trans_test``, or colour vs IR night within a split).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ctfilter.evaluation.bootstrap import burst_indices

WEIGHT_FILES = {
    "hog": "model.joblib",
    "torch": "checkpoints/best.pt",
    "onnx": "model.onnx",
    "hybrid": "model.joblib",
}
KINDS = tuple(WEIGHT_FILES)


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def freeze_models(models: dict[str, dict[str, str]], results_dir: str | Path) -> dict[str, Any]:
    """``{name: {kind, run, weights, sha256, threshold, threshold_split, cnn_run}}`` for the
    configured models; fails if a file is missing, the kind is unknown, the threshold in
    ``metrics.json`` and ``run_info.json`` disagree, or a hybrid's CNN is not a final model."""
    results_dir = Path(results_dir)
    out: dict[str, Any] = {}
    for name, spec in models.items():
        kind, run = spec["kind"], spec["run"]
        if kind not in KINDS:
            raise ValueError(f"{name}: unknown kind {kind!r}; choose from {KINDS}")
        d = results_dir / run
        weights = d / WEIGHT_FILES[kind]
        if not weights.exists():
            raise FileNotFoundError(f"{name}: {weights} missing")
        thr = json.loads((d / "metrics.json").read_text())["threshold"]
        info = json.loads((d / "run_info.json").read_text())
        if abs(float(info["threshold"]) - float(thr)) > 1e-9:
            raise ValueError(f"{name}: threshold differs between metrics.json and run_info.json")
        cfg = json.loads((d / "config.json").read_text())
        cnn = cfg.get("cnn_run") if kind == "hybrid" else None
        if cnn is not None and cnn not in models:
            raise ValueError(f"{name}: its CNN {cnn!r} is not a final model")
        out[name] = {
            "kind": kind,
            "run": run,
            "weights": f"{run}/{WEIGHT_FILES[kind]}",
            "sha256": sha256(weights),
            "size_mb": weights.stat().st_size / 1e6,
            "threshold": float(thr),
            "threshold_split": info.get("threshold_split"),
            "cnn_run": cnn,
        }
    return out


def verify_frozen(frozen: dict[str, Any], results_dir: str | Path, names: Iterable[str]) -> None:
    """Raise ``SystemExit`` listing every missing or changed weights file / threshold."""
    results_dir = Path(results_dir)
    problems = []
    for name in names:
        if name not in frozen:
            problems.append(f"{name}: not in final_config.json")
            continue
        f = frozen[name]
        w = results_dir / f["weights"]
        if not w.exists():
            problems.append(f"{name}: {w} missing (upload it)")
        elif sha256(w) != f["sha256"]:
            problems.append(f"{name}: {w} changed since freezing")
        else:
            thr = json.loads((results_dir / f["run"] / "metrics.json").read_text())["threshold"]
            if abs(float(thr) - f["threshold"]) > 1e-9:
                problems.append(f"{name}: threshold changed since freezing")
    if problems:
        raise SystemExit("frozen models do not match:\n  " + "\n  ".join(problems))


def burst_max_scores(df: pd.DataFrame, score_col: str = "score") -> pd.Series:
    """Each frame's burst maximum score (thresholding it = the any-frame burst rule)."""
    return df.groupby(["split", "burst_id"], sort=False)[score_col].transform("max")


def burst_units(df: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """One row per (split, burst): ``label`` = 1 if any frame is non-empty, ``score`` = max
    frame score, ``n_frames``; ``is_night`` / ``location`` from the first frame."""
    g = df.groupby(["split", "burst_id"], sort=False)
    out = g.agg(
        label=("label", "max"),
        score=(score_col, "max"),
        n_frames=("label", "size"),
        is_night=("is_night", "first"),
        location=("location", "first"),
    ).reset_index()
    return out


def subset_difference(
    y,
    s,
    groups,
    strata,
    mask_a,
    mask_b,
    stat: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """``stat`` on rows ``mask_a`` minus on rows ``mask_b`` with a percentile CI; bursts
    (``groups``) are resampled with replacement within each stratum (``strata``)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ma, mb, strata = np.asarray(mask_a, bool), np.asarray(mask_b, bool), np.asarray(strata)
    if not len(y) == len(s) == len(groups) == len(ma) == len(mb) == len(strata):
        raise ValueError("all inputs must have the same length")
    a, b = float(stat(y[ma], s[ma])), float(stat(y[mb], s[mb]))
    per_stratum = []
    for v in pd.unique(strata):
        rows = np.flatnonzero(strata == v)
        per_stratum.append([rows[r] for r in burst_indices(np.asarray(groups)[rows])])
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate(
            [
                np.concatenate([b_[j] for j in rng.integers(0, len(b_), len(b_))])
                for b_ in per_stratum
            ]
        )
        ia, ib = idx[ma[idx]], idx[mb[idx]]
        diffs[i] = stat(y[ia], s[ia]) - stat(y[ib], s[ib])
    valid = diffs[~np.isnan(diffs)]
    lo, hi = (
        np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        if len(valid)
        else (np.nan, np.nan)
    )
    return {
        "a": a,
        "b": b,
        "diff": a - b,
        "diff_lo": float(lo),
        "diff_hi": float(hi),
        "n_boot": n_boot,
        "n_valid": int(len(valid)),
    }
