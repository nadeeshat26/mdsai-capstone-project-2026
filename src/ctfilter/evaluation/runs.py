"""Write a scored run folder in the standard layout (shared by the quantisation scripts).

``<out>/config.json``, ``run_info.json``, ``metrics.csv``, ``metrics.json``,
``scores.parquet`` -- the same files as the training scripts, so ``compare_models.py``,
``update_results_table`` and the batch filter can use the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ctfilter.evaluation.breakdowns import evaluate_frame
from ctfilter.evaluation.metrics import recall_at, specificity_at
from ctfilter.evaluation.report import update_results_table
from ctfilter.evaluation.thresholds import choose_threshold
from ctfilter.utils.io import write_json


def at_threshold(scores: pd.DataFrame, threshold: float) -> dict[str, dict[str, float]]:
    """Recall and empty removed per split at a fixed ``threshold``."""
    out = {}
    for split, d in scores.groupby("split"):
        y, s = d["label"].to_numpy().astype(int), d["score"].to_numpy(dtype=float)
        out[str(split)] = {
            "recall": float(recall_at(y, s, threshold)),
            "empty_removed": float(specificity_at(y, s, threshold)),
        }
    return out


def save_scored_run(
    out: str | Path,
    scores: pd.DataFrame,
    config: dict[str, Any],
    info: dict[str, Any],
    evaluation: dict[str, Any],
    threshold_split: str,
    n_boot: int,
    seed: int,
    results_table: str | Path | None = None,
    model_name: str | None = None,
    source_threshold: float | None = None,
) -> tuple[float, pd.DataFrame]:
    """Choose the threshold on ``threshold_split``, evaluate every split and write the run.

    ``source_threshold`` (e.g. the float model's threshold) is also applied unchanged and
    reported as ``at_source_threshold`` in ``run_info.json`` (shows score drift).
    Returns the threshold and the breakdown table.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if scores["score"].isna().any():
        raise ValueError("scores contain NaN")
    thr_df = scores[scores["split"] == threshold_split]
    threshold = choose_threshold(thr_df["label"], thr_df["score"], evaluation["target_recall"])
    bd = evaluate_frame(
        scores,
        threshold,
        evaluation["target_recall"],
        n_boot,
        seed,
        flash_cams=evaluation.get("flash_cams", ()),
    )
    full_info = {
        **info,
        "threshold": threshold,
        "threshold_split": threshold_split,
        "target_recall": evaluation["target_recall"],
        "n_boot": n_boot,
    }
    if source_threshold is not None:
        full_info["source_threshold"] = float(source_threshold)
        full_info["at_source_threshold"] = at_threshold(scores, source_threshold)
    write_json(config, out / "config.json")
    write_json(full_info, out / "run_info.json")
    bd.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    write_json(
        {"threshold": threshold, "rows": bd.replace({np.nan: None}).to_dict("records")},
        out / "metrics.json",
    )
    scores.to_parquet(out / "scores.parquet", index=False)
    if results_table is not None:
        update_results_table(results_table, model_name or out.name, bd, threshold_split)
    return threshold, bd
