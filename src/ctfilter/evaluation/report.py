"""Shared results table: one row per (model, split) across all experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLE_COLUMNS = [
    "model",
    "split",
    "location_type",
    "threshold_from",
    "threshold",
    "recall",
    "recall_lo",
    "recall_hi",
    "empty_removed",
    "empty_removed_lo",
    "empty_removed_hi",
    "precision",
    "pr_auc",
    "pr_auc_empty",
    "empty_removed_oracle",
    "empty_removed_oracle_lo",
    "empty_removed_oracle_hi",
    "n",
    "n_empty",
]


def update_results_table(
    path: str | Path, model: str, breakdown: pd.DataFrame, threshold_from: str
) -> pd.DataFrame:
    """Replace ``model``'s rows in the CSV at ``path`` with the ``group == 'all'`` rows of
    ``breakdown`` and write it back (sorted by model, split)."""
    path = Path(path)
    new = breakdown[breakdown["group"] == "all"].copy()
    new.insert(0, "model", model)
    new["threshold_from"] = threshold_from
    new = new.reindex(columns=TABLE_COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[old["model"] != model], new], ignore_index=True)
    else:
        table = new
    table = table.sort_values(["model", "split"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.4f")
    return table
