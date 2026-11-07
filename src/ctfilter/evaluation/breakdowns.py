"""Metrics per split and per subgroup (seen/unseen locations, day/night), with burst CIs.

Expects a frame table with at least ``split, label, score, burst_id, is_night, location``.
Seen/unseen follows the split name: ``cis_*`` = seen locations, ``trans_*`` = unseen.

Subgroups (within each split):

- ``all``
- ``colour``: not IR night (includes flash-lit colour night frames, see docs/decisions.md)
- ``ir_night``: infrared night frames
- ``colour_excl_flash_cams``: colour frames without the cameras that take colour-flash night
  shots (sensitivity check for the day/night split)
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

import pandas as pd

from ctfilter.evaluation.bootstrap import burst_bootstrap
from ctfilter.evaluation.metrics import (
    empty_removed_at_recall,
    metrics_at,
    pr_auc,
    pr_auc_empty,
    recall_at,
    specificity_at,
)


def location_type(split: str) -> str:
    """``seen`` for cis/train splits, ``unseen`` for trans splits."""
    return "unseen" if split.startswith("trans") else "seen"


def subgroup_masks(df: pd.DataFrame, flash_cams: Iterable[str] = ()) -> dict[str, pd.Series]:
    """Boolean masks for the standard subgroups (missing ``is_night`` counts as neither);
    ``multi_frame`` is added when ``df`` has a ``burst_len`` column."""
    night = df["is_night"].fillna(False).astype(bool)
    colour = (~df["is_night"].fillna(True)).astype(bool)
    masks = {"all": pd.Series(True, index=df.index), "colour": colour, "ir_night": night}
    if "burst_len" in df:  # frames with at least one neighbour (motion is defined)
        masks["multi_frame"] = df["burst_len"].fillna(1).astype(int) > 1
    flash = {str(c) for c in flash_cams}
    if flash:
        masks["colour_excl_flash_cams"] = colour & ~df["location"].astype(str).isin(flash)
    return masks


def _with_ci(row: dict, name: str, y, s, groups, stat, n_boot: int, seed: int) -> None:
    if n_boot <= 0:
        row[name] = float(stat(y, s))
        return
    r = burst_bootstrap(y, s, groups, stat, n_boot=n_boot, seed=seed)
    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = r["value"], r["ci_low"], r["ci_high"]


def _oracle(y, s, target_recall: float) -> float:
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    return empty_removed_at_recall(y, s, target_recall)


def evaluate_frame(
    df: pd.DataFrame,
    threshold: float,
    target_recall: float = 0.95,
    n_boot: int = 1000,
    seed: int = 42,
    flash_cams: Iterable[str] = (),
    score_col: str = "score",
) -> pd.DataFrame:
    """One row per (split, subgroup) with fixed-threshold metrics, PR-AUCs and the
    primary metric with a threshold re-chosen on that subgroup (``empty_removed_oracle``).

    ``recall`` and ``empty_removed`` use the fixed ``threshold`` (chosen on validation);
    their CIs keep the threshold fixed. ``empty_removed_oracle`` re-chooses the threshold in
    every bootstrap replicate.
    """
    rows = []
    for split, d in df.groupby("split", sort=False):
        for group, mask in subgroup_masks(d, flash_cams).items():
            g = d[mask]
            if g.empty:
                continue
            y = g["label"].to_numpy().astype(int)
            s = g[score_col].to_numpy(dtype=float)
            b = g["burst_id"].to_numpy()
            row = {"split": split, "location_type": location_type(str(split)), "group": group}
            m = metrics_at(y, s, threshold)
            row.update({k: m[k] for k in ("n", "n_non_empty", "n_empty", "threshold")})
            _with_ci(row, "recall", y, s, b, partial(recall_at, threshold=threshold), n_boot, seed)
            _with_ci(
                row,
                "empty_removed",
                y,
                s,
                b,
                partial(specificity_at, threshold=threshold),
                n_boot,
                seed,
            )
            row["precision"] = m["precision"]
            row["pr_auc"] = pr_auc(y, s)
            row["pr_auc_empty"] = pr_auc_empty(y, s)
            _with_ci(
                row,
                "empty_removed_oracle",
                y,
                s,
                b,
                partial(_oracle, target_recall=target_recall),
                n_boot,
                seed,
            )
            rows.append(row)
    return pd.DataFrame(rows)
