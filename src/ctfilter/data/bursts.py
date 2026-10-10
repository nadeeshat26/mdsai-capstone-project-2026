"""Group images into bursts (camera-trigger sequences).

Primary method: the dataset's ``seq_id``. Fallback (for rows with a missing ``seq_id``,
or when forced): consecutive images at the same location whose timestamps are within
``gap_seconds`` of the previous image form one burst. ``burst_method`` records which
method produced each row's ``burst_id``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ctfilter.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_GAP_SECONDS = 3.0


def bursts_from_timestamps(df: pd.DataFrame, gap_seconds: float = DEFAULT_GAP_SECONDS) -> pd.Series:
    """Burst ids from timestamps: new burst at each location change or gap > ``gap_seconds``.

    Rows without a timestamp each become their own single-image burst.
    Returns a Series of string ids aligned with ``df.index``.
    """
    order = df.sort_values(["location", "datetime", "file_name"], kind="mergesort")
    gap = order.groupby("location")["datetime"].diff().dt.total_seconds()
    new = gap.isna() | (gap > gap_seconds) | order["datetime"].isna()
    counter = new.cumsum()
    ids = "ts_" + order["location"].astype(str) + "_" + counter.astype(str)
    return ids.reindex(df.index)


def assign_bursts(
    df: pd.DataFrame,
    gap_seconds: float = DEFAULT_GAP_SECONDS,
    force_timestamps: bool = False,
) -> pd.DataFrame:
    """Add ``burst_id``, ``burst_method`` and ``burst_len`` columns.

    ``seq_id`` is used where present (unless ``force_timestamps``); remaining rows get
    timestamp-based bursts computed among themselves. ``burst_len`` is the number of
    images in the burst present in ``df`` (may be below ``seq_num_frames`` when frames
    are absent from CCT20).
    """
    out = df.copy()
    use_seq = (
        pd.Series(False, index=out.index)
        if force_timestamps or "seq_id" not in out
        else out["seq_id"].notna() & out["seq_id"].astype(str).str.len().gt(0)
    )
    out["burst_id"] = out["seq_id"].where(use_seq) if "seq_id" in out else None
    out["burst_method"] = "seq_id"
    fallback = ~use_seq
    if fallback.any():
        out.loc[fallback, "burst_id"] = bursts_from_timestamps(out[fallback], gap_seconds)
        out.loc[fallback, "burst_method"] = f"timestamp_gap_{gap_seconds:g}s"
    out["burst_len"] = out.groupby("burst_id")["burst_id"].transform("size").astype("int32")
    return out


def burst_report(df: pd.DataFrame) -> dict[str, Any]:
    """Summary of burst assignment for logging/decisions."""
    g = df.groupby("burst_id")
    report: dict[str, Any] = {
        "methods": df["burst_method"].value_counts().to_dict(),
        "n_bursts": int(g.ngroups),
        "burst_len_counts": g.size().value_counts().sort_index().to_dict(),
        "bursts_spanning_splits": int((g["split"].nunique() > 1).sum()),
        "bursts_spanning_locations": int((g["location"].nunique() > 1).sum()),
    }
    if "seq_num_frames" in df:
        incomplete = g.size() < g["seq_num_frames"].first()
        report["incomplete_seq_bursts"] = int(incomplete.sum())
    log.info(
        "Bursts: %d (methods %s); %d span >1 split",
        report["n_bursts"],
        report["methods"],
        report["bursts_spanning_splits"],
    )
    return report
