"""Build the processed metadata table (``metadata.parquet``) from raw metadata + image stats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ctfilter.data.bursts import assign_bursts, burst_report
from ctfilter.data.daynight import tag_night
from ctfilter.data.labels import add_labels, label_report
from ctfilter.data.metadata import find_annotations_dir, load_metadata
from ctfilter.data.splits import resplit_cis_val
from ctfilter.utils.logging import get_logger

log = get_logger(__name__)

REQUIRED_COLUMNS = ("label", "burst_id", "burst_method", "is_night")


def build_table(
    cfg: dict[str, Any], stats: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Metadata -> labels -> re-split -> bursts -> (image stats, day/night).

    Args:
        cfg: data config (``paths``, ``labels``, ``resplit``, ``bursts``, ``daynight``).
        stats: per-image statistics from :func:`ctfilter.data.cache.build_cache`
            (``file_name, channel_diff, brightness, img_width, img_height``). If None,
            ``is_night`` and the stat columns are left missing.

    Returns:
        The table and a report dict (label/burst/day-night summaries).
    """
    df = load_metadata(find_annotations_dir(cfg["paths"]["annotations_root"]))

    lab = cfg.get("labels", {})
    df = add_labels(
        df,
        empty_category=lab.get("empty_category", "empty"),
        vehicle_categories=tuple(lab.get("vehicle_categories", ["car"])),
    )

    rs = cfg.get("resplit", {})
    df = resplit_cis_val(df, train_frac=rs.get("cis_val_train_frac", 0.5), seed=rs.get("seed", 42))

    df = assign_bursts(df, gap_seconds=cfg.get("bursts", {}).get("gap_seconds", 3.0))

    threshold = cfg.get("daynight", {}).get("threshold")
    if stats is not None:
        keep = ["file_name", "channel_diff", "brightness", "img_width", "img_height"]
        df = df.merge(stats[keep], on="file_name", how="left", validate="one_to_one")
        df["is_night"] = tag_night(df, threshold)
        lowlight_thr = cfg.get("daynight", {}).get("lowlight_brightness", 60.0)
        df["is_lowlight"] = (~df["is_night"]) & (df["brightness"] < lowlight_thr)
    else:
        for c in ("channel_diff", "brightness", "img_width", "img_height"):
            df[c] = float("nan")
        df["is_night"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
        df["is_lowlight"] = pd.Series(pd.NA, index=df.index, dtype="boolean")

    report = {
        "labels": label_report(df),
        "bursts": burst_report(df),
        "split_sizes": df["split"].value_counts().to_dict(),
        "daynight_threshold": threshold,
    }
    if stats is not None:
        report["night_share_by_split_label"] = (
            df.groupby(["split", "label"])["is_night"].mean().round(4).unstack().to_dict()
        )
        report["missing_stats"] = int(df["channel_diff"].isna().sum())
        report["n_night_ir"] = int(df["is_night"].sum())
        report["n_lowlight"] = int(df["is_lowlight"].sum())
        report["lowlight_by_location"] = (
            df.loc[df["is_lowlight"].fillna(False), "location"].value_counts().head(10).to_dict()
        )
    return df, report


def check_table(df: pd.DataFrame, require_night: bool = True) -> None:
    """Fail loudly if required columns are missing or contain nulls."""
    for c in REQUIRED_COLUMNS:
        if c not in df:
            raise ValueError(f"metadata table lacks column {c}")
        if c == "is_night" and not require_night:
            continue
        n = df[c].isna().sum()
        if n:
            raise ValueError(f"column {c} has {n} missing values")


def save_table(df: pd.DataFrame, processed_dir: str | Path) -> Path:
    """Write ``metadata.parquet`` (``categories`` stored as a list column)."""
    out = Path(processed_dir) / "metadata.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("Wrote %s (%d rows, %d columns)", out, len(df), df.shape[1])
    return out
