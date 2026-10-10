"""Binary keep/discard labels.

Label rule: an image is non-empty (label 1) if it has any annotation whose category is
not ``empty``; otherwise it is empty (label 0). Vehicles (``car``) are therefore
non-empty; they are flagged with ``has_vehicle`` and reported as a separate breakdown.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ctfilter.utils.logging import get_logger

log = get_logger(__name__)

EMPTY = "empty"
VEHICLES: tuple[str, ...] = ("car",)


def binary_label(categories: list[str], empty_category: str = EMPTY) -> int:
    """1 if any category differs from ``empty_category``, else 0."""
    return int(any(c != empty_category for c in categories))


def add_labels(
    df: pd.DataFrame,
    empty_category: str = EMPTY,
    vehicle_categories: tuple[str, ...] = VEHICLES,
) -> pd.DataFrame:
    """Add ``label``, ``is_multilabel``, ``has_vehicle``, ``vehicle_only`` columns."""
    out = df.copy()
    cats = out["categories"]
    out["label"] = cats.map(lambda c: binary_label(c, empty_category)).astype("int8")
    out["is_multilabel"] = cats.map(len).gt(1)
    vset = set(vehicle_categories)
    out["has_vehicle"] = cats.map(lambda c: bool(vset.intersection(c)))
    out["vehicle_only"] = cats.map(lambda c: len(c) > 0 and set(c) <= vset)
    return out


def label_report(df: pd.DataFrame) -> dict[str, Any]:
    """Counts used to document how labels were assigned (logged + saved)."""
    by_split = (
        df.groupby("split")["label"]
        .agg(n="size", non_empty="sum")
        .assign(empty=lambda t: t["n"] - t["non_empty"])
    )
    multi = df[df["is_multilabel"]]
    report = {
        "by_split": by_split.to_dict(orient="index"),
        "n_multilabel": int(len(multi)),
        "multilabel_with_empty": int(multi["categories"].map(lambda c: EMPTY in c).sum()),
        "n_has_vehicle": int(df["has_vehicle"].sum()),
        "n_vehicle_only": int(df["vehicle_only"].sum()),
        "vehicle_handling": "label 1 (non-empty) per label rule; flagged has_vehicle",
        "category_counts": df["categories"].explode().value_counts().to_dict(),
    }
    log.info(
        "Labels: %d multi-label images (%d include 'empty'); %d with vehicle (%d vehicle-only)",
        report["n_multilabel"],
        report["multilabel_with_empty"],
        report["n_has_vehicle"],
        report["n_vehicle_only"],
    )
    return report
