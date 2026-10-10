"""Verification of the downloaded dataset against expected split sizes and files on disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ctfilter.utils.logging import get_logger

log = get_logger(__name__)


class VerificationError(RuntimeError):
    """Raised when the dataset does not match expectations."""


def check_split_sizes(df: pd.DataFrame, expected: dict[str, int]) -> dict[str, int]:
    """Compare image counts per split with ``expected``; raise on any mismatch."""
    counts = df["split"].value_counts().to_dict()
    bad = {s: (counts.get(s, 0), n) for s, n in expected.items() if counts.get(s, 0) != n}
    if bad:
        msg = ", ".join(f"{s}: got {g}, expected {e}" for s, (g, e) in bad.items())
        raise VerificationError(f"Split size mismatch: {msg}")
    return {s: counts[s] for s in expected}


def check_integrity(df: pd.DataFrame) -> None:
    """Basic consistency checks on the metadata table."""
    dup = df["image_id"].duplicated()
    if dup.any():
        raise VerificationError(f"{dup.sum()} image_ids appear in more than one split/row")
    no_cat = df["categories"].map(len).eq(0)
    if no_cat.any():
        raise VerificationError(f"{no_cat.sum()} images have no annotation")
    seen = set(df.loc[df["split"].isin(["train", "cis_val", "cis_test"]), "location"])
    unseen = set(df.loc[df["split"].isin(["trans_val", "trans_test"]), "location"])
    if seen & unseen:
        raise VerificationError(f"Locations in both cis and trans splits: {sorted(seen & unseen)}")


def check_files(df: pd.DataFrame, images_dir: str | Path) -> int:
    """Raise if any ``file_name`` is missing under ``images_dir``; return number found."""
    images_dir = Path(images_dir)
    present = {p.name for p in images_dir.iterdir()} if images_dir.is_dir() else set()
    missing = df.loc[~df["file_name"].isin(present), "file_name"]
    if len(missing):
        raise VerificationError(
            f"{len(missing)} of {len(df)} image files missing in {images_dir}, "
            f"e.g. {missing.head(3).tolist()}"
        )
    return len(df)


def verify(
    df: pd.DataFrame, expected: dict[str, int], images_dir: str | Path | None
) -> dict[str, Any]:
    """Run all checks; return a summary dict. ``images_dir=None`` skips the file check."""
    sizes = check_split_sizes(df, expected)
    log.info("Split sizes OK: %s", sizes)
    check_integrity(df)
    log.info("Integrity OK: unique ids, all annotated, cis/trans locations disjoint")
    summary: dict[str, Any] = {"split_sizes": sizes, "n_images": len(df)}
    if images_dir is None:
        log.warning("Image file check skipped (images not downloaded here)")
        summary["files_checked"] = False
    else:
        summary["files_found"] = check_files(df, images_dir)
        summary["files_checked"] = True
        log.info("All %d image files present in %s", summary["files_found"], images_dir)
    return summary
