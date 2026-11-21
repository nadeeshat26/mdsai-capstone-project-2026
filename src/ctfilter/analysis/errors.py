"""Error analysis of the frozen models on the test splits (Step 9).

Outcomes at the frozen threshold: ``missed_animal`` (non-empty, discarded), ``kept_animal``,
``kept_empty`` (empty, kept), ``removed_empty``. Likely causes, from existing fields only:

- ``small``: largest annotated box below ``small_frac`` of the image (non-empty frames only;
  ``max_bbox_frac`` from the CCT bounding boxes, missing when a frame has no box);
- ``ir_night``: infrared night frame (``is_night``); ``lowlight``: dark colour frame;
- ``blur``: Laplacian variance below the given per-lighting threshold (the bottom decile of
  *train* frames of the same lighting, because sharpness falls with darkness as well as blur).

``primary_cause`` is the first flag in :data:`CAUSES` order, else ``other`` (occlusion,
camouflage, ... are not in the metadata: reviewed manually on a sample).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CAUSES = ("small", "ir_night", "lowlight", "blur")
OUTCOMES = ("missed_animal", "kept_animal", "kept_empty", "removed_empty")


def blur_thresholds(train: pd.DataFrame, quantile: float = 0.10) -> dict[str, float]:
    """``{"colour": t, "ir_night": t}``: the ``quantile`` of train Laplacian variance per
    lighting (``blur_lapvar``, ``is_night`` columns)."""
    night = train["is_night"].fillna(False).astype(bool)
    return {
        "colour": float(train.loc[~night, "blur_lapvar"].quantile(quantile)),
        "ir_night": float(train.loc[night, "blur_lapvar"].quantile(quantile)),
    }


def error_table(
    df: pd.DataFrame,
    threshold: float,
    blur_thr: dict[str, float],
    small_frac: float = 0.01,
) -> pd.DataFrame:
    """``df`` (``label, score, is_night, is_lowlight, max_bbox_frac, blur_lapvar``) plus
    ``keep``, ``outcome``, one boolean column per cause and ``primary_cause``."""
    out = df.copy()
    y = out["label"].astype(int).to_numpy()
    keep = out["score"].to_numpy(dtype=float) >= threshold
    out["keep"] = keep
    out["outcome"] = np.select(
        [(y == 1) & ~keep, (y == 1) & keep, (y == 0) & keep],
        ["missed_animal", "kept_animal", "kept_empty"],
        "removed_empty",
    )
    night = out["is_night"].fillna(False).astype(bool)
    lap_thr = np.where(night, blur_thr["ir_night"], blur_thr["colour"])
    out["small"] = (y == 1) & (out["max_bbox_frac"].fillna(np.inf) < small_frac).to_numpy()
    out["ir_night"] = night
    out["lowlight"] = out["is_lowlight"].fillna(False).astype(bool) & ~night
    out["blur"] = out["blur_lapvar"].to_numpy(dtype=float) < lap_thr
    out["primary_cause"] = "other"
    for c in reversed(CAUSES):  # first cause in CAUSES order wins
        out.loc[out[c], "primary_cause"] = c
    return out


def cause_summary(tab: pd.DataFrame) -> pd.DataFrame:
    """Per split, error type and cause: number of errors with the flag, their share of the
    errors, the flag's share of all frames of that class (base rate) and the error rate
    within flagged frames (e.g. the miss rate of small animals)."""
    rows = []
    for split, d in tab.groupby("split", sort=False):
        for err, cls in (("missed_animal", 1), ("kept_empty", 0)):
            frames = d[d["label"].astype(int) == cls]
            errors = frames[frames["outcome"] == err]
            for cause in (*CAUSES, "any"):
                flag = (
                    frames[list(CAUSES)].any(axis=1) if cause == "any" else frames[cause]
                ).to_numpy()
                eflag = flag[(frames["outcome"] == err).to_numpy()]
                rows.append(
                    {
                        "split": split,
                        "error": err,
                        "cause": cause,
                        "n_errors": int(eflag.sum()),
                        "share_of_errors": float(eflag.mean()) if len(errors) else np.nan,
                        "base_rate": float(flag.mean()) if len(frames) else np.nan,
                        "error_rate_flagged": (
                            float(eflag.sum() / flag.sum()) if flag.sum() else np.nan
                        ),
                        "error_rate_unflagged": (
                            float((len(errors) - eflag.sum()) / (~flag).sum())
                            if (~flag).sum()
                            else np.nan
                        ),
                        "n_class": int(len(frames)),
                        "n_errors_total": int(len(errors)),
                    }
                )
    return pd.DataFrame(rows)


def review_sample(tab: pd.DataFrame, n: int = 40, seed: int = 42) -> pd.DataFrame:
    """Random sample of missed animals without a metadata cause, for manual tagging
    (``manual_tag``: occlusion / camouflage / edge / tiny_unboxed / other)."""
    other = tab[(tab["outcome"] == "missed_animal") & (tab["primary_cause"] == "other")]
    s = other.sample(min(n, len(other)), random_state=seed) if len(other) else other
    cols = ["image_id", "file_name", "split", "location", "score", "max_bbox_frac", "categories"]
    return s[[c for c in cols if c in s]].assign(manual_tag="")
