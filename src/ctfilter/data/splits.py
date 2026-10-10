"""Split adjustments.

CCT20's ``train`` split contains no empty images (all empties at seen locations were
placed in ``cis_val``/``cis_test``). To train a keep/discard classifier, ``cis_val`` is
split by burst into a part merged into training and a part kept for validation.

The official split also places 224 bursts partly in ``train`` and partly in ``cis_val``.
Those bursts are always moved wholly to training so no burst spans train/validation.
See docs/decisions.md (2026-11-24).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctfilter.utils.seed import DEFAULT_SEED


def is_empty_image(categories: list[str]) -> bool:
    """True if an image's only category is ``empty`` (complement of the label rule)."""
    return all(c == "empty" for c in categories)


def resplit_cis_val(
    df: pd.DataFrame,
    train_frac: float = 0.5,
    seed: int = DEFAULT_SEED,
    group_col: str = "seq_id",
) -> pd.DataFrame:
    """Move a burst-grouped, stratified fraction of ``cis_val`` into ``train``.

    1. ``cis_val`` bursts that also have frames in ``train`` are moved to ``train``.
    2. The remaining ``cis_val`` bursts are stratified by whether they contain any
       non-empty frame; within each stratum, bursts are shuffled with ``seed`` and
       moved greedily (by image count) until ``train_frac`` of that stratum's images
       -- counting the forced bursts from step 1 -- is in ``train``.

    Bursts are never split. Returns a copy with an updated ``split`` column and an
    ``orig_split`` column holding the official split.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    out = df.copy()
    if "orig_split" not in out.columns:
        out["orig_split"] = out["split"]

    cis = out[out["orig_split"] == "cis_val"]
    train_bursts = set(out.loc[out["orig_split"] == "train", group_col])
    burst_has_animal = cis.groupby(group_col)["categories"].apply(
        lambda s: any(not is_empty_image(c) for c in s)
    )
    burst_size = cis.groupby(group_col).size()
    forced = {b for b in burst_size.index if b in train_bursts}

    rng = np.random.default_rng(seed)
    to_train: set[str] = set(forced)
    for stratum in (False, True):
        in_stratum = burst_has_animal[burst_has_animal == stratum].index
        target = train_frac * burst_size[in_stratum].sum()
        taken = burst_size[[b for b in in_stratum if b in forced]].sum()
        free = np.array(sorted(b for b in in_stratum if b not in forced))
        rng.shuffle(free)
        for b in free:
            if taken >= target:
                break
            to_train.add(b)
            taken += burst_size[b]

    moved = out["orig_split"].eq("cis_val") & out[group_col].isin(to_train)
    out.loc[moved, "split"] = "train"
    return out
