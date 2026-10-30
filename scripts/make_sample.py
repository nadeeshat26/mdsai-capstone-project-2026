"""Copy a small, fixed sample of original validation images into a folder (demo / checks).

Usage (Colab, after the raw images are extracted):
    python scripts/make_sample.py --config configs/data_colab.yaml --out /content/sample \
        --n-non-empty 40 --n-empty 20

Frames are drawn with a fixed seed, half IR night and half colour per class where possible,
at most ``--per-burst`` frames per burst (0 = no limit). Writes the images flat into
``--out`` plus ``--out/labels.csv`` (ground truth for the dashboard / sanity checks; the filter
ignores non-image files). Test splits are refused.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.data.metadata import find_images_dir
from ctfilter.utils.io import load_config

TEST_SPLITS = {"cis_test", "trans_test"}
COLUMNS = ["file_name", "image_id", "split", "location", "burst_id", "label", "is_night"]


def pick(df: pd.DataFrame, n: int, per_burst: int, rng: np.random.Generator) -> pd.DataFrame:
    """``n`` rows, half night / half colour where possible, <= ``per_burst`` per burst."""
    d = df.sample(frac=1.0, random_state=int(rng.integers(2**31)))
    if per_burst:
        d = d.groupby("burst_id", sort=False).head(per_burst)
    night = d[d["is_night"].fillna(False).astype(bool)]
    colour = d.drop(night.index)
    n_night = min(len(night), max(n // 2, n - len(colour)))
    out = pd.concat([night.head(n_night), colour.head(n - n_night)])
    if len(out) < n:
        raise SystemExit(f"only {len(out)} frames available, {n} requested")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="trans_val")
    parser.add_argument("--n-non-empty", type=int, default=40)
    parser.add_argument("--n-empty", type=int, default=20)
    parser.add_argument("--per-burst", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.split in TEST_SPLITS:
        raise SystemExit("test splits are reserved for the final evaluation")

    cfg = load_config(args.config)
    paths = cfg["paths"]
    meta = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")
    meta = meta[meta["split"] == args.split]
    rng = np.random.default_rng(args.seed)
    sample = pd.concat(
        [
            pick(meta[meta["label"] == 1], args.n_non_empty, args.per_burst, rng),
            pick(meta[meta["label"] == 0], args.n_empty, args.per_burst, rng),
        ]
    ).sort_values("file_name")
    src = find_images_dir(paths["images_root"], sample["file_name"].iloc[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sample["file_name"]:
        shutil.copy2(src / f, out / Path(f).name)
    sample[COLUMNS].assign(file=sample["file_name"].map(lambda f: Path(f).name)).to_csv(
        out / "labels.csv", index=False
    )
    counts = sample.groupby(["label", "is_night"]).size().to_dict()
    print(f"{len(sample)} images from {args.split} -> {out} (label, is_night): {counts}")


if __name__ == "__main__":
    main()
