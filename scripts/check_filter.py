"""Check that the batch filter reproduces a run's saved validation scores.

Usage (after ``ctfilter filter`` on a folder made by make_sample.py):
    python scripts/check_filter.py --config configs/data_colab.yaml --run mobilenet_fe \
        --decisions /content/check_out/decisions.csv

Matches files by name to ``<results_dir>/<run>/scores.parquet`` and reports the score
differences and how many keep/discard decisions differ at the run's threshold. Exits with an
error if any score differs by more than ``--tol``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.utils.io import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--decisions", required=True)
    parser.add_argument("--tol", type=float, default=1e-3, help="max allowed |score difference|")
    args = parser.parse_args()

    run_dir = Path(load_config(args.config)["paths"]["results_dir"]) / args.run
    saved = pd.read_parquet(run_dir / "scores.parquet")
    saved["file"] = saved["file_name"].map(lambda f: Path(f).name)
    threshold = json.loads((run_dir / "run_info.json").read_text())["threshold"]
    dec = pd.read_csv(args.decisions)
    dec["file"] = dec["file"].map(lambda f: Path(f).name)
    m = dec.merge(saved[["file", "split", "label", "score"]], on="file", suffixes=("", "_saved"))
    if len(m) < len(dec):
        print(f"warning: {len(dec) - len(m)} files not found in {run_dir.name} scores")
    if m["score"].isna().any():
        raise SystemExit(f"{int(m['score'].isna().sum())} files could not be read by the filter")
    diff = (m["score"] - m["score_saved"]).abs()
    saved_dec = np.where(m["score_saved"] >= threshold, "keep", "discard")
    flips = int((saved_dec != m["decision"]).sum())
    print(
        f"{len(m)} files matched ({m['split'].value_counts().to_dict()}); "
        f"|score diff| max {diff.max():.2e}, median {diff.median():.2e}; "
        f"decisions differing at threshold {threshold:.4f}: {flips}"
    )
    print("filter decisions vs labels: " + str(pd.crosstab(m["label"], m["decision"]).to_dict()))
    if diff.max() > args.tol:
        raise SystemExit(f"max score difference {diff.max():.3g} exceeds tol {args.tol}")


if __name__ == "__main__":
    main()
