"""Run the exploratory data analysis on processed data.

Usage:
    python scripts/run_eda.py --config configs/data_colab.yaml

Reads ``<processed_dir>/metadata.parquet`` and the 224 px cache; writes
``<results_dir>/figures/eda_*.png`` and ``<results_dir>/eda/eda_summary.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ctfilter.analysis.eda import run_eda
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.version import code_version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    processed, results = Path(paths["processed_dir"]), Path(paths["results_dir"])
    df = pd.read_parquet(processed / "metadata.parquet")
    for col in ("max_bbox_frac", "is_lowlight"):
        if col not in df:
            raise SystemExit(f"metadata.parquet lacks {col}: re-run prepare_data.py --stage table")
    image_dir = Path(paths["cache_dir"]) / f"img{max(cfg['cache']['sizes'])}"
    summary = run_eda(
        df,
        image_dir,
        results / "figures",
        blur_cache=processed / "blur.parquet",
        workers=args.workers,
    )
    summary["code_version"] = code_version()
    write_json(summary, results / "eda" / "eda_summary.json")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("figures",)}, indent=1, default=str
        )
    )


if __name__ == "__main__":
    main()
