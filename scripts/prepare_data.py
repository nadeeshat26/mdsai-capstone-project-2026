"""Data preparation entry point.

Stages:
    download        download + extract archives (``--only annotations`` to limit)
    verify          split sizes, integrity, image files on disk (``--skip-files``)
    cache           letterbox-resize all images to the configured sizes, compute image
                    stats (channel_diff, brightness); writes image_stats.parquet
    pack-cache      tar each cache size into processed_dir (for Drive)
    restore-cache   extract cache tars from processed_dir to cache_dir
    daynight-figs   histogram + sample grids to validate the day/night threshold
    table           labels, re-split, bursts, day/night -> metadata.parquet

Usage:
    python scripts/prepare_data.py --config configs/data_colab.yaml --stage cache
On a laptop use ``--config configs/data.yaml``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ctfilter.data.cache import build_cache, pack_cache, restore_cache
from ctfilter.data.daynight import save_histogram, save_sample_grid
from ctfilter.data.download import download_all
from ctfilter.data.metadata import find_annotations_dir, find_images_dir, load_metadata
from ctfilter.data.prepare import build_table, check_table, save_table
from ctfilter.data.verify import verify
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.version import code_version

log = get_logger("prepare_data")
STAGES = ["download", "verify", "cache", "pack-cache", "restore-cache", "daynight-figs", "table"]


def stage_verify(cfg: dict, skip_files: bool) -> None:
    paths = cfg["paths"]
    df = load_metadata(find_annotations_dir(paths["annotations_root"]))
    images_dir = None
    if not skip_files:
        images_dir = find_images_dir(paths["images_root"], df["file_name"].iloc[0])
    summary = verify(df, cfg["expected_split_sizes"], images_dir)
    summary["images_dir"] = str(images_dir) if images_dir else None
    write_json(summary, Path(paths["processed_dir"]) / "verify_summary.json")


def stage_cache(cfg: dict) -> None:
    paths, c = cfg["paths"], cfg["cache"]
    df = load_metadata(find_annotations_dir(paths["annotations_root"]))
    src = find_images_dir(paths["images_root"], df["file_name"].iloc[0])
    stats = build_cache(
        df["file_name"].tolist(),
        src,
        paths["cache_dir"],
        sizes=c["sizes"],
        jpeg_quality=c["jpeg_quality"],
        stat_size=c["stat_size"],
        workers=c.get("workers"),
    )
    out = Path(paths["processed_dir"]) / "image_stats.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(out, index=False)
    log.info(
        "Wrote %s; channel_diff quantiles: %s",
        out,
        stats["channel_diff"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_dict(),
    )
    if stats["error"].notna().any():
        raise SystemExit(f"{stats['error'].notna().sum()} images failed to cache")


def load_stats(cfg: dict) -> pd.DataFrame | None:
    p = Path(cfg["paths"]["processed_dir"]) / "image_stats.parquet"
    return pd.read_parquet(p) if p.exists() else None


def stage_daynight_figs(cfg: dict) -> None:
    paths = cfg["paths"]
    stats = load_stats(cfg)
    if stats is None:
        raise SystemExit("image_stats.parquet missing: run --stage cache first")
    thr = cfg["daynight"]["threshold"]
    fig_dir = Path(paths["results_dir"]) / "figures"
    save_histogram(stats, fig_dir / "daynight_channel_diff_hist.png", thr)
    img_dir = Path(paths["cache_dir"]) / f"img{max(cfg['cache']['sizes'])}"
    save_sample_grid(stats, img_dir, fig_dir / "daynight_samples.png", thr)
    log.info("Night share at threshold %g: %.3f", thr, (stats["channel_diff"] < thr).mean())
    log.info("Figures in %s", fig_dir)


def stage_table(cfg: dict) -> None:
    paths = cfg["paths"]
    stats = load_stats(cfg)
    if stats is None:
        log.warning("image_stats.parquet missing: is_night will be empty (run --stage cache)")
    df, report = build_table(cfg, stats)
    check_table(df, require_night=stats is not None)
    save_table(df, paths["processed_dir"])
    report["code_version"] = code_version()
    write_json(report, Path(paths["processed_dir"]) / "prepare_report.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--only", nargs="*", help="download: only these named entries")
    parser.add_argument("--skip-files", action="store_true", help="verify: skip image file check")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    if args.stage == "download":
        download_all(cfg, names=args.only)
    elif args.stage == "verify":
        stage_verify(cfg, args.skip_files)
    elif args.stage == "cache":
        stage_cache(cfg)
    elif args.stage == "pack-cache":
        for s in cfg["cache"]["sizes"]:
            pack_cache(paths["cache_dir"], s, paths["processed_dir"])
    elif args.stage == "restore-cache":
        for s in cfg["cache"]["sizes"]:
            restore_cache(paths["processed_dir"], s, paths["cache_dir"])
    elif args.stage == "daynight-figs":
        stage_daynight_figs(cfg)
    elif args.stage == "table":
        stage_table(cfg)


if __name__ == "__main__":
    main()
