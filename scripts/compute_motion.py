"""Compute per-frame motion features from the letterbox cache (Step 7).

Usage (Colab, after ``prepare_data.py --stage restore-cache``):
    python scripts/compute_motion.py --config configs/motion_colab.yaml

Writes ``<results_dir>/<output>/motion_features.parquet`` (``output`` default ``motion``; one
row per frame of the configured
splits: image_id, split, burst_id, frame_num, burst_len, has_motion, n_neighbours,
changed_frac, largest_blob_frac, mean_diff), ``config.json``, ``run_info.json`` and a visual
check figure of example *train* bursts (``results/figures/motion_train_examples.png``; skipped
when ``figure`` is null).
Features use no labels; test splits are refused unless ``--allow-test`` (Step 9).
"""

from __future__ import annotations

import argparse
import os
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ctfilter.data.cache import content_box
from ctfilter.features.motion import (
    MotionParams,
    burst_features,
    content_mask,
    difference_map,
    motion_mask,
    preprocess,
)
from ctfilter.utils.hardware import hardware_info
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.version import code_version

log = get_logger("compute_motion")
TEST_SPLITS = {"cis_test", "trans_test"}


def read(image_dir: Path, file_name: str) -> np.ndarray:
    with Image.open(image_dir / file_name) as im:
        return np.asarray(im.convert("RGB"))


def burst_rows(group: pd.DataFrame, image_dir: Path, size: int, p: MotionParams) -> list[dict]:
    """Feature rows for one burst (``group`` sorted by frame_num)."""
    sizes = set(zip(group["img_width"], group["img_height"], strict=True))
    w, h = next(iter(sizes))
    try:
        if len(sizes) > 1:
            raise ValueError(f"frames of different sizes {sorted(sizes)}")
        frames = [read(image_dir, f) for f in group["file_name"]]
        feats = burst_features(frames, content_box(int(w), int(h), size), p)
        err = None
    except Exception as e:  # noqa: BLE001 - recorded per burst, checked after the run
        feats = [{} for _ in range(len(group))]
        err = f"{type(e).__name__}: {e}"
    return [
        {"image_id": i, **f, "error": err} for i, f in zip(group["image_id"], feats, strict=True)
    ]


def _job(args, image_dir: Path, size: int, p: MotionParams) -> list[dict]:
    return burst_rows(args[1], image_dir, size, p)


def example_figure(df: pd.DataFrame, image_dir: Path, size: int, p: MotionParams, fcfg, out: Path):
    """Rows of example train bursts: frames, difference map and changed-pixel mask."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[(df["split"] == fcfg["split"]) & (df["burst_len"] == 3)]
    rng = np.random.default_rng(42)
    picks = []
    for label, n in ((0, fcfg["n_empty"]), (1, fcfg["n_non_empty"])):
        ids = d.loc[d["label"] == label, "burst_id"].drop_duplicates()
        picks += [(label, b) for b in rng.choice(ids.to_numpy(), size=n, replace=False)]
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 2.6 * len(picks)))
    for r, (label, b) in enumerate(picks):
        g = d[d["burst_id"] == b].sort_values("frame_num")
        frames = [read(image_dir, f) for f in g["file_name"]]
        box = content_box(int(g["img_width"].iloc[0]), int(g["img_height"].iloc[0]), size)
        grey = [preprocess(f, p.blur_sigma) for f in frames]
        mask = content_mask(grey[1].shape, box, p.exclude_top, p.exclude_bottom)
        diff = difference_map(grey[1], [grey[0], grey[2]], mask, p)
        changed = motion_mask(diff, mask, p)
        night = "IR night" if bool(g["is_night"].iloc[1]) else "colour"
        panels = [*frames, diff, changed]
        n_px, frac = int(changed.sum()), changed.sum() / mask.sum()
        titles = [
            "frame 1",
            "frame 2 (scored)",
            "frame 3",
            "min |diff| (normalised)",
            f"mask: {n_px} px ({frac:.4f})",
        ]
        for c, (img, t) in enumerate(zip(panels, titles, strict=True)):
            ax = axes[r, c]
            ax.imshow(
                img,
                cmap="gray" if c >= 3 else None,
                vmin=0 if c == 3 else None,
                vmax=3 * p.diff_threshold if c == 3 else None,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(t, fontsize=9)
            if c >= 3:  # shade what is ignored (padding + overlay strips)
                shade = np.ma.masked_where(mask, np.ones(mask.shape))
                ax.imshow(shade, cmap="Reds", alpha=0.3, vmin=0, vmax=1)
        axes[r, 0].set_ylabel(f"{'empty' if label == 0 else 'animal'}\n{night}", fontsize=9)
    fig.suptitle(
        f"Motion check on train bursts (sigma {p.blur_sigma}, threshold {p.diff_threshold}, "
        f"opening {p.open_kernel}, mean -> {p.target_mean}, strips {p.exclude_top}/"
        f"{p.exclude_bottom}); red = ignored"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-test", action="store_true", help="Step 9 only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths, size = cfg["paths"], int(cfg["image_size"])
    splits = set(cfg["splits"])
    if splits & TEST_SPLITS and not args.allow_test:
        raise SystemExit(f"test splits {sorted(splits & TEST_SPLITS)} need --allow-test (Step 9)")
    p = MotionParams.from_dict(cfg["motion"])
    image_dir = Path(paths["cache_dir"]) / f"img{size}"
    if not image_dir.is_dir():
        raise SystemExit(f"{image_dir} missing: run prepare_data.py --stage restore-cache")

    t0 = time.perf_counter()
    meta = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")
    df = meta[meta["split"].isin(splits)].sort_values(["burst_id", "frame_num"])
    groups = list(df.groupby("burst_id", sort=False))
    workers = cfg.get("workers") or os.cpu_count() or 1
    log.info("%d frames in %d bursts, %d workers, %s", len(df), len(groups), workers, p)
    fn = partial(_job, image_dir=image_dir, size=size, p=p)
    with Pool(workers) as pool:
        rows = [
            r for rs in tqdm(pool.imap(fn, groups, chunksize=16), total=len(groups)) for r in rs
        ]
    feats = pd.DataFrame(rows)
    keep = ["image_id", "split", "burst_id", "frame_num", "burst_len"]
    out_df = df[keep].merge(feats, on="image_id", how="left", validate="one_to_one")
    n_err = int(out_df["error"].notna().sum())
    if n_err:
        log.warning("%d frames failed: %s", n_err, out_df["error"].dropna().unique()[:3])

    out = Path(paths["results_dir"]) / cfg.get("output", "motion")
    out.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out / "motion_features.parquet", index=False)
    fig = (
        example_figure(
            meta,
            image_dir,
            size,
            p,
            cfg["figure"],
            Path(paths["results_dir"]) / "figures" / "motion_train_examples.png",
        )
        if cfg.get("figure")
        else None
    )
    write_json(cfg, out / "config.json")
    write_json(
        {
            "run_name": cfg.get("output", "motion"),
            "code_version": code_version(),
            "hardware": hardware_info(),
            "params": p.__dict__,
            "n_frames": out_df["split"].value_counts().to_dict(),
            "n_errors": n_err,
            "seconds": round(time.perf_counter() - t0, 1),
        },
        out / "run_info.json",
    )
    summary = out_df.groupby(["split", "has_motion"])[["changed_frac", "largest_blob_frac"]]
    print(summary.median().round(4).to_string())
    print(f"\n{len(out_df)} frames, {n_err} errors -> {out}; figure {fig}")


if __name__ == "__main__":
    main()
