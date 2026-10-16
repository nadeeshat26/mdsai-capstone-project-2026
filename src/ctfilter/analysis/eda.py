"""Exploratory data analysis on the processed data (``metadata.parquet`` + image cache).

Every ``plot_*`` function saves one figure and returns ``(path, numbers)`` where
``numbers`` holds the key values quoted in the findings. ``run_eda`` runs everything and
writes ``eda_summary.json``. Used by ``scripts/run_eda.py`` and ``notebooks/01_eda.ipynb``.
"""

from __future__ import annotations

import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3, text and surface tokens.
NON_EMPTY = "#2a78d6"  # slot 1 blue
EMPTY = "#eb6834"  # slot 2 orange
THIRD = "#1baf7a"  # slot 3 aqua
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

SPLIT_ORDER = ["train", "cis_val", "trans_val", "cis_test", "trans_test"]
SEEN_SPLITS = {"train", "cis_val", "cis_test"}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "font.size": 9,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eda_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _night(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of IR-night rows (missing -> False)."""
    return df["is_night"].fillna(False).astype(bool)


def _day(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of rows known to be day (missing -> False)."""
    return (~df["is_night"].fillna(True)).astype(bool)


def _splits(df: pd.DataFrame) -> list[str]:
    return [s for s in SPLIT_ORDER if s in set(df["split"])]


# ---------------------------------------------------------------- class balance


def plot_class_balance_by_split(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Stacked bars of empty / non-empty counts per split, with empty share labelled."""
    splits = _splits(df)
    t = df.groupby("split")["label"].agg(n="size", non_empty="sum").loc[splits]
    t["empty"] = t["n"] - t["non_empty"]
    t["empty_share"] = t["empty"] / t["n"]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(splits))
    ax.bar(
        x,
        t["non_empty"],
        0.6,
        color=NON_EMPTY,
        label="non-empty (keep)",
        edgecolor=SURFACE,
        linewidth=2,
    )
    ax.bar(
        x,
        t["empty"],
        0.6,
        bottom=t["non_empty"],
        color=EMPTY,
        label="empty (discard)",
        edgecolor=SURFACE,
        linewidth=2,
    )
    for i, s in enumerate(splits):
        ax.text(
            i,
            t.loc[s, "n"],
            f"{t.loc[s, 'empty_share']:.1%} empty\nn={t.loc[s, 'n']:,}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_2,
        )
    ax.set_xticks(x, splits)
    ax.set_ylabel("images")
    ax.set_ylim(0, t["n"].max() * 1.18)
    ax.grid(axis="x", visible=False)
    ax.set_title("Empty frames are a minority in every split")
    ax.legend(loc="upper left")
    overall = 1 - df["label"].mean()
    return _save(fig, out_dir, "class_balance_split"), {
        "empty_share_by_split": t["empty_share"].round(4).to_dict(),
        "n_by_split": t["n"].to_dict(),
        "empty_share_overall": round(float(overall), 4),
    }


def plot_class_balance_by_location(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Empty share per camera location, seen vs unseen, sorted; bar label = image count."""
    g = (
        df.groupby("location")
        .agg(
            n=("label", "size"),
            empty_share=("label", lambda s: 1 - s.mean()),
            seen=("split", lambda s: s.isin(SEEN_SPLITS).any()),
        )
        .sort_values("empty_share", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colors = [NON_EMPTY if s else THIRD for s in g["seen"]]
    x = np.arange(len(g))
    ax.bar(x, g["empty_share"], 0.7, color=colors, edgecolor=SURFACE, linewidth=2)
    for i, (n, v) in enumerate(zip(g["n"], g["empty_share"], strict=True)):
        ax.text(i, v, f"{n:,}", ha="center", va="bottom", fontsize=6.5, color=TEXT_2, rotation=90)
    ax.set_xticks(x, g.index, fontsize=7)
    ax.set_xlabel("camera location (bar label = images)")
    ax.set_ylabel("share of empty frames")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, g["empty_share"].max() * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=NON_EMPTY),
            plt.Rectangle((0, 0), 1, 1, color=THIRD),
        ],
        labels=["seen (cis) location", "unseen (trans) location"],
        loc="upper right",
    )
    ax.set_title("Empty share varies strongly between cameras")
    return _save(fig, out_dir, "class_balance_location"), {
        "empty_share_by_location": g["empty_share"].round(4).to_dict(),
        "n_locations_seen": int(g["seen"].sum()),
        "n_locations_unseen": int((~g["seen"]).sum()),
        "empty_share_range": [
            round(float(g["empty_share"].min()), 4),
            round(float(g["empty_share"].max()), 4),
        ],
    }


# ---------------------------------------------------------------- day / night


def plot_daynight_by_class(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Share of IR-night frames per split for empty vs non-empty (grouped bars)."""
    splits = _splits(df)
    t = df.groupby(["split", "label"])["is_night"].mean().unstack().loc[splits]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(splits))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, t[1], w, color=NON_EMPTY, label="non-empty")
    ax.bar(x + w / 2 + 0.01, t[0], w, color=EMPTY, label="empty")
    ax.set_xticks(x, splits)
    ax.set_ylabel("share of IR-night frames")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Animals are photographed at night more often than empty frames")
    overall = df.groupby("label")["is_night"].mean()
    return _save(fig, out_dir, "daynight_by_class"), {
        "night_share_non_empty": round(float(overall.get(1, np.nan)), 4),
        "night_share_empty": round(float(overall.get(0, np.nan)), 4),
        "night_share_by_split_label": t.round(4).to_dict(),
        "n_lowlight": int(df.get("is_lowlight", pd.Series(dtype=bool)).fillna(False).sum()),
    }


# ---------------------------------------------------------------- bursts


def plot_burst_lengths(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Distribution of frames per burst (bursts counted once), by class of the burst."""
    b = df.groupby("burst_id").agg(length=("burst_len", "first"), any_animal=("label", "max"))
    lengths = sorted(b["length"].unique())
    t = (
        b.groupby(["length", "any_animal"])
        .size()
        .unstack(fill_value=0)
        .reindex(lengths, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(lengths))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, t.get(1, 0), w, color=NON_EMPTY, label="burst with animal")
    ax.bar(x + w / 2 + 0.01, t.get(0, 0), w, color=EMPTY, label="empty burst")
    ax.set_xticks(x, [str(v) for v in lengths])
    ax.set_xlabel("frames per burst (present in CCT20)")
    ax.set_ylabel("bursts")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Most bursts have 3 frames; single frames get no motion cue")
    single_img = (df["burst_len"] == 1).mean()
    mixed = df.groupby("burst_id")["label"].nunique().gt(1).sum()
    return _save(fig, out_dir, "burst_length"), {
        "n_bursts": int(len(b)),
        "bursts_by_length": b["length"].value_counts().sort_index().to_dict(),
        "share_images_in_single_frame_bursts": round(float(single_img), 4),
        "bursts_mixing_empty_and_animal": int(mixed),
    }


# ---------------------------------------------------------------- categories


def plot_categories(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Image counts per category (images with several categories count once per category)."""
    e = df[["split", "categories"]].explode("categories")
    e["group"] = np.where(e["split"].isin(SEEN_SPLITS), "seen (cis + train)", "unseen (trans)")
    t = e.groupby(["categories", "group"]).size().unstack(fill_value=0)
    t = t.loc[t.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(t))
    left = np.zeros(len(t))
    for col, color in zip(t.columns, [NON_EMPTY, THIRD], strict=False):
        ax.barh(y, t[col], 0.7, left=left, color=color, label=col, edgecolor=SURFACE, linewidth=2)
        left += t[col].to_numpy()
    for i, v in enumerate(left):
        ax.text(v, i, f" {int(v):,}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, t.index)
    ax.set_xlabel("images")
    ax.set_xlim(0, left.max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Category counts are long-tailed; 'car' is the only non-animal class")
    return _save(fig, out_dir, "categories"), {
        "category_counts": t.sum(axis=1).sort_values(ascending=False).astype(int).to_dict(),
        "n_vehicle_images": int(df["has_vehicle"].sum()),
        "n_multilabel": int(df["is_multilabel"].sum()),
    }


# ---------------------------------------------------------------- object size


def plot_bbox_size(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Largest-box area fraction for non-empty frames, IR night vs day (log x)."""
    d = df[(df["label"] == 1) & df["max_bbox_frac"].notna() & ~df["has_vehicle"]]
    bins = np.logspace(-3.5, 0, 50)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for night, color, name in [(False, NON_EMPTY, "day"), (True, THIRD, "IR night")]:
        v = d.loc[d["is_night"] == night, "max_bbox_frac"]
        w = np.full(len(v), 1 / max(len(v), 1))  # each curve sums to 1 -> compare shapes
        ax.hist(
            v,
            bins=bins,
            weights=w,
            histtype="step",
            linewidth=2,
            color=color,
            label=f"{name} (n={len(v):,})",
        )
    for q in (0.01, 0.05):
        ax.axvline(q, color=TEXT_2, linewidth=1, linestyle="--")
        ax.text(q, ax.get_ylim()[1] * 0.97, f" {q:.0%}", fontsize=7, color=TEXT_2, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("largest animal box / image area")
    ax.set_ylabel("share of non-empty frames")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper left")
    med = d["max_bbox_frac"].median()
    ax.set_title(
        f"Median animal covers {med:.1%} of the frame; small animals are more common by day"
    )
    return _save(fig, out_dir, "bbox_size"), {
        "n_animal_frames_with_bbox": int(len(d)),
        "bbox_frac_quantiles": d["max_bbox_frac"]
        .quantile([0.05, 0.25, 0.5, 0.75])
        .round(5)
        .to_dict(),
        "share_below_1pct": round(float((d["max_bbox_frac"] < 0.01).mean()), 4),
        "share_below_1pct_night": round(
            float((d.loc[_night(d), "max_bbox_frac"] < 0.01).mean()), 4
        ),
        "share_below_1pct_day": round(float((d.loc[_day(d), "max_bbox_frac"] < 0.01).mean()), 4),
    }


# ---------------------------------------------------------------- blur


def _content_box(w: int, h: int, size: int) -> tuple[int, int, int, int]:
    """Content region of a letterboxed ``size`` image for an original ``w x h``."""
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    return left, top, left + nw, top + nh


def laplacian_variance(path: str, w: int, h: int, size: int) -> float:
    """Variance of the Laplacian of the greyscale content region (low = blurry)."""
    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return float("nan")
    left, top, right, bottom = _content_box(w, h, size)
    crop = img[top:bottom, left:right]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def _blur_row(args: tuple[str, int, int], image_dir: str, size: int) -> float:
    f, w, h = args
    return laplacian_variance(os.path.join(image_dir, f), w, h, size)


def compute_blur(
    df: pd.DataFrame, image_dir: str | Path, size: int = 224, workers: int | None = None
) -> pd.Series:
    """Laplacian variance for every image (parallel); aligned with ``df.index``."""
    rows = list(
        zip(df["file_name"], df["img_width"].astype(int), df["img_height"].astype(int), strict=True)
    )
    fn = partial(_blur_row, image_dir=str(image_dir), size=size)
    with Pool(workers or os.cpu_count() or 1) as pool:
        vals = pool.map(fn, rows, chunksize=256)
    return pd.Series(vals, index=df.index, name="blur_lapvar")


def _median(v: pd.Series) -> float | None:
    """Rounded median, or ``None`` for an empty series (keeps the summary valid JSON)."""
    v = v.dropna()
    return round(float(v.median()), 1) if len(v) else None


def plot_blur(df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    """Laplacian-variance distribution by class, split into IR night and colour panels (log x).

    Laplacian variance falls with darkness and sensor noise as well as with blur, so it is
    compared within each lighting condition rather than pooled.
    """
    v_all = df["blur_lapvar"].dropna()
    bins = np.logspace(np.log10(max(v_all.min(), 1)), np.log10(v_all.max()), 50)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True, sharey=True)
    numbers: dict[str, Any] = {}
    for ax, (cond, mask_fn) in zip(axes, [("IR night", _night), ("colour", _day)], strict=True):
        d = df[mask_fn(df)]
        for lab, color, name in [(1, NON_EMPTY, "non-empty"), (0, EMPTY, "empty")]:
            v = d.loc[d["label"] == lab, "blur_lapvar"].dropna()
            w = np.full(len(v), 1 / max(len(v), 1))
            ax.hist(
                v,
                bins=bins,
                weights=w,
                histtype="step",
                linewidth=2,
                color=color,
                label=f"{name} (median {_median(v) or 0:.0f})",
            )
            key = "night" if cond == "IR night" else "colour"
            numbers[f"blur_median_{key}_{name.replace('-', '_')}"] = _median(v)
        ax.set_xscale("log")
        ax.set_title(cond)
        ax.set_xlabel("variance of Laplacian (low = blurry/dark)")
        ax.legend(loc="upper right", fontsize=7.5)
    axes[0].set_ylabel("share of frames")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("Sharpness by class within each lighting condition", fontweight="bold")
    numbers.update(
        {
            "blur_median_non_empty": _median(df.loc[df["label"] == 1, "blur_lapvar"]),
            "blur_median_empty": _median(df.loc[df["label"] == 0, "blur_lapvar"]),
            "blur_median_night": _median(df.loc[_night(df), "blur_lapvar"]),
            "blur_median_day": _median(df.loc[_day(df), "blur_lapvar"]),
        }
    )
    return _save(fig, out_dir, "blur"), numbers


# ---------------------------------------------------------------- galleries


def save_gallery(
    rows: pd.DataFrame,
    image_dir: str | Path,
    out_dir: Path,
    name: str,
    title: str,
    caption_col: str | None = None,
    ncols: int = 8,
) -> Path:
    """Grid of cached images with category (and optional value) captions."""
    n = len(rows)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.7, nrows * 2.0 + 0.4), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
        ax.grid(False)
    for ax, (_, r) in zip(axes.flat, rows.iterrows(), strict=False):
        ax.imshow(Image.open(Path(image_dir) / r["file_name"]))
        cap = ",".join(r["categories"])[:18]
        if caption_col:
            v = r[caption_col]
            cap += f"\n{v:.4f}" if isinstance(v, float) and v < 1 else f"\n{v:.0f}"
        ax.set_title(cap, fontsize=6.5, color=TEXT_2)
    fig.suptitle(title, fontsize=10, color=TEXT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eda_gallery_{name}.png"
    # fixed spacing (tight_layout cannot reserve room for captions over fixed-aspect images)
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.01,
        top=1 - 0.55 / fig.get_figheight(),
        wspace=0.05,
        hspace=0.28,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _take(rows: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return rows.sample(min(n, len(rows)), random_state=seed)


def galleries(
    df: pd.DataFrame, image_dir: str | Path, out_dir: Path, n: int = 16, seed: int = 42
) -> dict[str, str]:
    """Easy and hard-case galleries drawn from training/validation splits (seeded).

    Empty groups are skipped.
    """
    tr = df[df["split"] == "train"]
    animals = tr[(tr["label"] == 1) & ~tr["has_vehicle"]]
    box = animals[animals["max_bbox_frac"].notna()]
    day, night = _day(box), _night(box)
    colour_lit = _day(animals) & ~animals["is_lowlight"].fillna(False).astype(bool)
    empt = df[(df["label"] == 0) & df["split"].isin(["train", "cis_val"])]
    specs = {
        "easy": (
            _take(box[day & (box["max_bbox_frac"] > 0.05)], n, seed),
            "Easy: colour (non-IR) frames, animal box > 5% of frame",
            "max_bbox_frac",
        ),
        "small": (
            _take(box[box["max_bbox_frac"] < 0.002], n, seed),
            "Hard: animal box < 0.2% of frame",
            "max_bbox_frac",
        ),
        "night": (_take(box[night], n, seed), "Hard: IR night frames with animals", None),
        "blur": (
            animals[colour_lit].nsmallest(n, "blur_lapvar"),
            "Hard: blurriest well-lit colour animal frames (lowest Laplacian variance)",
            "blur_lapvar",
        ),
        "lowlight": (
            _take(tr[tr["is_lowlight"].fillna(False).astype(bool)], n, seed),
            "Hard: dark colour (non-IR) frames",
            None,
        ),
        "empty": (
            pd.concat(
                [
                    _take(empt[_day(empt)], n // 2, seed),
                    _take(empt[_night(empt)], n // 2, seed),
                ]
            ),
            "Empty frames (first half: day, second half: IR night)",
            None,
        ),
    }
    out = {}
    for name, (rows, title, cap) in specs.items():
        if len(rows):
            out[name] = str(save_gallery(rows, image_dir, out_dir, name, title, cap))
    return out


# ---------------------------------------------------------------- driver


def run_eda(
    df: pd.DataFrame,
    image_dir: str | Path,
    fig_dir: str | Path,
    blur_cache: str | Path | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run all analyses; returns the summary dict (also contains figure paths)."""
    _style()
    fig_dir = Path(fig_dir)
    if blur_cache and Path(blur_cache).exists():
        blur = pd.read_parquet(blur_cache)
        df = df.merge(blur, on="file_name", how="left")
    else:
        df = df.copy()
        df["blur_lapvar"] = compute_blur(df, image_dir, workers=workers)
        if blur_cache:
            df[["file_name", "blur_lapvar"]].to_parquet(blur_cache, index=False)

    summary: dict[str, Any] = {"n_images": int(len(df)), "figures": {}}
    for fn in (
        plot_class_balance_by_split,
        plot_class_balance_by_location,
        plot_daynight_by_class,
        plot_burst_lengths,
        plot_categories,
        plot_bbox_size,
        plot_blur,
    ):
        path, numbers = fn(df, fig_dir)
        key = path.stem.removeprefix("eda_")
        summary["figures"][key] = str(path)
        summary[key] = numbers
    summary["figures"].update(
        {f"gallery_{k}": v for k, v in galleries(df, image_dir, fig_dir).items()}
    )
    return summary
