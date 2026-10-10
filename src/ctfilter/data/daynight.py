"""Day/night tagging.

Night images from these cameras are infrared greyscale: R, G and B are almost identical.
``channel_diff`` is the mean over pixels of (|R-G| + |G-B| + |R-B|) / 3 on a 0-255 scale,
computed on the image content only (no padding). Images with ``channel_diff`` below a
threshold are tagged ``is_night`` (infrared night). Colour-flash night frames from cameras without
IR are not separable by brightness alone; they get the auxiliary ``is_lowlight`` flag instead
(see docs/decisions.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def channel_diff(rgb: np.ndarray) -> float:
    """Mean absolute inter-channel difference of an ``HxWx3`` uint8/float image."""
    a = np.asarray(rgb, dtype=np.float32)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {a.shape}")
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3.0)


def tag_night(df: pd.DataFrame, threshold: float, col: str = "channel_diff") -> pd.Series:
    """Boolean ``is_night`` (nullable: NA where ``col`` is missing)."""
    night = df[col] < threshold
    return night.astype("boolean").mask(df[col].isna())


def save_sample_grid(
    df: pd.DataFrame,
    image_dir: str | Path,
    out_path: str | Path,
    threshold: float,
    n_per_group: int = 12,
    seed: int = 42,
    col: str = "channel_diff",
) -> Path:
    """Save a grid of day/night samples, including those closest to the threshold.

    Rows: random night, night nearest threshold, day nearest threshold, random day.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    d = df.dropna(subset=[col])
    night, day = d[d[col] < threshold], d[d[col] >= threshold]
    groups = {
        "night (random)": night.sample(min(n_per_group, len(night)), random_state=seed),
        "night (near threshold)": night.nlargest(n_per_group, col),
        "day (near threshold)": day.nsmallest(n_per_group, col),
        "day (random)": day.sample(min(n_per_group, len(day)), random_state=seed),
    }
    fig, axes = plt.subplots(
        len(groups), n_per_group, figsize=(n_per_group * 1.6, len(groups) * 1.9)
    )
    for r, (name, rows) in enumerate(groups.items()):
        for c in range(n_per_group):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(rows):
                row = rows.iloc[c]
                ax.imshow(Image.open(Path(image_dir) / row["file_name"]))
                ax.set_title(f"{row[col]:.2f}", fontsize=7)
        axes[r, 0].text(
            -0.1, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9
        )
    fig.suptitle(f"Day/night samples, threshold channel_diff < {threshold:g} = night")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_histogram(
    df: pd.DataFrame, out_path: str | Path, threshold: float, col: str = "channel_diff"
) -> Path:
    """Histogram of ``channel_diff`` (log-x) with the threshold marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = df[col].dropna().clip(lower=1e-2)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(v, bins=np.logspace(-2, np.log10(v.max() + 1), 120))
    ax.set_xscale("log")
    ax.axvline(threshold, color="k", linestyle="--", label=f"threshold {threshold:g}")
    ax.set_xlabel("channel_diff (mean |R-G|,|G-B|,|R-B|, 0-255)")
    ax.set_ylabel("images")
    ax.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
