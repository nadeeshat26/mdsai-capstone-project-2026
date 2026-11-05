"""Resize every image once into square caches (letterbox) and compute image statistics.

Letterbox: scale so the long side equals the target size (aspect ratio kept), then pad
the short side symmetrically with black. Nothing is cropped, so animals at the frame
edges remain visible (important for >= 95% non-empty recall). See docs/decisions.md.

Each size is written as JPEG files under ``<cache_dir>/img<size>/<file_name>``. On Colab
the cache lives on the VM disk and is packed into one tar per size on Drive.
"""

from __future__ import annotations

import io
import os
import tarfile
from collections.abc import Sequence
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ctfilter.data.daynight import channel_diff
from ctfilter.utils.logging import get_logger

log = get_logger(__name__)


def content_box(w: int, h: int, size: int) -> tuple[int, int, int, int]:
    """Content region ``(left, top, right, bottom)`` of a ``size`` letterbox of a ``w x h`` image
    (same arithmetic as :func:`letterbox`)."""
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    return left, top, left + nw, top + nh


def letterbox(
    img: Image.Image, size: int, fill: int = 0
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize ``img`` (RGB) to fit ``size x size`` keeping aspect, pad with ``fill``.

    Returns the padded image and the content box ``(left, top, right, bottom)``.
    """
    left, top, right, bottom = content_box(*img.size, size)
    resized = img.resize((right - left, bottom - top), Image.BILINEAR, reducing_gap=3.0)
    canvas = Image.new("RGB", (size, size), (fill, fill, fill))
    canvas.paste(resized, (left, top))
    return canvas, (left, top, right, bottom)


def open_rgb(path: str | Path, draft_size: int) -> tuple[Image.Image, tuple[int, int]]:
    """Decode ``path`` to RGB the way the cache does: JPEG ``draft`` (fast DCT downscale to at
    least ``draft_size`` px per side) then ``convert("RGB")``. Returns the image and the original
    ``(width, height)``. No EXIF rotation (camera-trap frames are stored upright)."""
    with Image.open(path) as im:
        size = im.size  # before draft() shrinks it
        im.draft("RGB", (draft_size, draft_size))
        return im.convert("RGB"), size


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """Encode/decode ``img`` as JPEG in memory (reproduces the artefacts of the disk cache)."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        return im.convert("RGB")


def model_input(
    path: str | Path, size: int, cache_sizes: Sequence[int], jpeg_quality: int
) -> np.ndarray:
    """``(size, size, 3)`` uint8 array of an original image, identical to what training read
    from the ``img<size>`` cache built with ``cache_sizes`` / ``jpeg_quality``: same draft
    size, letterbox and JPEG re-encoding. Used by the batch filter so that its scores are on
    the same scale as the validation scores the threshold was chosen on."""
    rgb, _ = open_rgb(path, max(cache_sizes) * 2)
    boxed, _ = letterbox(rgb, size)
    return np.array(jpeg_roundtrip(boxed, jpeg_quality))  # writable copy


def process_image(
    file_name: str,
    src_dir: str,
    cache_dir: str,
    sizes: Sequence[int],
    jpeg_quality: int = 95,
    stat_size: int = 96,
) -> dict[str, Any]:
    """Write all cache sizes for one image and return its statistics.

    Statistics (``channel_diff``, ``brightness``) are computed on the ``stat_size``
    content region (padding excluded). Existing cache files are not rewritten.
    """
    rec: dict[str, Any] = {"file_name": file_name}
    try:
        rgb, (rec["img_width"], rec["img_height"]) = open_rgb(
            Path(src_dir) / file_name, max(sizes) * 2
        )
        for s in sorted(set(sizes) | {stat_size}):
            boxed, box = letterbox(rgb, s)
            if s in sizes:
                out = Path(cache_dir) / f"img{s}" / file_name
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    boxed.save(out, "JPEG", quality=jpeg_quality)
            if s == stat_size:
                content = np.asarray(boxed.crop(box))
                rec["channel_diff"] = channel_diff(content)
                rec["brightness"] = float(content.mean())
        rec["error"] = None
    except Exception as e:  # noqa: BLE001 - record and continue; reported after the run
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def build_cache(
    file_names: Sequence[str],
    src_dir: str | Path,
    cache_dir: str | Path,
    sizes: Sequence[int] = (224, 96),
    jpeg_quality: int = 95,
    stat_size: int = 96,
    workers: int | None = None,
) -> pd.DataFrame:
    """Process all images in parallel; return per-image statistics (one row per file)."""
    workers = workers or os.cpu_count() or 1
    fn = partial(
        process_image,
        src_dir=str(src_dir),
        cache_dir=str(cache_dir),
        sizes=tuple(sizes),
        jpeg_quality=jpeg_quality,
        stat_size=stat_size,
    )
    log.info("Caching %d images at sizes %s with %d workers", len(file_names), sizes, workers)
    with Pool(workers) as pool:
        recs = list(tqdm(pool.imap(fn, file_names, chunksize=64), total=len(file_names)))
    stats = pd.DataFrame(recs)
    n_err = stats["error"].notna().sum()
    if n_err:
        log.warning(
            "%d images failed, e.g. %s",
            n_err,
            stats.loc[stats.error.notna()].head(3).to_dict("records"),
        )
    return stats


def pack_cache(cache_dir: str | Path, size: int, archive_dir: str | Path) -> Path:
    """Pack ``<cache_dir>/img<size>`` into ``<archive_dir>/cache_<size>.tar`` (uncompressed)."""
    src = Path(cache_dir) / f"img{size}"
    out = Path(archive_dir) / f"cache_{size}.tar"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tar.part")
    with tarfile.open(tmp, "w") as tar:
        tar.add(src, arcname=f"img{size}")
    tmp.rename(out)
    log.info("Packed %s (%.0f MB)", out, out.stat().st_size / 1e6)
    return out


def restore_cache(archive_dir: str | Path, size: int, cache_dir: str | Path) -> Path:
    """Extract ``cache_<size>.tar`` into ``cache_dir`` unless already present."""
    from ctfilter.data.download import safe_extract

    target = Path(cache_dir) / f"img{size}"
    marker = target / ".restored"
    if marker.exists():
        return target
    safe_extract(Path(archive_dir) / f"cache_{size}.tar", Path(cache_dir))
    marker.touch()
    return target
