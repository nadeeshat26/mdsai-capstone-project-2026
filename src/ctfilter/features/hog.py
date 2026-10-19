"""HOG (histogram of oriented gradients) features from the 96 px letterbox cache.

Each cached image is a ``size x size`` letterboxed JPEG (black padding). It is read as
greyscale and described with scikit-image's HOG. With the defaults (96 px, 9 orientations,
8 x 8 px cells, 2 x 2 cell blocks) the vector has 11 * 11 * 2 * 2 * 9 = 4,356 values.
Padding cells give constant features that standardisation makes harmless.
"""

from __future__ import annotations

import json
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

HOG_DEFAULTS: dict[str, Any] = {
    "image_size": 96,
    "orientations": 9,
    "pixels_per_cell": 8,
    "cells_per_block": 2,
    "block_norm": "L2-Hys",
}


def hog_length(params: dict[str, Any] = HOG_DEFAULTS) -> int:
    """Length of the HOG vector for ``params``."""
    p = {**HOG_DEFAULTS, **params}
    n_blocks = p["image_size"] // p["pixels_per_cell"] - p["cells_per_block"] + 1
    return n_blocks * n_blocks * p["cells_per_block"] ** 2 * p["orientations"]


def hog_features(gray: np.ndarray, params: dict[str, Any] = HOG_DEFAULTS) -> np.ndarray:
    """HOG vector (float32) of a square greyscale image of side ``params['image_size']``."""
    from skimage.feature import hog

    p = {**HOG_DEFAULTS, **params}
    size = p["image_size"]
    if gray.shape != (size, size):
        raise ValueError(f"expected a {size}x{size} greyscale image, got shape {gray.shape}")
    return hog(
        gray,
        orientations=p["orientations"],
        pixels_per_cell=(p["pixels_per_cell"],) * 2,
        cells_per_block=(p["cells_per_block"],) * 2,
        block_norm=p["block_norm"],
        feature_vector=True,
    ).astype(np.float32)


def _hog_file(file_name: str, image_dir: str, params: dict[str, Any]) -> np.ndarray:
    import cv2

    path = os.path.join(image_dir, file_name)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"cannot read cached image {path}")
    return hog_features(gray, params)


def compute_hog(
    file_names: list[str],
    image_dir: str | Path,
    params: dict[str, Any] = HOG_DEFAULTS,
    workers: int | None = None,
) -> np.ndarray:
    """HOG matrix ``(len(file_names), hog_length)`` in the order of ``file_names``."""
    fn = partial(_hog_file, image_dir=str(image_dir), params={**HOG_DEFAULTS, **params})
    if not file_names:
        return np.empty((0, hog_length(params)), dtype=np.float32)
    with Pool(workers or os.cpu_count() or 1) as pool:
        rows = pool.map(fn, file_names, chunksize=128)
    return np.stack(rows)


def cached_hog(
    file_names: list[str],
    image_dir: str | Path,
    cache_path: str | Path,
    params: dict[str, Any] = HOG_DEFAULTS,
    workers: int | None = None,
) -> np.ndarray:
    """:func:`compute_hog`, reusing ``cache_path`` (``.npz``) when it holds the same files
    and parameters; otherwise compute and overwrite it."""
    cache_path = Path(cache_path)
    key = json.dumps({**HOG_DEFAULTS, **params}, sort_keys=True)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            if str(z["params"]) == key and z["file_names"].tolist() == list(file_names):
                return z["features"]
    feats = compute_hog(file_names, image_dir, params, workers)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, features=feats, file_names=np.array(file_names), params=np.array(key))
    return feats
