"""In-memory image dataset over the letterbox cache, with train/eval transforms.

Images are decoded once into a ``(N, size, size, 3)`` uint8 array and saved as ``.npy`` on
the local disk (``cached_array``). Training reads it memory-mapped, so data loader workers
share the pages and no JPEG is decoded per epoch.

Train augmentation is deliberately mild because animals are small (median box 2.6% of the
frame): random resized crop keeping 70-100% of the area, horizontal flip, and brightness /
contrast jitter (no hue/saturation, so IR greyscale frames stay greyscale).
"""

from __future__ import annotations

import json
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _read_rgb(file_name: str, image_dir: str, size: int) -> np.ndarray:
    from PIL import Image

    with Image.open(os.path.join(image_dir, file_name)) as im:
        a = np.asarray(im.convert("RGB"))
    if a.shape != (size, size, 3):
        raise ValueError(f"{file_name}: expected {size}x{size}x3, got {a.shape}")
    return a


def load_images(
    file_names: list[str], image_dir: str | Path, size: int, workers: int | None = None
) -> np.ndarray:
    """Decode cached JPEGs into a ``(N, size, size, 3)`` uint8 array (order preserved)."""
    out = np.empty((len(file_names), size, size, 3), dtype=np.uint8)
    fn = partial(_read_rgb, image_dir=str(image_dir), size=size)
    with Pool(workers or os.cpu_count() or 1) as pool:
        for i, a in enumerate(pool.imap(fn, file_names, chunksize=64)):
            out[i] = a
    return out


def cached_array(
    file_names: list[str],
    image_dir: str | Path,
    size: int,
    path: str | Path,
    workers: int | None = None,
) -> np.ndarray:
    """Memory-mapped image array at ``path`` (``.npy``), rebuilt if the file list differs.

    The file list is stored next to it as ``<path>.json``.
    """
    path = Path(path)
    names_path = path.with_suffix(".json")
    if (
        path.exists()
        and names_path.exists()
        and json.loads(names_path.read_text()) == list(file_names)
    ):
        return np.load(path, mmap_mode="r")
    arr = load_images(file_names, image_dir, size, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)
    names_path.write_text(json.dumps(list(file_names)))
    del arr
    return np.load(path, mmap_mode="r")


def build_transforms(train: bool, size: int, augment: dict[str, Any] | None = None) -> v2.Compose:
    """uint8 CHW tensor -> normalised float tensor; random augmentation if ``train``."""
    a = {"crop_scale": (0.7, 1.0), "hflip": 0.5, "brightness": 0.2, "contrast": 0.2}
    a.update(augment or {})
    steps: list[Any] = []
    if train:
        steps += [
            v2.RandomResizedCrop(size, scale=tuple(a["crop_scale"]), antialias=True),
            v2.RandomHorizontalFlip(a["hflip"]),
            v2.ColorJitter(brightness=a["brightness"], contrast=a["contrast"]),
        ]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return v2.Compose(steps)


class ImageArrayDataset(Dataset):
    """Items ``(image_tensor, label_float, index)`` from an ``(N, H, W, 3)`` uint8 array."""

    def __init__(self, images: np.ndarray, labels, transform: v2.Compose):
        if len(images) != len(labels):
            raise ValueError(f"{len(images)} images but {len(labels)} labels")
        self.images = images
        self.labels = np.asarray(labels, dtype=np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        img = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1)  # copy: mmap is r/o
        return self.transform(img), torch.tensor(self.labels[i]), i


def split_frames_and_arrays(
    meta: pd.DataFrame, cache_dir: str | Path, size: int, splits
) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """``{split: (frames, images)}`` from the letterbox cache, using the memory-mapped
    ``<cache_dir>/arrays/img<size>_<split>.npy`` built during training (rebuilt if missing)."""
    out = {}
    for split in splits:
        d = meta[meta["split"] == split].reset_index(drop=True)
        arr = cached_array(
            d["file_name"].tolist(),
            Path(cache_dir) / f"img{size}",
            size,
            Path(cache_dir) / "arrays" / f"img{size}_{split}.npy",
        )
        out[split] = (d, arr)
    return out


def train_subsets(
    train: pd.DataFrame, n_calibration: int, n_fidelity: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint row positions of ``train`` for calibration and for the fidelity check."""
    if n_calibration + n_fidelity > len(train):
        raise ValueError("not enough training images for the requested subsets")
    perm = np.random.default_rng(seed).permutation(len(train))
    return np.sort(perm[:n_calibration]), np.sort(perm[n_calibration : n_calibration + n_fidelity])
