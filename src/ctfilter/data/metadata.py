"""Load CCT20 COCO Camera Traps JSON files into one tidy table.

Confirmed structure of ``eccv_18_annotation_files/<split>_annotations.json`` (2026-11-24):

- top-level keys: ``info, categories, images, annotations``
- image: ``id, file_name, width, height, location (int), date_captured
  ("YYYY-MM-DD HH:MM:SS"), seq_id, seq_num_frames, frame_num, rights_holder``
- annotation: ``id, image_id, category_id, bbox (optional)``
- 16 categories incl. ``empty`` (id 30) and ``car`` (id 33).
- Every image has >= 1 annotation; some have several.
- ``width``/``height`` describe the original image, not the downsized CCT20 file.
  ``bbox`` is ``[x, y, w, h]`` in those original pixels, so ``max_bbox_frac`` (largest box
  area / image area, clipped to 1) is resolution-independent.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

SPLITS: tuple[str, ...] = ("train", "cis_val", "trans_val", "cis_test", "trans_test")

COLUMNS: list[str] = [
    "image_id",
    "file_name",
    "split",
    "location",
    "datetime",
    "seq_id",
    "seq_num_frames",
    "frame_num",
    "categories",
    "n_annotations",
    "n_bboxes",
    "max_bbox_frac",
    "orig_width",
    "orig_height",
]


def annotation_file(annotations_dir: str | Path, split: str) -> Path:
    """Path of the JSON file for ``split``."""
    return Path(annotations_dir) / f"{split}_annotations.json"


def load_split(path: str | Path, split: str) -> pd.DataFrame:
    """Load one COCO Camera Traps JSON file into a DataFrame (one row per image).

    ``categories`` is a sorted list of unique category names on the image.
    """
    with open(path, encoding="utf-8") as f:
        coco = json.load(f)

    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    cats: dict[str, set[str]] = defaultdict(set)
    n_ann: dict[str, int] = defaultdict(int)
    n_box: dict[str, int] = defaultdict(int)
    box_area: dict[str, float] = defaultdict(float)
    for a in coco["annotations"]:
        iid = a["image_id"]
        cats[iid].add(cat_names[a["category_id"]])
        n_ann[iid] += 1
        if "bbox" in a:
            n_box[iid] += 1
            box_area[iid] = max(box_area[iid], float(a["bbox"][2]) * float(a["bbox"][3]))

    rows = []
    for im in coco["images"]:
        iid = im["id"]
        area = (im.get("width") or 0) * (im.get("height") or 0)
        frac = min(box_area[iid] / area, 1.0) if iid in box_area and area else None
        rows.append(
            {
                "image_id": iid,
                "file_name": im["file_name"],
                "split": split,
                "location": str(im["location"]),
                "datetime": im.get("date_captured"),
                "seq_id": im.get("seq_id"),
                "seq_num_frames": im.get("seq_num_frames"),
                "frame_num": im.get("frame_num"),
                "categories": sorted(cats.get(iid, set())),
                "n_annotations": n_ann.get(iid, 0),
                "n_bboxes": n_box.get(iid, 0),
                "max_bbox_frac": frac,
                "orig_width": im.get("width"),
                "orig_height": im.get("height"),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df["seq_num_frames"] = df["seq_num_frames"].astype("Int64")
    df["frame_num"] = df["frame_num"].astype("Int64")
    df["max_bbox_frac"] = df["max_bbox_frac"].astype(float)
    return df


def load_metadata(annotations_dir: str | Path, splits: tuple[str, ...] = SPLITS) -> pd.DataFrame:
    """Load all splits into one table with columns :data:`COLUMNS`."""
    frames = [load_split(annotation_file(annotations_dir, s), s) for s in splits]
    return pd.concat(frames, ignore_index=True)


def find_annotations_dir(root: str | Path) -> Path:
    """Locate the folder holding ``train_annotations.json`` under ``root``."""
    root = Path(root)
    hits = sorted(root.rglob("train_annotations.json"))
    if not hits:
        raise FileNotFoundError(f"train_annotations.json not found under {root}")
    return hits[0].parent


def find_images_dir(root: str | Path, sample_file_name: str) -> Path:
    """Locate the folder under ``root`` that contains ``sample_file_name``."""
    root = Path(root)
    if (root / sample_file_name).exists():
        return root
    hits = list(root.rglob(sample_file_name))
    if not hits:
        raise FileNotFoundError(f"{sample_file_name} not found under {root}")
    return hits[0].parent
