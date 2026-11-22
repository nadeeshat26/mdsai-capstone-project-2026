"""Logic behind the Streamlit review dashboard (``app/streamlit_app.py``), kept free of
Streamlit so it can be tested.

- :func:`score_folder`: score every image of a folder with a filter model (same preprocessing
  as the batch filter), tag IR night images, return one row per image;
- :func:`load_filter_run`: read ``decisions.csv`` + ``filter_info.json`` of a ``ctfilter filter``
  output folder;
- :func:`attach_labels`: join an optional ``labels.csv`` (``file`` or ``file_name``, ``label``,
  optional ``is_night`` / ``location``) by file name;
- :func:`apply_threshold` / :func:`metrics_at_threshold`: decisions and, with labels, recall,
  empty frames removed, precision and the confusion matrix at any threshold.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

NIGHT_THRESHOLD = 2.0  # channel_diff < 2 -> IR night (configs/data.yaml, Step 2)


def ir_night(path: str | Path, size: int = 96, threshold: float = NIGHT_THRESHOLD) -> bool | None:
    """IR-night tag of an image file (near-identical R, G, B), ``None`` if unreadable."""
    from PIL import Image

    from ctfilter.data.daynight import channel_diff

    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            return bool(channel_diff(np.asarray(im)) < threshold)
    except Exception:  # noqa: BLE001 - unreadable files are reported by the scorer
        return None


def score_folder(folder: str | Path, model, batch_size: int = 32) -> tuple[pd.DataFrame, dict]:
    """``(table, info)``: one row per image under ``folder`` (``file`` relative path, ``path``,
    ``score``, ``error``, ``is_night``) scored by ``model`` (a ``cli.FilterModel``)."""
    from ctfilter.cli import list_images, score_images

    folder = Path(folder)
    paths = list_images(folder)
    t0 = time.perf_counter()
    scores, errors = score_images(paths, model, "cpu", batch_size, 0)
    seconds = time.perf_counter() - t0
    df = pd.DataFrame(
        {
            "file": [str(p.relative_to(folder)) for p in paths],
            "path": [str(p) for p in paths],
            "score": scores.astype(float),
            "error": errors,
            "is_night": [ir_night(p) for p in paths],
        }
    )
    info = {
        "n_images": len(paths),
        "seconds": seconds,
        "ms_per_image": 1000 * seconds / max(1, len(paths)),
        "model": str(model.run_dir),
        "arch": model.arch,
        "backend": model.backend,
        "threshold": model.threshold,
    }
    return df, info


def load_filter_run(out_dir: str | Path, input_dir: str | Path | None = None):
    """``(table, info)`` from a ``ctfilter filter`` output folder; ``path`` points to the
    copied image in ``keep/`` or ``discard/`` (or to ``input_dir`` when given)."""
    out_dir = Path(out_dir)
    dec = pd.read_csv(out_dir / "decisions.csv")
    info = json.loads((out_dir / "filter_info.json").read_text())
    base = Path(input_dir) if input_dir else None
    dec["path"] = [
        str(base / f) if base else str(out_dir / ("discard" if d == "discard" else "keep") / f)
        for f, d in zip(dec["file"], dec["decision"], strict=True)
    ]
    dec["error"] = np.where(dec["decision"] == "error", "unreadable", None)
    dec["score"] = pd.to_numeric(dec["score"], errors="coerce")
    if "is_night" not in dec:
        dec["is_night"] = [ir_night(p) for p in dec["path"]]
    return dec, info


def attach_labels(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Add ``label`` (and ``is_night`` / ``location`` when present) from ``labels`` by file
    name (basename match). Rows without a label keep ``label`` = NaN."""
    lab = labels.copy()
    key = "file" if "file" in lab else "file_name"
    lab["_name"] = lab[key].astype(str).map(lambda s: Path(s).name)
    keep = ["_name", "label"] + [c for c in ("is_night", "location") if c in lab]
    lab = lab[keep].drop_duplicates("_name")
    out = df.drop(columns=[c for c in ("label", "location") if c in df]).copy()
    out["_name"] = out["file"].astype(str).map(lambda s: Path(s).name)
    if "is_night" in lab:
        out = out.drop(columns="is_night", errors="ignore")
    out = out.merge(lab, on="_name", how="left").drop(columns="_name")
    return out


def apply_threshold(df: pd.DataFrame, threshold: float) -> pd.Series:
    """``keep`` / ``discard`` per row; unreadable images (``error``) are always kept."""
    err = df["error"].notna() if "error" in df else pd.Series(False, index=df.index)
    keep = (df["score"] >= threshold) | err | df["score"].isna()
    return pd.Series(np.where(err, "error", np.where(keep, "keep", "discard")), index=df.index)


def metrics_at_threshold(df: pd.DataFrame, threshold: float) -> dict:
    """Counts at ``threshold``; with labels also recall (non-empty kept), empty removed,
    precision of kept and the confusion matrix (``tp`` = animal kept, ``fn`` = animal
    discarded, ``fp`` = empty kept, ``tn`` = empty discarded). Error rows count as kept."""
    dec = apply_threshold(df, threshold)
    kept = dec != "discard"
    out = {
        "n": int(len(df)),
        "kept": int(kept.sum()),
        "discarded": int((~kept).sum()),
        "errors": int((dec == "error").sum()),
    }
    out["discarded_share"] = out["discarded"] / out["n"] if out["n"] else float("nan")
    if "label" in df and df["label"].notna().any():
        m = df["label"].notna()
        y, k = df.loc[m, "label"].astype(int).to_numpy(), kept[m].to_numpy()
        tp, fn = int(((y == 1) & k).sum()), int(((y == 1) & ~k).sum())
        fp, tn = int(((y == 0) & k).sum()), int(((y == 0) & ~k).sum())
        out.update(
            labelled=int(m.sum()),
            tp=tp,
            fn=fn,
            fp=fp,
            tn=tn,
            recall=tp / (tp + fn) if tp + fn else float("nan"),
            empty_removed=tn / (tn + fp) if tn + fp else float("nan"),
            precision=tp / (tp + fp) if tp + fp else float("nan"),
        )
    return out
