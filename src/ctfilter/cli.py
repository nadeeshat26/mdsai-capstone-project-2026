"""Command-line batch filter: sort a folder of camera-trap images into keep/ and discard/.

    ctfilter filter --input <folder> --output <folder> --model <run folder> [--threshold t]

``--model`` is a training run folder (e.g. ``results/mobilenet_fe``) or its
``checkpoints/best.pt``, or a quantised run folder with a ``model.onnx`` (e.g.
``results/quant/mobilenet_fe_qat_int8``; run with ONNX Runtime on CPU). The architecture,
image size and preprocessing come from the run's
``config.json``, the weights from ``checkpoints/best.pt`` and the default threshold (chosen on
``cis_val`` for >= 95% non-empty recall) from ``run_info.json``; ``--threshold`` overrides it.

Each image is prepared exactly like the training cache (JPEG draft decode, letterbox, JPEG
re-encode), scored in float32, and **copied** (input is never modified) to
``<output>/keep/`` if ``score >= threshold``, else ``<output>/discard/``, keeping its path
relative to ``--input``. Unreadable images get decision ``error`` and are copied to ``keep/``
so that a broken file never silently discards a possible animal.

Writes ``<output>/decisions.csv`` (file, score, decision) and ``<output>/filter_info.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
OUTPUT_FILES = ("decisions.csv", "filter_info.json")
OUTPUT_DIRS = ("keep", "discard")


@dataclass
class FilterModel:
    """A trained classifier with everything needed to reproduce its preprocessing."""

    model: Any  # torch.nn.Module, or ctfilter.models.quantize.OnnxScorer
    run_dir: Path
    arch: str
    image_size: int
    cache_sizes: tuple[int, ...]
    jpeg_quality: int
    threshold: float  # from run_info.json
    backend: str = "torch"  # "torch" or "onnx"


def resolve_run_dir(model_path: str | Path) -> Path:
    """Run folder from a run folder or a ``<run>/checkpoints/*.pt`` path."""
    p = Path(model_path)
    if p.is_file() and p.parent.name == "checkpoints":
        return p.parent.parent
    if p.is_file() and p.suffix == ".onnx":
        return p.parent
    if p.is_dir():
        return p
    raise FileNotFoundError(f"--model must be a run folder or <run>/checkpoints/best.pt: {p}")


def load_filter_model(model_path: str | Path, device: str = "cpu") -> FilterModel:
    """Load weights + settings of a training run (see module docstring)."""
    import torch

    from ctfilter.models.cnn import build_model

    run_dir = resolve_run_dir(model_path)
    onnx_path = run_dir / "model.onnx"
    if onnx_path.exists():
        return _load_onnx_model(run_dir, onnx_path)
    weights = Path(model_path) if Path(model_path).is_file() else run_dir / "checkpoints/best.pt"
    for f in (run_dir / "config.json", run_dir / "run_info.json", weights):
        if not f.exists():
            raise FileNotFoundError(f"missing {f}")
    cfg = json.loads((run_dir / "config.json").read_text())
    info = json.loads((run_dir / "run_info.json").read_text())
    if "model" not in cfg or "arch" not in cfg["model"]:
        raise ValueError(f"{run_dir} is not a CNN run (no model.arch in config.json)")
    model = build_model(cfg["model"]["arch"], pretrained=False, freeze_backbone=False)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.to(device).eval()
    return FilterModel(
        model=model,
        run_dir=run_dir,
        arch=cfg["model"]["arch"],
        image_size=int(cfg["image_size"]),
        cache_sizes=tuple(int(s) for s in cfg["cache"]["sizes"]),
        jpeg_quality=int(cfg["cache"]["jpeg_quality"]),
        threshold=float(info["threshold"]),
    )


def _load_onnx_model(run_dir: Path, onnx_path: Path) -> FilterModel:
    from ctfilter.models.quantize import OnnxScorer

    for f in (run_dir / "config.json", run_dir / "run_info.json"):
        if not f.exists():
            raise FileNotFoundError(f"missing {f}")
    cfg = json.loads((run_dir / "config.json").read_text())
    info = json.loads((run_dir / "run_info.json").read_text())
    return FilterModel(
        model=OnnxScorer(onnx_path),
        run_dir=run_dir,
        arch=f"{cfg['model']['arch']} ({info.get('variant', 'onnx')})",
        image_size=int(cfg["image_size"]),
        cache_sizes=tuple(int(s) for s in cfg["cache"]["sizes"]),
        jpeg_quality=int(cfg["cache"]["jpeg_quality"]),
        threshold=float(info["threshold"]),
        backend="onnx",
    )


def list_images(root: Path) -> list[Path]:
    """Image files under ``root`` (recursive, sorted, case-insensitive suffix match)."""
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _prepare(path: Path, size: int, cache_sizes: tuple[int, ...], quality: int):
    from ctfilter.data.cache import model_input

    try:
        return model_input(path, size, cache_sizes, quality), None
    except Exception as e:  # noqa: BLE001 - reported per file, never stops the batch
        return None, f"{type(e).__name__}: {e}"


def _prepared(paths: Sequence[Path], fm: FilterModel, workers: int) -> Iterator[tuple]:
    fn = partial(_prepare, size=fm.image_size, cache_sizes=fm.cache_sizes, quality=fm.jpeg_quality)
    if workers <= 1:
        yield from map(fn, paths)
        return
    with Pool(workers) as pool:
        yield from pool.imap(fn, paths, chunksize=8)


def score_images(
    paths: Sequence[Path],
    fm: FilterModel,
    device: str = "cpu",
    batch_size: int = 32,
    workers: int = 0,
) -> tuple[np.ndarray, list[str | None]]:
    """Float32 logits (NaN for unreadable files) and per-file error messages."""
    if fm.backend == "onnx":
        return _score_onnx(paths, fm, batch_size, workers)
    import torch

    from ctfilter.data.dataset import build_transforms

    tf = build_transforms(False, fm.image_size)
    scores = np.full(len(paths), np.nan, dtype=np.float32)
    errors: list[str | None] = [None] * len(paths)
    batch: list[torch.Tensor] = []
    where: list[int] = []

    def flush() -> None:
        with torch.no_grad():
            z = fm.model(torch.stack(batch).to(device)).squeeze(1).float().cpu().numpy()
        scores[where] = z
        batch.clear()
        where.clear()

    for i, (arr, err) in enumerate(_prepared(paths, fm, workers)):
        if err is not None:
            errors[i] = err
            continue
        batch.append(tf(torch.from_numpy(arr).permute(2, 0, 1)))
        where.append(i)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return scores, errors


def _score_onnx(
    paths: Sequence[Path], fm: FilterModel, batch_size: int, workers: int
) -> tuple[np.ndarray, list[str | None]]:
    scores = np.full(len(paths), np.nan, dtype=np.float32)
    errors: list[str | None] = [None] * len(paths)
    batch: list[np.ndarray] = []
    where: list[int] = []
    for i, (arr, err) in enumerate(_prepared(paths, fm, workers)):
        if err is not None:
            errors[i] = err
            continue
        batch.append(arr)
        where.append(i)
        if len(batch) == batch_size:
            scores[where] = fm.model.score(np.stack(batch), batch_size)
            batch, where = [], []
    if batch:
        scores[where] = fm.model.score(np.stack(batch), batch_size)
    return scores, errors


def decide(scores: np.ndarray, errors: Sequence[str | None], threshold: float) -> list[str]:
    """``keep`` if score >= threshold, ``discard`` otherwise, ``error`` for unreadable files."""
    return [
        "error" if e is not None else ("keep" if s >= threshold else "discard")
        for s, e in zip(scores, errors, strict=True)
    ]


def check_folders(inp: Path, out: Path, force: bool) -> None:
    """Refuse unsafe input/output combinations; with ``force`` clear a previous run's output."""
    inp, out = inp.resolve(), out.resolve()
    if not inp.is_dir():
        raise SystemExit(f"--input is not a folder: {inp}")
    if out == inp or inp in out.parents:
        raise SystemExit("--output must not be the input folder or inside it")
    if out in inp.parents:
        raise SystemExit("--input must not be inside --output")
    if (out / "decisions.csv").exists():
        if not force:
            raise SystemExit(f"{out} already holds a filter run; use --force to replace it")
        for d in OUTPUT_DIRS:
            shutil.rmtree(out / d, ignore_errors=True)
        for f in OUTPUT_FILES:
            (out / f).unlink(missing_ok=True)
    elif any((out / d).exists() for d in OUTPUT_DIRS):
        raise SystemExit(f"{out} has keep/ or discard/ but no decisions.csv; choose another folder")


def run_filter(
    inp: str | Path,
    out: str | Path,
    model: str | Path,
    threshold: float | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    workers: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """Score, decide and copy every image; write decisions.csv and filter_info.json."""
    from ctfilter.utils.version import code_version

    inp, out = Path(inp), Path(out)
    check_folders(inp, out, force)
    t0 = time.perf_counter()
    fm = load_filter_model(model, device)
    t = fm.threshold if threshold is None else float(threshold)
    paths = list_images(inp)
    if not paths:
        raise SystemExit(f"no images ({', '.join(sorted(IMAGE_SUFFIXES))}) under {inp}")
    scores, errors = score_images(paths, fm, device, batch_size, workers)
    decisions = decide(scores, errors, t)

    out.mkdir(parents=True, exist_ok=True)
    rel = [p.relative_to(inp) for p in paths]
    for src, r, d in zip(paths, rel, decisions, strict=True):
        dst = out / ("discard" if d == "discard" else "keep") / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    with open(out / "decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "score", "decision"])
        for r, s, d in zip(rel, scores, decisions, strict=True):
            w.writerow([r.as_posix(), "" if np.isnan(s) else f"{s:.6f}", d])

    counts = Counter(decisions)
    info = {
        "input": str(inp.resolve()),
        "output": str(out.resolve()),
        "run_dir": str(fm.run_dir.resolve()),
        "arch": fm.arch,
        "image_size": fm.image_size,
        "threshold": t,
        "threshold_source": "run_info.json (cis_val)" if threshold is None else "--threshold",
        "n_images": len(paths),
        "counts": {k: counts.get(k, 0) for k in ("keep", "discard", "error")},
        "errors": {r.as_posix(): e for r, e in zip(rel, errors, strict=True) if e},
        "device": device,
        "seconds": round(time.perf_counter() - t0, 2),
        "code_version": code_version(),
    }
    (out / "filter_info.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv: Sequence[str] | None = None) -> None:
    from ctfilter.utils.hardware import get_device

    parser = argparse.ArgumentParser(prog="ctfilter", description="Camera-trap empty-frame filter")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("filter", help="sort a folder into keep/ and discard/")
    f.add_argument("--input", required=True, help="folder of images (searched recursively)")
    f.add_argument("--output", required=True, help="new folder for keep/, discard/, decisions.csv")
    f.add_argument("--model", required=True, help="run folder, e.g. results/mobilenet_fe")
    f.add_argument("--threshold", type=float, default=None, help="logit; default from the run")
    f.add_argument("--device", default="cpu", help="cpu (default), cuda, mps or auto")
    f.add_argument("--batch-size", type=int, default=32)
    f.add_argument("--workers", type=int, default=0, help="processes for image decoding")
    f.add_argument("--force", action="store_true", help="replace a previous run in --output")
    args = parser.parse_args(argv)

    device = get_device(None if args.device == "auto" else args.device)
    if args.device not in ("auto", device):
        print(f"device {args.device} not available, using {device}", file=sys.stderr)
    info = run_filter(
        args.input,
        args.output,
        args.model,
        args.threshold,
        device,
        args.batch_size,
        args.workers,
        args.force,
    )
    c = info["counts"]
    print(
        f"{info['n_images']} images: keep {c['keep']}, discard {c['discard']}, error {c['error']} "
        f"(threshold {info['threshold']:.4f}, {info['arch']}, {info['seconds']:.1f}s)"
    )
    for name, err in list(info["errors"].items())[:5]:
        print(f"  error {name}: {err}", file=sys.stderr)
    print(f"results in {os.path.abspath(info['output'])}")


if __name__ == "__main__":
    main()
