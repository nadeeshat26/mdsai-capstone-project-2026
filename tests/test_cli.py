"""Tests for the batch filter CLI (synthetic images, untrained MobileNetV3)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ctfilter.cli import check_folders, decide, load_filter_model, main, run_filter, score_images
from ctfilter.data.cache import model_input, process_image
from ctfilter.data.dataset import ImageArrayDataset, build_transforms
from ctfilter.models.cnn import build_model
from ctfilter.models.train import predict

SIZE, SIZES, QUALITY = 64, (64, 32), 95


def _photo(path: Path, seed: int, w: int = 160, h: int = 120) -> None:
    """Noisy colour JPEG with a bright square (exercises letterbox, draft and re-encode)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (h, w, 3)).astype(np.uint8)
    a[20 + seed % 30 : 60 + seed % 30, 30:80] = 240
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=90)


@pytest.fixture
def run_dir(tmp_path) -> Path:
    """A fake training run folder: config.json, run_info.json, checkpoints/best.pt."""
    torch.manual_seed(0)
    model = build_model("mobilenet_v3_small", pretrained=False)
    d = tmp_path / "runs" / "toy"
    (d / "checkpoints").mkdir(parents=True)
    torch.save(model.state_dict(), d / "checkpoints" / "best.pt")
    cfg = {
        "run_name": "toy",
        "image_size": SIZE,
        "cache": {"sizes": list(SIZES), "jpeg_quality": QUALITY},
        "model": {"arch": "mobilenet_v3_small", "pretrained": True, "freeze_backbone": False},
    }
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "run_info.json").write_text(json.dumps({"threshold": 0.0}))
    return d


@pytest.fixture
def images(tmp_path) -> Path:
    d = tmp_path / "in"
    for i in range(6):
        _photo(d / f"img{i}.jpg", i)
    _photo(d / "cam2" / "img0.jpg", 10)  # same name in a sub-folder
    (d / "broken.jpg").write_bytes(b"not a jpeg")
    (d / "notes.txt").write_text("ignored")
    return d


def test_model_input_identical_to_training_cache(tmp_path):
    src = tmp_path / "src"
    for i, (w, h) in enumerate([(160, 120), (120, 200), (1024, 747)]):
        _photo(src / f"p{i}.jpg", i, w, h)
        process_image(f"p{i}.jpg", str(src), str(tmp_path / "cache"), SIZES, QUALITY, 32)
        cache_file = tmp_path / "cache" / f"img{SIZE}" / f"p{i}.jpg"
        cached = np.asarray(Image.open(cache_file).convert("RGB"))
        np.testing.assert_array_equal(model_input(src / f"p{i}.jpg", SIZE, SIZES, QUALITY), cached)


def test_scores_match_training_predict(tmp_path, run_dir, images):
    fm = load_filter_model(run_dir)
    paths = sorted(images.glob("img*.jpg"))
    scores, errors = score_images(paths, fm, batch_size=4)
    assert errors == [None] * len(paths)
    arr = np.stack([model_input(p, SIZE, SIZES, QUALITY) for p in paths])
    ds = ImageArrayDataset(arr, np.ones(len(arr)), build_transforms(False, SIZE))
    ref = predict(fm.model, ds, "cpu", batch_size=3, num_workers=0)
    np.testing.assert_allclose(scores, ref, rtol=0, atol=1e-5)


def test_decide_rule():
    s = np.array([1.0, 0.5, 0.49, np.nan], dtype=np.float32)
    assert decide(s, [None, None, None, "bad"], 0.5) == ["keep", "keep", "discard", "error"]


def test_run_filter_outputs(tmp_path, run_dir, images):
    fm = load_filter_model(run_dir)
    good = sorted(p for p in images.rglob("*.jpg") if p.name != "broken.jpg")
    s, _ = score_images(good, fm)
    t = float(np.median(s))
    out = tmp_path / "out"
    info = run_filter(images, out, run_dir, threshold=t)

    with open(out / "decisions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["file"] for r in rows] == sorted(r["file"] for r in rows)
    assert len(rows) == 8 and "notes.txt" not in {r["file"] for r in rows}
    by = {r["file"]: r for r in rows}
    assert by["broken.jpg"]["decision"] == "error" and by["broken.jpg"]["score"] == ""
    assert (out / "keep" / "broken.jpg").exists()
    for r in rows:
        if r["decision"] != "error":
            assert r["decision"] == ("keep" if float(r["score"]) >= t else "discard")
            assert (out / r["decision"] / r["file"]).exists()
    # same file name in two folders is kept apart; input untouched
    assert (out / by["cam2/img0.jpg"]["decision"] / "cam2" / "img0.jpg").exists()
    assert sorted(p.name for p in images.rglob("*")) == sorted(
        [
            "img0.jpg",
            "img1.jpg",
            "img2.jpg",
            "img3.jpg",
            "img4.jpg",
            "img5.jpg",
            "cam2",
            "img0.jpg",
            "broken.jpg",
            "notes.txt",
        ]
    )
    assert info["counts"]["error"] == 1
    assert info["counts"]["keep"] + info["counts"]["discard"] == 7
    assert info["threshold_source"] == "--threshold"


def test_default_threshold_from_run(tmp_path, run_dir, images):
    info = run_filter(images, tmp_path / "out", run_dir / "checkpoints" / "best.pt")
    assert info["threshold"] == 0.0 and info["threshold_source"].startswith("run_info")


def test_rerun_needs_force(tmp_path, run_dir, images):
    out = tmp_path / "out"
    run_filter(images, out, run_dir)
    with pytest.raises(SystemExit):
        run_filter(images, out, run_dir)
    run_filter(images, out, run_dir, threshold=1e9, force=True)  # everything discarded now
    assert not any((out / "keep").glob("img*.jpg"))  # old copies were cleared


def test_unsafe_folders_refused(tmp_path, images):
    with pytest.raises(SystemExit):
        check_folders(images, images, False)
    with pytest.raises(SystemExit):
        check_folders(images, images / "out", False)
    with pytest.raises(SystemExit):
        check_folders(images, tmp_path, False)  # input inside output
    with pytest.raises(SystemExit):
        check_folders(tmp_path / "missing", tmp_path / "o", False)
    (tmp_path / "o2" / "keep").mkdir(parents=True)
    with pytest.raises(SystemExit):
        check_folders(images, tmp_path / "o2", False)  # foreign keep/ folder


def test_rejects_non_cnn_run(tmp_path):
    d = tmp_path / "baseline"
    (d / "checkpoints").mkdir(parents=True)
    (d / "checkpoints" / "best.pt").write_bytes(b"")
    (d / "config.json").write_text(json.dumps({"run_name": "baseline_hog"}))
    (d / "run_info.json").write_text(json.dumps({"threshold": 0.1}))
    with pytest.raises(ValueError):
        load_filter_model(d)


def test_main_cli(tmp_path, run_dir, images, capsys):
    out = str(tmp_path / "o")
    main(["filter", "--input", str(images), "--output", out, "--model", str(run_dir)])
    assert "8 images" in capsys.readouterr().out
    assert (tmp_path / "o" / "decisions.csv").exists()
