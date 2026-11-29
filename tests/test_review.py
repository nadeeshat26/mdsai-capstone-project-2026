"""Review dashboard logic (``ctfilter.review``) and a headless run of the Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ctfilter.review import (
    apply_threshold,
    attach_labels,
    ir_night,
    load_filter_run,
    metrics_at_threshold,
    score_folder,
)

ROOT = Path(__file__).resolve().parents[1]


def table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "file": ["a.jpg", "sub/b.jpg", "c.jpg", "d.jpg", "e.jpg"],
            "score": [2.0, -1.0, 0.5, -3.0, np.nan],
            "error": [None, None, None, None, "OSError: broken"],
            "label": [1, 1, 0, 0, 1],
        }
    )


def test_apply_threshold_keeps_errors():
    assert apply_threshold(table(), 0.0).tolist() == ["keep", "discard", "keep", "discard", "error"]
    assert apply_threshold(table(), -5).tolist() == ["keep", "keep", "keep", "keep", "error"]


def test_metrics_at_threshold_hand_computed():
    m = metrics_at_threshold(table(), 0.0)
    assert (m["n"], m["kept"], m["discarded"], m["errors"]) == (5, 3, 2, 1)
    # animals a (kept), b (discarded), e (error -> kept); empties c (kept), d (discarded)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert m["recall"] == pytest.approx(2 / 3) and m["empty_removed"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(2 / 3)
    no_labels = metrics_at_threshold(table().drop(columns="label"), 0.0)
    assert "recall" not in no_labels


def test_attach_labels_by_basename():
    df = table().drop(columns="label").assign(is_night=[None] * 5)
    labels = pd.DataFrame(
        {
            "file": ["x/a.jpg", "b.jpg", "c.jpg"],
            "label": [1, 0, 0],
            "is_night": [True, False, False],
            "location": ["7", "7", "9"],
        }
    )
    out = attach_labels(df, labels)
    assert out["label"].tolist()[:3] == [1, 0, 0] and out["label"].isna().sum() == 2
    assert out["location"].tolist()[:3] == ["7", "7", "9"] and out["is_night"].iloc[0]
    alt = attach_labels(df, labels.rename(columns={"file": "file_name"}).drop(columns="is_night"))
    assert alt["label"].tolist()[:3] == [1, 0, 0]


def test_ir_night_tag(tmp_path):
    grey = np.full((40, 60, 3), 90, np.uint8)
    colour = np.zeros((40, 60, 3), np.uint8)
    colour[..., 0], colour[..., 1], colour[..., 2] = 200, 100, 50
    Image.fromarray(grey).save(tmp_path / "g.png")
    Image.fromarray(colour).save(tmp_path / "c.png")
    (tmp_path / "bad.jpg").write_bytes(b"x")
    assert ir_night(tmp_path / "g.png") is True and ir_night(tmp_path / "c.png") is False
    assert ir_night(tmp_path / "bad.jpg") is None


def _onnx_run(tmp_path: Path) -> Path:
    import torch

    from ctfilter.models.cnn import build_model
    from ctfilter.models.quantize import export_onnx

    torch.manual_seed(0)
    run = tmp_path / "run"
    export_onnx(build_model("mobilenet_v3_small", pretrained=False).eval(), run / "model.onnx", 64)
    (run / "config.json").write_text(
        json.dumps(
            {
                "model": {"arch": "mobilenet_v3_small"},
                "image_size": 64,
                "cache": {"sizes": [64, 32], "jpeg_quality": 95},
            }
        )
    )
    (run / "run_info.json").write_text(json.dumps({"threshold": 0.0, "variant": "test"}))
    return run


def _images(folder: Path, n: int = 6) -> None:
    rng = np.random.default_rng(0)
    (folder / "sub").mkdir(parents=True)
    for i in range(n):
        img = rng.integers(0, 255, (48, 64, 3)).astype(np.uint8)
        Image.fromarray(img).save(folder / ("sub" if i % 2 else "") / f"{i}.jpg")
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    pd.DataFrame(
        {"file": [f"{i}.jpg" for i in range(n)], "label": [i % 2 for i in range(n)]}
    ).to_csv(folder / "labels.csv", index=False)


def test_score_folder_matches_batch_filter(tmp_path):
    from ctfilter.cli import load_filter_model, run_filter

    run = _onnx_run(tmp_path)
    _images(tmp_path / "imgs")
    fm = load_filter_model(run)
    df, info = score_folder(tmp_path / "imgs", fm)
    assert info["n_images"] == 7 and info["backend"] == "onnx" and info["threshold"] == 0.0
    assert (
        df["error"].notna().sum() == 1
        and df.loc[df["error"].notna(), "file"].item() == "broken.jpg"
    )
    run_filter(tmp_path / "imgs", tmp_path / "out", run, threshold=None, workers=0)
    dec, finfo = load_filter_run(tmp_path / "out")
    merged = df.merge(dec, on="file", suffixes=("", "_cli"))
    ok = merged["error"].isna()
    np.testing.assert_allclose(merged.loc[ok, "score"], merged.loc[ok, "score_cli"], atol=1e-5)
    assert (apply_threshold(merged, 0.0) == merged["decision"]).all()
    assert all(Path(p).exists() for p in dec["path"])  # copied into keep/ or discard/


def test_streamlit_app_runs_headless(tmp_path):
    pytest.importorskip("streamlit")  # in requirements.txt; not preinstalled on Colab
    from streamlit.testing.v1 import AppTest

    run = _onnx_run(tmp_path)
    _images(tmp_path / "imgs")
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.text_input[0].set_value(str(run))
    at.text_input[1].set_value(str(tmp_path / "imgs"))
    at.run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert "Images" in labels and "Animals kept (recall)" in labels
    assert at.metric[0].value == "7"
    at.slider[0].set_value(at.slider[0].min).run()  # lowest threshold: everything kept
    assert not at.exception
    assert at.metric[2].value.startswith("0 ")
