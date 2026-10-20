import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from ctfilter.features.hog import HOG_DEFAULTS, cached_hog, compute_hog, hog_features, hog_length
from ctfilter.models.baseline import make_model, score, tune_c
from ctfilter.utils.io import load_config

ROOT = Path(__file__).resolve().parents[1]


def _image(rng, animal: bool) -> np.ndarray:
    """96 px letterboxed greyscale-ish RGB: smooth background, a bright blob if 'animal'."""
    a = np.zeros((96, 96, 3), np.uint8)
    yy, xx = np.mgrid[13:83, 0:96]
    a[13:83] = (60 + 0.5 * xx + rng.normal(0, 3, xx.shape))[..., None].clip(0, 255)
    if animal:
        r, c = rng.integers(20, 60), rng.integers(5, 70)
        a[r : r + 16, c : c + 20] = 230
    return a


def test_hog_length_and_shape():
    assert hog_length() == 4356
    assert hog_length({"image_size": 64}) == 7 * 7 * 4 * 9
    f = hog_features(np.zeros((96, 96), np.uint8))
    assert f.shape == (4356,) and f.dtype == np.float32
    with pytest.raises(ValueError, match="96x96"):
        hog_features(np.zeros((90, 96), np.uint8))


def test_compute_and_cache_hog(tmp_path):
    rng = np.random.default_rng(0)
    names = []
    for i in range(6):
        Image.fromarray(_image(rng, i % 2 == 0)).save(tmp_path / f"{i}.jpg")
        names.append(f"{i}.jpg")
    X = compute_hog(names, tmp_path, workers=2)
    assert X.shape == (6, 4356)
    assert np.array_equal(X, compute_hog(names, tmp_path, workers=1))  # deterministic
    cache = tmp_path / "f" / "hog.npz"
    a = cached_hog(names, tmp_path, cache, workers=1)
    (tmp_path / "0.jpg").unlink()  # cache hit must not need the images
    b = cached_hog(names, tmp_path, cache, workers=1)
    assert np.array_equal(a, b)
    with pytest.raises(FileNotFoundError):  # different file list -> recompute -> missing file
        cached_hog(names[::-1], tmp_path, cache, workers=1)
    assert HOG_DEFAULTS["image_size"] == 96


def test_tune_c_selects_and_scores():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 20))
    y = (X[:, 0] + 0.3 * rng.normal(size=400) > -1.2).astype(int)
    model, grid = tune_c(X[:300], y[:300], X[300:], y[300:], [0.01, 1.0], seed=42)
    assert grid["selected"].sum() == 1
    assert set(grid.columns) >= {"C", "empty_removed_at_recall", "pr_auc_empty", "converged"}
    s = score(model, X[300:])
    assert s.shape == (100,) and np.corrcoef(s, X[300:, 0])[0, 1] > 0.8
    lr = make_model(0.1)[-1]
    assert lr.class_weight == "balanced"


def test_load_config_list_base(tmp_path):
    (tmp_path / "a.yaml").write_text("paths: {x: 1, y: 1}\nk: a\n")
    (tmp_path / "b.yaml").write_text("paths: {y: 2}\n")
    (tmp_path / "c.yaml").write_text("base: [a.yaml, b.yaml]\nk: c\n")
    assert load_config(tmp_path / "c.yaml") == {"paths": {"x": 1, "y": 2}, "k": "c"}
    colab = load_config(ROOT / "configs" / "baseline_colab.yaml")
    assert colab["paths"]["cache_dir"].startswith("/content")
    assert colab["run_name"] == "baseline_hog" and colab["splits"]["threshold"] == "cis_val"


def _fake_project(tmp_path: Path, splits: dict[str, int]) -> Path:
    rng = np.random.default_rng(1)
    img_dir = tmp_path / "cache" / "img96"
    img_dir.mkdir(parents=True)
    rows = []
    for split, n in splits.items():
        for i in range(n):
            label = int(i % 4 != 0)  # 25% empty
            name = f"{split}_{i}.jpg"
            Image.fromarray(_image(rng, bool(label))).save(img_dir / name)
            rows.append(
                {
                    "image_id": name,
                    "file_name": name,
                    "split": split,
                    "location": "120" if i % 5 == 0 else "7",
                    "burst_id": f"{split}_{i // 2}",
                    "label": np.int8(label),
                    "is_night": bool(i % 3 == 0),
                    "is_lowlight": False,
                }
            )
    processed = tmp_path / "processed"
    processed.mkdir()
    df = pd.DataFrame(rows)
    df["is_night"] = df["is_night"].astype("boolean")
    df["is_lowlight"] = df["is_lowlight"].astype("boolean")
    df.to_parquet(processed / "metadata.parquet", index=False)
    base = yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text())
    base.pop("base")
    base["paths"] = {
        "processed_dir": str(processed),
        "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(tmp_path / "results"),
    }
    base["baseline"]["c_grid"] = [0.01, 0.1]
    base["evaluation"]["n_boot"] = 20
    base["hog"]["workers"] = 2
    cfg = tmp_path / "baseline_test.yaml"
    cfg.write_text(yaml.safe_dump(base))
    return cfg


def _run(cfg: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_baseline.py"), "--config", str(cfg)],
        capture_output=True,
        text=True,
    )


def test_train_baseline_script_end_to_end(tmp_path):
    cfg = _fake_project(tmp_path, {"train": 40, "cis_val": 24, "trans_val": 24, "cis_test": 8})
    r = _run(cfg)
    assert r.returncode == 0, r.stderr
    out = tmp_path / "results" / "baseline_hog"
    for f in (
        "config.json",
        "run_info.json",
        "c_grid.csv",
        "metrics.csv",
        "metrics.json",
        "scores.parquet",
        "model.joblib",
    ):
        assert (out / f).exists(), f
    info = json.loads((out / "run_info.json").read_text())
    assert info["threshold_split"] == "cis_val" and info["hog_length"] == 4356
    scores = pd.read_parquet(out / "scores.parquet")
    assert set(scores["split"]) == {"cis_val", "trans_val"}  # test split never scored
    m = pd.read_csv(out / "metrics.csv")
    cis = m[(m.split == "cis_val") & (m.group == "all")].iloc[0]
    assert cis["recall"] >= 0.95  # threshold chosen on cis_val meets the target there
    table = pd.read_csv(tmp_path / "results" / "results_table.csv")
    assert set(table["split"]) == {"cis_val", "trans_val"}


def test_train_baseline_refuses_test_split(tmp_path):
    cfg = _fake_project(tmp_path, {"train": 8, "cis_val": 8})
    c = yaml.safe_load(cfg.read_text())
    c["splits"]["evaluate"] = ["cis_val", "cis_test"]
    cfg.write_text(yaml.safe_dump(c))
    r = _run(cfg)
    assert r.returncode != 0 and "reserved for Step 9" in r.stderr
