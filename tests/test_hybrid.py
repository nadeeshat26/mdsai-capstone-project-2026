"""Fusion model: grouped cross-fitting, features, and the scripts end to end."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ctfilter.evaluation.thresholds import choose_threshold
from ctfilter.models.hybrid import (
    FEATURE_SETS,
    burst_folds,
    coefficients,
    cross_fit,
    design_matrix,
    make_model,
)

ROOT = Path(__file__).resolve().parents[1]


def toy(n_bursts: int = 60, seed: int = 0) -> pd.DataFrame:
    """Bursts of 1-3 frames; empties have low CNN logits and little motion."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_bursts):
        label = int(b % 3 != 0)
        n = 1 if b % 7 == 0 else 3
        for k in range(n):
            moving = label and n > 1
            rows.append(
                {
                    "image_id": f"b{b}_{k}",
                    "burst_id": f"b{b}",
                    "label": label,
                    "burst_len": n,
                    "has_motion": int(n > 1),
                    "cnn_logit": rng.normal(1.0 if label else -1.0, 1.0),
                    "changed_frac": rng.uniform(0.01, 0.05) if moving else 0.0,
                    "largest_blob_frac": rng.uniform(0.005, 0.03) if moving else 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_folds_keep_bursts_together_and_are_seeded():
    d = toy()
    f1 = burst_folds(d["label"], d["burst_id"], 5, 42)
    f2 = burst_folds(d["label"], d["burst_id"], 5, 42)
    np.testing.assert_array_equal(f1, f2)
    assert set(f1) == set(range(5))
    assert d.assign(f=f1).groupby("burst_id")["f"].nunique().max() == 1
    # every fold has both classes (stratified)
    assert d.assign(f=f1).groupby("f")["label"].nunique().min() == 2


def test_cross_fit_is_out_of_fold():
    d = toy()
    X = design_matrix(d, FEATURE_SETS["motion"])
    y = d["label"].to_numpy()
    folds = burst_folds(y, d["burst_id"], 5, 42)
    oof = cross_fit(X, y, folds)
    assert np.isfinite(oof).all()
    for k in range(5):  # equals a model fitted without fold k
        m = make_model().fit(X[folds != k], y[folds != k])
        np.testing.assert_allclose(oof[folds == k], m.decision_function(X[folds == k]))
    # and differs from in-sample scores of the full model
    full = make_model().fit(X, y).decision_function(X)
    assert not np.allclose(oof, full)


def test_cross_fit_single_class_fold_raises():
    X = np.arange(8, dtype=float)[:, None]
    y = np.array([1, 1, 1, 1, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        cross_fit(X, y, np.array([0, 0, 0, 0, 1, 1, 1, 1]))


def test_design_matrix_logs_and_checks():
    d = pd.DataFrame(
        {
            "cnn_logit": [0.5, -1.0],
            "changed_frac": [0.0, 0.0099],
            "largest_blob_frac": [0.0, 0.0],
            "has_motion": [0, 1],
        }
    )
    X = design_matrix(d, FEATURE_SETS["motion"], eps=1e-4)
    np.testing.assert_allclose(X[:, 1], [-4.0, -2.0])
    np.testing.assert_allclose(X[:, 0], [0.5, -1.0])
    with pytest.raises(ValueError):
        design_matrix(d.assign(cnn_logit=[np.nan, 0.0]), ["cnn_logit"])


def test_coefficients_signs():
    d = toy(120)
    cols = FEATURE_SETS["motion"]
    m = make_model().fit(design_matrix(d, cols), d["label"])
    c = coefficients(m, cols)
    assert set(c) == {*cols, "intercept"}
    assert c["cnn_logit"] > 0 and c["log_changed"] > 0


# ------------------------------------------------------------------ scripts end to end


def fake_results(tmp: Path) -> Path:
    """Results folder with 3 CNN runs + HOG (same frames) and motion features; returns config."""
    rng = np.random.default_rng(1)
    frames = []
    for split, nb in (("cis_val", 90), ("trans_val", 40)):
        d = toy(nb, seed=hash(split) % 100)
        d["image_id"] = split + "_" + d["image_id"]
        d["burst_id"] = split + "_" + d["burst_id"]
        d["split"] = split
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["file_name"] = d["image_id"] + ".jpg"
    d["location"] = np.where(d["split"] == "cis_val", "1", "9")
    d["is_night"] = rng.random(len(d)) < 0.5
    d["is_lowlight"] = False
    res, proc = tmp / "results", tmp / "processed"
    proc.mkdir(parents=True)
    d[["image_id", "burst_len"]].to_parquet(proc / "metadata.parquet", index=False)
    base = [
        "image_id",
        "file_name",
        "split",
        "location",
        "burst_id",
        "label",
        "is_night",
        "is_lowlight",
    ]
    for i, run in enumerate(["mobilenet_fe", "mobilenet_ft", "resnet50_ft", "baseline_hog"]):
        s = d[base].assign(score=d["cnn_logit"] + rng.normal(0, 0.3 * (i + 1), len(d)))
        (res / run).mkdir(parents=True)
        s.to_parquet(res / run / "scores.parquet", index=False)
        c = s[s["split"] == "cis_val"]
        t = choose_threshold(c["label"], c["score"], 0.95)
        (res / run / "metrics.json").write_text(json.dumps({"threshold": t}))
    (res / "motion").mkdir()
    m = d[
        [
            "image_id",
            "split",
            "burst_id",
            "burst_len",
            "has_motion",
            "changed_frac",
            "largest_blob_frac",
        ]
    ].assign(error=None)
    m.to_parquet(res / "motion" / "motion_features.parquet", index=False)
    cfg = {
        "base": str(ROOT / "configs" / "hybrid.yaml"),
        "paths": {"results_dir": str(res), "processed_dir": str(proc)},
    }
    p = tmp / "hybrid.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def run(script: str, cfg: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *extra],
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_train_hybrid_and_compare_end_to_end(tmp_path):
    cfg = fake_results(tmp_path)
    r = run("train_hybrid.py", cfg, "--n-boot", "20")
    assert r.returncode == 0, r.stderr[-3000:]
    res = tmp_path / "results"
    names = ["motion_only"] + [
        f"{c}+{v}"
        for v in ("has_motion", "motion")
        for c in ("mobilenet_fe", "mobilenet_ft", "resnet50_ft")
    ]
    for n in names:
        info = json.loads((res / "hybrid" / n / "run_info.json").read_text())
        s = pd.read_parquet(res / "hybrid" / n / "scores.parquet")
        cis = s[s["split"] == "cis_val"]
        # threshold is chosen on the saved (out-of-fold) cis_val scores
        assert info["threshold"] == pytest.approx(
            choose_threshold(cis["label"], cis["score"], 0.95)
        )
        assert s["score"].notna().all() and set(s["split"]) == {"cis_val", "trans_val"}
        metrics = pd.read_csv(res / "hybrid" / n / "metrics.csv")
        assert "multi_frame" in set(metrics["group"])
    table = pd.read_csv(res / "results_table.csv")
    assert set(names) <= set(table["model"])
    summ = pd.read_csv(res / "hybrid" / "summary.csv")
    assert {"coef_has_motion", "coef_intercept"} <= set(summ.columns)

    ccfg = tmp_path / "compare.yaml"
    ccfg.write_text(
        yaml.safe_dump(
            {
                "base": str(ROOT / "configs" / "compare_hybrid.yaml"),
                "paths": {"results_dir": str(res), "processed_dir": str(tmp_path / "processed")},
            }
        )
    )
    r = run("compare_models.py", ccfg, "--n-boot", "20")
    assert r.returncode == 0, r.stderr[-3000:]
    c = pd.read_csv(res / "comparisons_hybrid.csv")
    assert len(c) == 10 * 2 * 4 * 3  # pairs x splits x groups x metrics
    assert set(c["group"]) == {"all", "multi_frame", "colour", "ir_night"}


def test_train_hybrid_refuses_test_and_missing_motion(tmp_path):
    cfg = fake_results(tmp_path)
    c = yaml.safe_load(cfg.read_text())
    c["evaluate"] = ["cis_val", "cis_test"]
    cfg.write_text(yaml.safe_dump(c))
    r = run("train_hybrid.py", cfg, "--n-boot", "0")
    assert r.returncode != 0 and "Step 9" in r.stderr
    c["evaluate"] = ["cis_val", "trans_val"]
    cfg.write_text(yaml.safe_dump(c))
    mp = tmp_path / "results" / "motion" / "motion_features.parquet"
    pd.read_parquet(mp).iloc[3:].to_parquet(mp, index=False)
    r = run("train_hybrid.py", cfg, "--n-boot", "0")
    assert r.returncode != 0 and "without motion features" in r.stderr
