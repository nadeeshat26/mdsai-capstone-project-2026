"""Step 9: freezing / verification, burst rule, RQ2 gaps and the evaluate_test script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from ctfilter.evaluation.final import (
    burst_max_scores,
    burst_units,
    freeze_models,
    subset_difference,
    verify_frozen,
)
from ctfilter.evaluation.metrics import specificity_at

ROOT = Path(__file__).resolve().parents[1]


def frames() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["s"] * 6,
            "burst_id": ["a", "a", "b", "b", "c", "c"],
            "label": [0, 1, 0, 0, 1, 1],
            "score": [0.1, 0.9, 0.2, 0.6, 0.3, 0.4],
            "is_night": [True, True, False, False, False, False],
            "location": ["1"] * 6,
        }
    )


def test_burst_rule_equals_thresholding_the_burst_max():
    df = frames()
    np.testing.assert_allclose(burst_max_scores(df), [0.9, 0.9, 0.6, 0.6, 0.4, 0.4])
    # threshold 0.5: bursts a, b kept (any frame >= 0.5), c discarded
    keep = burst_max_scores(df) >= 0.5
    assert keep.tolist() == [True, True, True, True, False, False]
    u = burst_units(df)
    assert u["label"].tolist() == [1, 0, 1] and u["score"].tolist() == [0.9, 0.6, 0.4]
    assert u["n_frames"].tolist() == [2, 2, 2] and u["is_night"].tolist() == [True, False, False]


def test_subset_difference_point_and_ci():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.7).astype(int)
    s = rng.normal(size=n) + y
    groups = np.repeat(np.arange(n // 2), 2)
    strata = np.where(np.arange(n) < n // 2, "x", "z")
    a, b = strata == "x", strata == "z"

    def stat(yy, ss):
        return specificity_at(yy, ss, 0.5)

    r = subset_difference(y, s, groups, strata, a, b, stat, n_boot=200)
    assert r["diff"] == pytest.approx(stat(y[a], s[a]) - stat(y[b], s[b]))
    assert r["diff_lo"] <= r["diff"] <= r["diff_hi"] and r["n_valid"] == 200
    same = subset_difference(y, s, groups, strata, a, a, stat, n_boot=50)
    assert same["diff"] == 0 and same["diff_lo"] == 0 and same["diff_hi"] == 0
    with pytest.raises(ValueError):
        subset_difference(y[:-1], s, groups, strata, a, b, stat)


def _fake_run(d: Path, kind: str, thr: float, cnn: str | None = None) -> None:
    d.mkdir(parents=True)
    w = {"hog": "model.joblib", "torch": "checkpoints/best.pt", "onnx": "model.onnx"}
    path = d / w.get(kind, "model.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"weights-" + kind.encode())
    (d / "metrics.json").write_text(json.dumps({"threshold": thr}))
    (d / "run_info.json").write_text(json.dumps({"threshold": thr, "threshold_split": "cis_val"}))
    (d / "config.json").write_text(json.dumps({"cnn_run": cnn}))


def test_error_table_outcomes_and_causes():
    from ctfilter.analysis.errors import blur_thresholds, cause_summary, error_table, review_sample

    df = pd.DataFrame(
        {
            "split": ["t"] * 6,
            "image_id": list("abcdef"),
            "file_name": list("abcdef"),
            "location": ["1"] * 6,
            "label": [1, 1, 1, 0, 0, 1],
            "score": [-1.0, 2.0, -0.5, 1.0, -2.0, -3.0],
            "is_night": [False, True, True, False, True, False],
            "is_lowlight": [False, False, False, True, False, False],
            "max_bbox_frac": [0.005, 0.2, 0.3, np.nan, np.nan, 0.5],
            "blur_lapvar": [50.0, 50.0, 5.0, 50.0, 50.0, 50.0],
        }
    )
    thr = blur_thresholds(
        pd.DataFrame({"is_night": [False] * 10 + [True] * 10, "blur_lapvar": range(20)}), 0.1
    )
    assert thr["colour"] == pytest.approx(0.9) and thr["ir_night"] == pytest.approx(10.9)
    t = error_table(df, 0.0, {"colour": 10.0, "ir_night": 10.0}, 0.01)
    assert t["outcome"].tolist() == [
        "missed_animal",
        "kept_animal",
        "missed_animal",
        "kept_empty",
        "removed_empty",
        "missed_animal",
    ]
    assert t["primary_cause"].tolist() == [
        "small",
        "ir_night",
        "ir_night",
        "lowlight",
        "ir_night",
        "other",
    ]
    assert t["blur"].tolist() == [False, False, True, False, False, False]
    s = cause_summary(t).set_index(["error", "cause"])
    small = s.loc[("missed_animal", "small")]
    assert small["n_errors"] == 1 and small["share_of_errors"] == pytest.approx(1 / 3)
    assert small["base_rate"] == pytest.approx(1 / 4) and small["error_rate_flagged"] == 1.0
    assert s.loc[("missed_animal", "any"), "n_errors"] == 2
    assert review_sample(t)["image_id"].tolist() == ["f"]


def test_freeze_and_verify(tmp_path):
    _fake_run(tmp_path / "cnn", "torch", 0.5)
    _fake_run(tmp_path / "hybrid" / "h", "hybrid", -1.0, cnn="cnn")
    models = {"cnn": {"kind": "torch", "run": "cnn"}, "h": {"kind": "hybrid", "run": "hybrid/h"}}
    frozen = freeze_models(models, tmp_path)
    assert frozen["h"]["cnn_run"] == "cnn" and frozen["cnn"]["threshold"] == 0.5
    verify_frozen(frozen, tmp_path, ["cnn", "h"])
    (tmp_path / "cnn" / "checkpoints" / "best.pt").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="changed since freezing"):
        verify_frozen(frozen, tmp_path, ["cnn"])
    (tmp_path / "hybrid" / "h" / "metrics.json").write_text(json.dumps({"threshold": 0.0}))
    with pytest.raises(SystemExit, match="threshold changed"):
        verify_frozen(frozen, tmp_path, ["h"])
    (tmp_path / "hybrid" / "h" / "metrics.json").write_text(json.dumps({"threshold": -1.0}))
    with pytest.raises(ValueError, match="not a final model"):
        freeze_models({"h": models["h"]}, tmp_path)
    with pytest.raises(ValueError, match="unknown kind"):
        freeze_models({"x": {"kind": "svm", "run": "cnn"}}, tmp_path)


# ------------------------------------------------------------------ scripts end to end

SPLITS = {"train": 8, "cis_val": 16, "trans_val": 16, "cis_test": 24, "trans_test": 24}


def _project(tmp_path: Path) -> Path:
    """Metadata + 64 / 96 px caches + one frozen-able model of every kind with saved
    ``trans_val`` scores computed by the same pipelines."""
    from ctfilter.data.dataset import ImageArrayDataset, build_transforms, load_images
    from ctfilter.features.hog import HOG_DEFAULTS, cached_hog
    from ctfilter.models.baseline import make_model
    from ctfilter.models.cnn import build_model
    from ctfilter.models.hybrid import design_matrix
    from ctfilter.models.hybrid import make_model as make_lr
    from ctfilter.models.quantize import OnnxScorer, export_onnx
    from ctfilter.models.train import predict

    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    rows = []
    for size in (64, 96, 224):
        (cache / f"img{size}").mkdir(parents=True)
    for split, n in SPLITS.items():
        for i in range(n):
            label = int(i % 4 != 0)
            img = rng.integers(0, 120, (96, 96, 3)).astype(np.uint8)
            if label:
                img[30:60, 30:60] = 230
            name = f"{split}_{i}.jpg"
            for size in (64, 96, 224):
                Image.fromarray(img).resize((size, size)).save(cache / f"img{size}" / name)
            rows.append(
                {
                    "image_id": name,
                    "file_name": name,
                    "split": split,
                    "location": "7",
                    "burst_id": f"{split}_{i // 2}",
                    "burst_len": 2,
                    "label": np.int8(label),
                    "is_night": bool(i % 3 == 0),
                    "is_lowlight": False,
                    "max_bbox_frac": (0.005 if i % 2 else 0.2) if label else np.nan,
                    "img_width": 96,
                    "img_height": 96,
                    "categories": ["deer"] if label else ["empty"],
                }
            )
    meta = pd.DataFrame(rows)
    meta["is_night"] = meta["is_night"].astype("boolean")
    meta["is_lowlight"] = meta["is_lowlight"].astype("boolean")
    processed = tmp_path / "processed"
    processed.mkdir()
    meta.to_parquet(processed / "metadata.parquet", index=False)
    res = tmp_path / "results"
    tv = meta[meta["split"] == "trans_val"].reset_index(drop=True)
    cols = ["image_id", "split", "burst_id", "label", "is_night", "location"]

    def save(run: str, cfg: dict, s: np.ndarray, thr: float) -> Path:
        d = res / run
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "metrics.json").write_text(json.dumps({"threshold": thr}))
        (d / "run_info.json").write_text(json.dumps({"threshold": thr, "threshold_split": "x"}))
        tv[cols].assign(score=s).to_parquet(d / "scores.parquet", index=False)
        return d

    # torch CNN
    torch.manual_seed(0)
    net = build_model("mobilenet_v3_small", pretrained=False).eval()
    arr = load_images(tv["file_name"].tolist(), cache / "img64", 64, workers=1)
    s_cnn = predict(net, ImageArrayDataset(arr, tv["label"], build_transforms(False, 64)), "cpu")
    d = save("cnn", {"model": {"arch": "mobilenet_v3_small"}, "image_size": 64}, s_cnn, 0.0)
    (d / "checkpoints").mkdir()
    torch.save(net.state_dict(), d / "checkpoints" / "best.pt")
    # ONNX of the same network
    onnx_path = export_onnx(net, res / "quant" / "cnn_onnx" / "model.onnx", 64)
    s_onnx = OnnxScorer(onnx_path).score(arr)
    save("quant/cnn_onnx", {"image_size": 64}, s_onnx, 0.0)
    # HOG + LR
    hp = {**HOG_DEFAULTS, "image_size": 96}
    X = cached_hog(tv["file_name"].tolist(), cache / "img96", tmp_path / "x.npz", hp, 1)
    hog = make_model(0.1).fit(X, tv["label"])
    d = save("hog", {"hog": {**hp, "workers": 1}}, hog.decision_function(X), 0.0)
    joblib.dump(hog, d / "model.joblib")
    # motion features (val + test) and a CNN + motion fusion model
    for mdir, sp in (
        ("motion", ["cis_val", "trans_val"]),
        ("motion_test", ["cis_test", "trans_test"]),
    ):
        m = meta[meta["split"].isin(sp)][["image_id", "split", "burst_id", "burst_len"]].copy()
        m["has_motion"] = 1
        m["changed_frac"] = rng.random(len(m)) * 0.1
        m["largest_blob_frac"] = m["changed_frac"] / 2
        m["error"] = None
        (res / mdir).mkdir(parents=True)
        m.to_parquet(res / mdir / "motion_features.parquet", index=False)
    mv = pd.read_parquet(res / "motion" / "motion_features.parquet")
    fr = tv[["image_id"]].merge(mv, on="image_id").assign(cnn_logit=s_cnn)
    feats = ["cnn_logit", "log_changed", "log_blob", "has_motion"]
    Xh = design_matrix(fr, feats, 1e-4)
    lr = make_lr().fit(Xh, tv["label"])
    hcfg = {"variant": "motion", "cnn_run": "cnn", "model": {"eps": 1e-4}}
    d = save("hybrid/cnn+motion", hcfg, lr.decision_function(Xh), 0.0)
    joblib.dump(lr, d / "model.joblib")

    cfg = yaml.safe_load((ROOT / "configs" / "final.yaml").read_text())
    cfg.pop("base")
    cfg |= {  # replace (not deep-merge) the model list and pairs
        "paths": {
            "processed_dir": str(processed),
            "cache_dir": str(cache),
            "results_dir": str(res),
        },
        "num_workers": 0,
        "n_boot": 20,
        "flash_cams": [],
        "deployed": "cnn_onnx",
        "models": {
            "hog": {"kind": "hog", "run": "hog"},
            "cnn": {"kind": "torch", "run": "cnn"},
            "cnn_onnx": {"kind": "onnx", "run": "quant/cnn_onnx"},
            "cnn+motion": {"kind": "hybrid", "run": "hybrid/cnn+motion"},
        },
        "pairs": [["cnn", "hog"], ["cnn_onnx", "cnn"], ["cnn+motion", "cnn"]],
        "rq2_models": ["cnn"],
        "criteria": {"min_recall": 0.95, "max_loss_pp": 3.0, "reference": "cnn"},
    }
    p = tmp_path / "final.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, timeout=900, cwd=ROOT
    )


def test_freeze_score_report_end_to_end(tmp_path):
    cfg = _project(tmp_path)
    res = tmp_path / "results"
    freeze, ev = (
        str(ROOT / "scripts" / "freeze_final.py"),
        str(ROOT / "scripts" / "evaluate_test.py"),
    )
    r = _script(freeze, "--config", str(cfg))
    assert r.returncode == 0, r.stderr[-3000:]
    frozen = json.loads((res / "final_config.json").read_text())
    assert set(frozen["models"]) == {"hog", "cnn", "cnn_onnx", "cnn+motion"}
    assert frozen["models"]["cnn+motion"]["cnn_run"] == "cnn"
    assert _script(freeze, "--config", str(cfg)).returncode != 0  # no silent re-freeze

    r = _script(ev, "score", "--config", str(cfg))
    assert r.returncode == 0, r.stderr[-3000:]
    for name in frozen["models"]:
        s = pd.read_parquet(res / "test" / name / "scores.parquet")
        assert set(s["split"]) == {"cis_test", "trans_test"} and len(s) == 48
        info = json.loads((res / "test" / name / "run_info.json").read_text())
        assert info["check"]["max_abs_diff"] < 1e-3 and info["check"]["split"] == "trans_val"
    onnx = pd.read_parquet(res / "test" / "cnn_onnx" / "scores.parquet")
    cnn = pd.read_parquet(res / "test" / "cnn" / "scores.parquet")
    np.testing.assert_allclose(onnx["score"], cnn["score"], atol=1e-3)
    n_runs = len((res / "test" / "runs.jsonl").read_text().splitlines())
    r = _script(ev, "score", "--config", str(cfg))  # write-once: nothing re-scored
    assert r.returncode == 0 and "already scored" in r.stderr
    assert len((res / "test" / "runs.jsonl").read_text().splitlines()) == n_runs
    assert _script(freeze, "--config", str(cfg), "--force").returncode != 0  # scores exist

    r = _script(ev, "report", "--config", str(cfg), "--workers", "2")
    assert r.returncode == 0, r.stderr[-3000:]
    m = pd.read_csv(res / "test" / "metrics.csv")
    assert set(m["unit"]) == {"frame", "frame_burst_rule", "burst"}
    assert set(m["model"]) == set(frozen["models"])
    burst = m[(m["unit"] == "burst") & (m["group"] == "all") & (m["model"] == "cnn")]
    assert (burst["n"] == 12).all()  # 24 frames, bursts of 2
    rule = m[(m["unit"] == "frame_burst_rule") & (m["group"] == "all")]
    frame = m[(m["unit"] == "frame") & (m["group"] == "all")]
    merged = rule.merge(frame, on=["model", "split"], suffixes=("_rule", "_frame"))
    assert (merged["recall_rule"] >= merged["recall_frame"] - 1e-12).all()  # rule only adds
    c = pd.read_csv(res / "test" / "comparisons_test.csv")
    assert len(c) == 3 * 2 * 4 * 3  # pairs x splits x groups x metrics
    g = pd.read_csv(res / "test" / "rq2_gaps.csv")
    assert set(g["gap"]) == {"seen_vs_unseen", "colour_vs_ir_night"}
    crit = json.loads((res / "test" / "criteria_test.json").read_text())
    assert set(crit["splits"]) == {"cis_test", "trans_test"}
    assert "loss_pp" in crit["splits"]["cis_test"]
    assert (res / "test" / "summary_tables.md").read_text().startswith("# Step 9")

    # error analysis (deployed + CNN)
    ea = str(ROOT / "scripts" / "error_analysis.py")
    r = _script(ea, "--config", str(cfg), "--models", "cnn_onnx", "cnn", "--n-train", "8")
    assert r.returncode == 0, r.stderr[-3000:]
    causes = pd.read_csv(res / "test" / "error_causes.csv")
    assert set(causes["model"]) == {"cnn_onnx", "cnn"}
    assert set(causes["error"]) == {"missed_animal", "kept_empty"}
    errs = pd.read_parquet(res / "test" / "errors_cnn.parquet")
    assert len(errs) == 48 and set(errs["outcome"]) <= {
        "missed_animal",
        "kept_animal",
        "kept_empty",
        "removed_empty",
    }
    assert (res / "test" / "error_review_sample.csv").exists()

    # a changed weights file stops the score phase
    (res / "hog" / "model.joblib").write_bytes(b"x")
    r = _script(ev, "score", "--config", str(cfg), "--models", "hog", "--force")
    assert r.returncode != 0 and "changed since freezing" in r.stderr
