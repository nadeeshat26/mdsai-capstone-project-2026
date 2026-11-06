"""Motion features on synthetic bursts."""

from __future__ import annotations

import numpy as np
import pytest

from ctfilter.features.motion import (
    MotionParams,
    burst_features,
    content_mask,
    difference_map,
    preprocess,
)

S = 64
FULL = (0, 0, S, S)
P = MotionParams(blur_sigma=1.0, diff_threshold=20.0, open_kernel=3)


def scene(seed: int = 0, level: float = 100.0) -> np.ndarray:
    """Textured static background (same texture for every frame of a 'camera')."""
    rng = np.random.default_rng(seed)
    base = level + rng.normal(0, 8, (S, S))
    return np.repeat(base[..., None], 3, axis=2)


def with_square(img: np.ndarray, r: int, c: int, k: int = 8, value: float = 230.0) -> np.ndarray:
    out = img.copy()
    out[r : r + k, c : c + k] = value
    return out


def u8(a: np.ndarray) -> np.ndarray:
    return a.clip(0, 255).astype(np.uint8)


def test_static_scene_has_no_motion():
    f = [u8(scene()) for _ in range(3)]
    for r in burst_features(f, FULL, P):
        assert r["has_motion"] == 1 and r["changed_frac"] == 0 and r["largest_blob_frac"] == 0


def test_moving_square_area():
    bg = scene()
    f = [u8(with_square(bg, 5, 5)), u8(with_square(bg, 28, 28)), u8(with_square(bg, 50, 50))]
    mid = burst_features(f, FULL, P)[1]
    # only the square in the middle frame survives (min of the two differences): 8x8 = 64 px,
    # widened by the blur by about one pixel per side (<= 10x10)
    assert 64 / S**2 <= mid["largest_blob_frac"] <= 100 / S**2
    assert mid["changed_frac"] == mid["largest_blob_frac"]  # one blob only


def test_three_frame_difference_suppresses_ghost():
    bg = scene()
    # object only in frame 0 -> frame 1 differs from frame 0 (ghost) but not from frame 2
    f = [u8(with_square(bg, 20, 20)), u8(bg), u8(bg)]
    r = burst_features(f, FULL, P)
    assert r[1]["changed_frac"] == 0  # middle frame: min over neighbours removes the ghost
    assert r[0]["changed_frac"] > 0  # the frame that has the object (one neighbour)
    assert r[2]["changed_frac"] == 0


def test_global_brightness_change_is_normalised():
    a, b = u8(scene(level=80.0)), u8(scene(level=80.0) * 1.6)  # e.g. auto-exposure / flash
    r = burst_features([a, b], FULL, P)
    assert all(x["changed_frac"] < 0.01 for x in r)
    # without normalisation the same pair would be all "changed"
    ga, gb = preprocess(a, 1.0), preprocess(b, 1.0)
    assert (np.abs(ga - gb) > 20).mean() > 0.9


def test_single_frame_burst():
    r = burst_features([u8(scene())], FULL, P)
    assert r == [
        {
            "has_motion": 0,
            "n_neighbours": 0,
            "changed_frac": 0.0,
            "largest_blob_frac": 0.0,
            "mean_diff": 0.0,
        }
    ]


def test_padding_excluded():
    # letterbox-like: content rows 16..48, black bars outside; a change inside the bar is ignored
    box = (0, 16, S, 48)
    bg = scene()
    bg[:16] = 0
    bg[48:] = 0
    f = [u8(bg), u8(with_square(bg, 2, 20, value=255)), u8(bg)]  # square inside the top bar
    assert burst_features(f, box, P)[1]["changed_frac"] == 0
    f = [u8(bg), u8(with_square(bg, 28, 20)), u8(bg)]  # inside the content
    r = burst_features(f, box, P)[1]
    assert 64 / (S * 32) <= r["changed_frac"] <= 100 / (S * 32)  # share of content, not image


def test_noise_removed_by_opening():
    bg = scene()
    noisy = bg.copy()
    rng = np.random.default_rng(1)
    idx = rng.integers(0, S, (30, 2))
    noisy[idx[:, 0], idx[:, 1]] = 255  # isolated hot pixels
    p = MotionParams(blur_sigma=0.0, diff_threshold=20.0, open_kernel=3)
    assert burst_features([u8(bg), u8(noisy)], FULL, p)[1]["changed_frac"] == 0
    p1 = MotionParams(blur_sigma=0.0, diff_threshold=20.0, open_kernel=1)
    assert burst_features([u8(bg), u8(noisy)], FULL, p1)[1]["changed_frac"] > 0


def test_difference_map_validation_and_mask():
    g = preprocess(u8(scene()), 1.0)
    m = content_mask(g.shape, (0, 0, 10, 10))
    assert difference_map(g, [g * 1.5], m, P)[m].max() < 1e-3  # gain removed exactly
    assert difference_map(g, [g * 1.5], m, P)[~m].max() == 0
    with pytest.raises(ValueError):
        difference_map(g, [], m, P)


def test_params_from_dict_ignores_unknown():
    p = MotionParams.from_dict({"blur_sigma": 2.0, "other": 1})
    assert p.blur_sigma == 2.0 and p.diff_threshold == MotionParams().diff_threshold


def test_compute_motion_script_end_to_end(tmp_path):
    """Fake cache + metadata -> motion_features.parquet with one row per frame."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    import pandas as pd
    import yaml
    from PIL import Image

    from ctfilter.data.cache import letterbox

    root = Path(__file__).resolve().parents[1]
    size = 64
    cache = tmp_path / "cache" / f"img{size}"
    cache.mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    bursts = [("train", 0, 3)] * 3 + [("train", 1, 3)] * 3 + [("cis_val", 0, 3), ("cis_val", 1, 1)]
    bursts += [("trans_val", 1, 2), ("cis_test", 0, 3)]
    for b, (split, label, n) in enumerate(bursts):
        bg = rng.integers(60, 140, (75, 100, 3)).astype(np.uint8)  # 100x75 original
        for k in range(n):
            img = bg.copy()
            if label:
                img[10 + 15 * k : 25 + 15 * k, 20:40] = 250
            name = f"b{b}_{k}.jpg"
            letterbox(Image.fromarray(img), size)[0].save(cache / name, quality=95)
            rows.append(
                dict(
                    image_id=f"b{b}_{k}",
                    file_name=name,
                    split=split,
                    burst_id=f"b{b}",
                    frame_num=k + 1,
                    burst_len=n,
                    label=label,
                    is_night=False,
                    img_width=100,
                    img_height=75,
                )
            )
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame(rows).to_parquet(processed / "metadata.parquet", index=False)
    cfg = {
        "base": str(root / "configs" / "motion.yaml"),
        "image_size": size,
        "workers": 1,
        "motion": {"blur_sigma": 1.0},
        "figure": {"split": "train", "n_empty": 1, "n_non_empty": 1},
        "paths": {
            "processed_dir": str(processed),
            "cache_dir": str(tmp_path / "cache"),
            "results_dir": str(tmp_path / "results"),
        },
    }
    cfg_path = tmp_path / "motion.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    r = subprocess.run(
        [sys.executable, str(root / "scripts" / "compute_motion.py"), "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    out = pd.read_parquet(tmp_path / "results" / "motion" / "motion_features.parquet")
    assert sorted(out["split"].unique()) == ["cis_val", "trans_val"]  # test split not computed
    assert len(out) == 6 and out["error"].isna().all()
    single = out[out["burst_len"] == 1]
    assert (single["has_motion"] == 0).all() and (single["changed_frac"] == 0).all()
    moving = out[out["burst_id"] == "b7"]  # cis_val, label 1, 1 frame -> no motion
    assert (moving["has_motion"] == 0).all()
    animal = out[out["burst_id"] == "b8"]  # trans_val moving square
    assert (animal["changed_frac"] > 0).all()
    assert (out[out["burst_id"] == "b6"]["changed_frac"] == 0).all()  # static empty burst
    assert (tmp_path / "results" / "figures" / "motion_train_examples.png").exists()
    assert (
        json.loads((tmp_path / "results" / "motion" / "run_info.json").read_text())["n_errors"] == 0
    )
    cfg["splits"] = ["cis_val", "cis_test"]
    cfg_path.write_text(yaml.safe_dump(cfg))
    r = subprocess.run(
        [sys.executable, str(root / "scripts" / "compute_motion.py"), "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode != 0 and "allow-test" in r.stderr


def test_dark_frame_animal_detected_only_with_normalisation():
    # IR-night-like: mean ~35, animal only 12 grey levels brighter (below threshold 20 raw)
    bg = scene(level=35.0)
    f = [u8(bg), u8(with_square(bg, 28, 28, k=10, value=47.0)), u8(bg)]
    p = MotionParams(blur_sigma=1.0, diff_threshold=20.0, open_kernel=3, target_mean=128.0)
    assert burst_features(f, FULL, p)[1]["changed_frac"] > 0
    raw = MotionParams(blur_sigma=1.0, diff_threshold=20.0, open_kernel=3, max_gain=1.0)
    assert burst_features(f, FULL, raw)[1]["changed_frac"] == 0


def test_brightness_change_matched_even_when_gain_capped():
    a, b = u8(scene(level=20.0)), u8(scene(level=20.0) * 1.6)  # both need gain > max_gain
    r = burst_features([a, b], FULL, MotionParams(blur_sigma=1.0, max_gain=4.0))
    assert all(x["changed_frac"] < 0.01 for x in r)


def test_overlay_strip_ignored():
    bg = scene()
    stamp = with_square(bg, 0, 10, k=4, value=255)  # "seconds" digit in the top strip
    p = MotionParams(blur_sigma=1.0, exclude_top=0.1, exclude_bottom=0.05)
    assert burst_features([u8(bg), u8(stamp), u8(bg)], FULL, p)[1]["changed_frac"] == 0
    p0 = MotionParams(blur_sigma=1.0)
    assert burst_features([u8(bg), u8(stamp), u8(bg)], FULL, p0)[1]["changed_frac"] > 0


def test_content_mask_strips():
    m = content_mask((100, 100), (0, 20, 100, 80), exclude_top=0.1, exclude_bottom=0.05)
    rows = np.flatnonzero(m.any(axis=1))
    assert rows.min() == 26 and rows.max() == 76  # 60 px box: 6 px top, 3 px bottom removed
    with pytest.raises(ValueError):
        content_mask((10, 10), (0, 0, 10, 10), exclude_top=0.6, exclude_bottom=0.5)
