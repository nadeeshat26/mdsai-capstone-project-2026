import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ctfilter.data.cache import build_cache, letterbox, pack_cache, process_image, restore_cache
from ctfilter.data.daynight import channel_diff, save_histogram, save_sample_grid, tag_night
from ctfilter.data.metadata import load_metadata
from ctfilter.data.prepare import build_table, check_table


def test_channel_diff_grey_is_zero():
    grey = np.full((8, 8, 3), 120, dtype=np.uint8)
    assert channel_diff(grey) == 0.0


def test_channel_diff_hand_computed():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[..., 0] = 30  # R=30, G=0, B=0 -> (30 + 0 + 30) / 3 = 20
    assert channel_diff(img) == pytest.approx(20.0)


def test_channel_diff_rejects_grey_2d():
    with pytest.raises(ValueError):
        channel_diff(np.zeros((4, 4)))


def test_tag_night_threshold_and_missing():
    df = pd.DataFrame({"channel_diff": [0.5, 1.99, 2.0, 10.0, None]})
    assert tag_night(df, 2.0).tolist() == [True, True, False, False, pd.NA]


def _color_jpeg(path, size=(200, 150), night=False):
    rng = np.random.default_rng(0)
    if night:
        g = rng.integers(0, 255, size[::-1], dtype=np.uint8)
        arr = np.stack([g, g, g], axis=-1)
    else:
        arr = rng.integers(0, 255, (*size[::-1], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, quality=95)


def test_letterbox_geometry():
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    out, box = letterbox(img, 64)
    assert out.size == (64, 64)
    assert box == (0, 16, 64, 48)
    a = np.asarray(out)
    assert a[0, 0].tolist() == [0, 0, 0]  # padding is black
    assert a[32, 32].tolist() == [255, 0, 0]  # content kept, nothing cropped


def test_process_image_and_stats(tmp_path):
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    _color_jpeg(src / "day.jpg")
    _color_jpeg(src / "night.jpg", night=True)
    day = process_image("day.jpg", str(src), str(cache), sizes=(64, 32), stat_size=32)
    night = process_image("night.jpg", str(src), str(cache), sizes=(64, 32), stat_size=32)
    assert day["error"] is None and night["error"] is None
    assert (day["img_width"], day["img_height"]) == (200, 150)
    assert Image.open(cache / "img64" / "day.jpg").size == (64, 64)
    assert Image.open(cache / "img32" / "night.jpg").size == (32, 32)
    assert night["channel_diff"] < 2.0 < day["channel_diff"]  # padding excluded


def test_process_image_records_errors(tmp_path):
    rec = process_image("missing.jpg", str(tmp_path), str(tmp_path / "c"), sizes=(32,))
    assert rec["error"].startswith("FileNotFoundError")


def test_build_pack_restore(tmp_path):
    src, cache, arch = tmp_path / "src", tmp_path / "cache", tmp_path / "arch"
    src.mkdir()
    for i in range(3):
        _color_jpeg(src / f"{i}.jpg")
    stats = build_cache(
        [f"{i}.jpg" for i in range(3)], src, cache, sizes=(32,), stat_size=32, workers=2
    )
    assert len(stats) == 3 and stats["error"].isna().all()
    pack_cache(cache, 32, arch)
    restored = restore_cache(arch, 32, tmp_path / "restored")
    assert sorted(p.name for p in restored.glob("*.jpg")) == ["0.jpg", "1.jpg", "2.jpg"]


def test_figures(tmp_path):
    img_dir = tmp_path / "img"
    img_dir.mkdir()
    rows = []
    for i in range(6):
        _color_jpeg(img_dir / f"{i}.jpg", night=i < 3)
        rows.append({"file_name": f"{i}.jpg", "channel_diff": 0.5 if i < 3 else 30.0})
    df = pd.DataFrame(rows)
    assert save_histogram(df, tmp_path / "h.png", 2.0).exists()
    assert save_sample_grid(df, img_dir, tmp_path / "g.png", 2.0, n_per_group=3).exists()


def test_build_table_end_to_end(ann_dir, tmp_path):
    cfg = {"paths": {"annotations_root": str(tmp_path)}, "daynight": {"threshold": 2.0}}
    files = load_metadata(ann_dir)["file_name"]
    stats = pd.DataFrame(
        {
            "file_name": files,
            "channel_diff": [0.1 if i % 2 else 20.0 for i in range(len(files))],
            "brightness": 100.0,
            "img_width": 1024,
            "img_height": 747,
        }
    )
    df, report = build_table(cfg, stats)
    check_table(df)
    assert {"label", "burst_id", "burst_method", "is_night", "orig_split"} <= set(df.columns)
    assert df["is_night"].sum() == len(files) // 2
    assert not df["is_lowlight"].any()  # brightness 100 >= 60
    stats["brightness"] = 30.0
    df_dark, rep_dark = build_table(cfg, stats)
    assert (df_dark["is_lowlight"] == ~df_dark["is_night"]).all()
    assert rep_dark["n_lowlight"] == len(files) - len(files) // 2
    assert report["split_sizes"]["train"] == 5  # 3 train + 2 cis_val bursts moved

    df_no, _ = build_table(cfg, None)
    check_table(df_no, require_night=False)
    with pytest.raises(ValueError, match="is_night"):
        check_table(df_no)
