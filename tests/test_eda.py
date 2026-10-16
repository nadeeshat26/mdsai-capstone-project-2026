import numpy as np
import pandas as pd
from PIL import Image

from ctfilter.analysis.eda import _content_box, laplacian_variance, run_eda


def _fake(tmp_path, n=40):
    img_dir = tmp_path / "img224"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        f = f"{i}.jpg"
        arr = np.zeros((224, 224, 3), np.uint8)
        arr[25:199] = rng.integers(0, 255, (174, 224, 3))
        Image.fromarray(arr).save(img_dir / f)
        label = int(i % 4 != 0)
        rows.append(
            {
                "file_name": f,
                "split": ["train", "cis_val", "trans_val", "cis_test", "trans_test"][i % 5],
                "location": str(i % 6),
                "label": label,
                "categories": ["opossum"] if label else ["empty"],
                "is_night": bool(i % 2),
                "is_lowlight": i == 5,
                "burst_id": f"b{i // 3}",
                "burst_len": 3 if i < 39 else 1,
                "has_vehicle": False,
                "is_multilabel": False,
                "max_bbox_frac": (0.001 if i % 3 == 0 else 0.1) if label else np.nan,
                "img_width": 1024,
                "img_height": 747,
            }
        )
    return pd.DataFrame(rows), img_dir


def test_content_box_matches_letterbox():
    assert _content_box(1024, 747, 224) == (0, 30, 224, 193)


def test_laplacian_variance_flat_vs_noisy(tmp_path):
    Image.fromarray(np.full((224, 224), 128, np.uint8)).save(tmp_path / "flat.jpg")
    noisy = np.random.default_rng(0).integers(0, 255, (224, 224), dtype=np.uint8)
    Image.fromarray(noisy).save(tmp_path / "noisy.jpg")
    flat = laplacian_variance(str(tmp_path / "flat.jpg"), 224, 224, 224)
    sharp = laplacian_variance(str(tmp_path / "noisy.jpg"), 224, 224, 224)
    assert flat < 1 < sharp


def test_run_eda_end_to_end(tmp_path):
    df, img_dir = _fake(tmp_path)
    blur_cache = tmp_path / "blur.parquet"
    summary = run_eda(df, img_dir, tmp_path / "figs", blur_cache=blur_cache, workers=2)
    assert blur_cache.exists()
    for path in summary["figures"].values():
        assert (tmp_path / "figs" / path.split("/")[-1]).exists()
    assert summary["class_balance_split"]["empty_share_overall"] == 0.25
    assert "gallery_easy" in summary["figures"]
    # second run reuses the blur cache
    again = run_eda(df, img_dir, tmp_path / "figs2", blur_cache=blur_cache)
    assert again["blur"] == summary["blur"]
