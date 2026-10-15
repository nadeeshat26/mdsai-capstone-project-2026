import pandas as pd
import pytest

from ctfilter.data.metadata import COLUMNS, find_annotations_dir, find_images_dir, load_metadata
from ctfilter.data.verify import VerificationError, check_files, check_split_sizes, verify


def test_load_metadata_columns_and_rows(ann_dir):
    df = load_metadata(ann_dir)
    assert list(df.columns) == COLUMNS
    assert df["split"].value_counts().to_dict() == {
        "train": 3,
        "cis_val": 4,
        "trans_val": 1,
        "cis_test": 1,
        "trans_test": 1,
    }


def test_multilabel_and_bbox_counts(ann_dir):
    df = load_metadata(ann_dir).set_index("image_id")
    assert df.loc["t1", "categories"] == ["car", "opossum"]
    assert df.loc["t1", "n_annotations"] == 2
    assert df.loc["t2", "n_bboxes"] == 0
    assert df.loc["v1", "categories"] == ["empty"]
    assert df.loc["t1", "max_bbox_frac"] == pytest.approx(1 / (2048 * 1494))
    assert pd.isna(df.loc["t2", "max_bbox_frac"])  # annotation without bbox


def test_types(ann_dir):
    df = load_metadata(ann_dir)
    assert pd.api.types.is_datetime64_any_dtype(df["datetime"])
    assert df["location"].map(type).eq(str).all()
    assert df.loc[df.image_id == "t2", "frame_num"].item() == 2


def test_find_dirs(ann_dir, tmp_path):
    assert find_annotations_dir(tmp_path) == ann_dir
    img_dir = tmp_path / "imgs" / "nested"
    img_dir.mkdir(parents=True)
    (img_dir / "t1.jpg").write_bytes(b"")
    assert find_images_dir(tmp_path / "imgs", "t1.jpg") == img_dir
    with pytest.raises(FileNotFoundError):
        find_images_dir(tmp_path / "imgs", "missing.jpg")


def test_verify_sizes(ann_dir):
    df = load_metadata(ann_dir)
    expected = {"train": 3, "cis_val": 4, "trans_val": 1, "cis_test": 1, "trans_test": 1}
    assert verify(df, expected, images_dir=None)["files_checked"] is False
    with pytest.raises(VerificationError, match="train: got 3, expected 4"):
        check_split_sizes(df, {**expected, "train": 4})


def test_verify_detects_location_overlap(ann_dir):
    df = load_metadata(ann_dir)
    df.loc[df.split == "trans_val", "location"] = "1"
    with pytest.raises(VerificationError, match="both cis and trans"):
        verify(df, df["split"].value_counts().to_dict(), images_dir=None)


def test_check_files(ann_dir, tmp_path):
    df = load_metadata(ann_dir)
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for f in df["file_name"].iloc[:-1]:
        (img_dir / f).write_bytes(b"")
    with pytest.raises(VerificationError, match="1 of 10 image files missing"):
        check_files(df, img_dir)
    (img_dir / df["file_name"].iloc[-1]).write_bytes(b"")
    assert check_files(df, img_dir) == 10
