"""Shared fixtures: a tiny synthetic CCT20-style annotation folder."""

import json

import pytest

CATEGORIES = [{"id": 30, "name": "empty"}, {"id": 1, "name": "opossum"}, {"id": 33, "name": "car"}]


def _img(iid, loc, seq, frame, n_frames):
    return {
        "id": iid,
        "file_name": f"{iid}.jpg",
        "width": 2048,
        "height": 1494,
        "location": loc,
        "date_captured": f"2012-01-01 00:00:0{frame}",
        "seq_id": seq,
        "seq_num_frames": n_frames,
        "frame_num": frame,
        "rights_holder": "x",
    }


def _write(path, images, annotations):
    path.write_text(
        json.dumps(
            {"info": {}, "categories": CATEGORIES, "images": images, "annotations": annotations}
        )
    )


@pytest.fixture
def ann_dir(tmp_path):
    """Five split files; train: 3 imgs, cis_val: 4 imgs, others: 1 img each."""
    d = tmp_path / "eccv_18_annotation_files"
    d.mkdir()
    _write(
        d / "train_annotations.json",
        [_img("t1", 1, "s1", 1, 2), _img("t2", 1, "s1", 2, 2), _img("t3", 2, "s2", 1, 1)],
        [
            {"id": "a1", "image_id": "t1", "category_id": 1, "bbox": [0, 0, 1, 1]},
            {"id": "a2", "image_id": "t1", "category_id": 33, "bbox": [0, 0, 1, 1]},
            {"id": "a3", "image_id": "t2", "category_id": 1},
            {"id": "a4", "image_id": "t3", "category_id": 1, "bbox": [0, 0, 1, 1]},
        ],
    )
    _write(
        d / "cis_val_annotations.json",
        [
            _img("v1", 1, "e1", 1, 1),
            _img("v2", 2, "e2", 1, 1),
            _img("v3", 1, "m1", 1, 1),
            _img("v4", 2, "m2", 1, 1),
        ],
        [
            {"id": "b1", "image_id": "v1", "category_id": 30},
            {"id": "b2", "image_id": "v2", "category_id": 30},
            {"id": "b3", "image_id": "v3", "category_id": 1},
            {"id": "b4", "image_id": "v4", "category_id": 1},
        ],
    )
    for split, loc in [("trans_val", 9), ("cis_test", 1), ("trans_test", 8)]:
        iid = f"{split}_1"
        _write(
            d / f"{split}_annotations.json",
            [_img(iid, loc, f"{split}_s", 1, 1)],
            [{"id": f"{split}_a", "image_id": iid, "category_id": 30}],
        )
    return d
