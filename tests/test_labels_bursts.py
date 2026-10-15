import pandas as pd
import pytest

from ctfilter.data.bursts import assign_bursts, burst_report, bursts_from_timestamps
from ctfilter.data.labels import add_labels, binary_label, label_report
from ctfilter.data.metadata import load_metadata
from ctfilter.data.splits import resplit_cis_val

# ---------- labels ----------


@pytest.mark.parametrize(
    "cats,expected",
    [
        (["empty"], 0),
        (["opossum"], 1),
        (["car"], 1),  # vehicles are non-empty under the label rule
        (["empty", "opossum"], 1),
        (["bobcat", "opossum"], 1),
        ([], 0),
    ],
)
def test_binary_label(cats, expected):
    assert binary_label(cats) == expected


def test_add_labels_flags(ann_dir):
    df = add_labels(load_metadata(ann_dir)).set_index("image_id")
    assert df.loc["t1", "label"] == 1
    assert bool(df.loc["t1", "is_multilabel"]) and bool(df.loc["t1", "has_vehicle"])
    assert not df.loc["t1", "vehicle_only"]
    assert df.loc["v1", "label"] == 0 and not df.loc["v1", "has_vehicle"]
    rep = label_report(df.reset_index())
    assert rep["n_multilabel"] == 1 and rep["n_has_vehicle"] == 1
    assert rep["by_split"]["cis_val"] == {"n": 4, "non_empty": 2, "empty": 2}


# ---------- bursts ----------


def _frames(rows):
    df = pd.DataFrame(rows, columns=["image_id", "file_name", "location", "datetime", "seq_id"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["split"] = "train"
    return df


def test_timestamp_bursts_gap_and_location():
    df = _frames(
        [
            ("a", "a.jpg", "1", "2012-01-01 10:00:00", None),
            ("b", "b.jpg", "1", "2012-01-01 10:00:01", None),
            ("c", "c.jpg", "1", "2012-01-01 10:00:04", None),  # gap 3 s -> same burst
            ("d", "d.jpg", "1", "2012-01-01 10:00:08", None),  # gap 4 s -> new burst
            ("e", "e.jpg", "2", "2012-01-01 10:00:08", None),  # other location -> new burst
            ("f", "f.jpg", "1", None, None),  # no timestamp -> own burst
        ]
    )
    ids = bursts_from_timestamps(df, gap_seconds=3)
    assert ids[0] == ids[1] == ids[2]
    assert len({ids[0], ids[3], ids[4], ids[5]}) == 4


def test_timestamp_bursts_unsorted_input():
    df = _frames(
        [
            ("b", "b.jpg", "1", "2012-01-01 10:00:01", None),
            ("x", "x.jpg", "1", "2012-01-02 10:00:00", None),
            ("a", "a.jpg", "1", "2012-01-01 10:00:00", None),
        ]
    )
    ids = bursts_from_timestamps(df, 3)
    assert ids[0] == ids[2] != ids[1]


def test_assign_bursts_seq_id_with_fallback():
    df = _frames(
        [
            ("a", "a.jpg", "1", "2012-01-01 10:00:00", "s1"),
            ("b", "b.jpg", "1", "2012-01-01 10:00:01", "s1"),
            ("c", "c.jpg", "1", "2012-01-01 11:00:00", None),
            ("d", "d.jpg", "1", "2012-01-01 11:00:01", None),
        ]
    )
    out = assign_bursts(df, gap_seconds=3)
    assert out.loc[0, "burst_id"] == out.loc[1, "burst_id"] == "s1"
    assert (out.loc[:1, "burst_method"] == "seq_id").all()
    assert out.loc[2, "burst_id"] == out.loc[3, "burst_id"]
    assert out.loc[2, "burst_method"] == "timestamp_gap_3s"
    assert out["burst_len"].tolist() == [2, 2, 2, 2]


def test_assign_bursts_forced_timestamps():
    df = _frames(
        [
            ("a", "a.jpg", "1", "2012-01-01 10:00:00", "s1"),
            ("b", "b.jpg", "1", "2012-01-01 10:00:10", "s1"),
        ]
    )
    out = assign_bursts(df, gap_seconds=3, force_timestamps=True)
    assert out["burst_id"].nunique() == 2
    assert out["burst_method"].str.startswith("timestamp").all()


def test_burst_report(ann_dir):
    out = assign_bursts(load_metadata(ann_dir))
    rep = burst_report(out)
    assert rep["methods"] == {"seq_id": 10}
    assert rep["burst_len_counts"] == {1: 8, 2: 1}


# ---------- re-split: bursts shared with train ----------


def test_resplit_moves_bursts_shared_with_train():
    df = pd.DataFrame(
        {
            "image_id": ["t", "v_shared", "v_e1", "v_e2", "v_a1", "v_a2"],
            "split": ["train", "cis_val", "cis_val", "cis_val", "cis_val", "cis_val"],
            "seq_id": ["S", "S", "e1", "e2", "a1", "a2"],
            "categories": [["opossum"], ["opossum"], ["empty"], ["empty"], ["cat"], ["cat"]],
        }
    )
    out = resplit_cis_val(df, train_frac=0.5, seed=0).set_index("image_id")
    assert out.loc["v_shared", "split"] == "train"
    # animal stratum: 3 images, target 1.5 -> shared (1) + one more animal burst
    animals = out.loc[["v_shared", "v_a1", "v_a2"], "split"]
    assert (animals == "train").sum() == 2
    assert (out.loc[["v_e1", "v_e2"], "split"] == "train").sum() == 1
    assert out.groupby("seq_id")["split"].nunique().eq(1).all()
