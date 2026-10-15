import pandas as pd
import pytest

from ctfilter.data.metadata import load_metadata
from ctfilter.data.splits import is_empty_image, resplit_cis_val


def _synthetic(n_empty_bursts=40, n_animal_bursts=60, frames=3):
    rows = []
    for kind, n in (("empty", n_empty_bursts), ("animal", n_animal_bursts)):
        for b in range(n):
            for f in range(frames):
                cats = ["empty"] if kind == "empty" else ["opossum"]
                rows.append(
                    {
                        "image_id": f"{kind}{b}_{f}",
                        "split": "cis_val",
                        "seq_id": f"{kind}{b}",
                        "categories": cats,
                    }
                )
    rows.append({"image_id": "tr", "split": "train", "seq_id": "x", "categories": ["opossum"]})
    return pd.DataFrame(rows)


def test_is_empty_image():
    assert is_empty_image(["empty"])
    assert not is_empty_image(["opossum"])
    assert not is_empty_image(["empty", "car"])


def test_bursts_never_split_and_fraction_respected():
    out = resplit_cis_val(_synthetic(), train_frac=0.5, seed=42)
    cis = out[out.orig_split == "cis_val"]
    assert cis.groupby("seq_id")["split"].nunique().eq(1).all()
    empty = cis[cis.categories.map(is_empty_image)]
    animal = cis[~cis.categories.map(is_empty_image)]
    assert (empty.split == "train").mean() == pytest.approx(0.5, abs=0.05)
    assert (animal.split == "train").mean() == pytest.approx(0.5, abs=0.05)
    assert set(cis.split) == {"train", "cis_val"}


def test_other_splits_untouched_and_deterministic():
    df = _synthetic()
    a = resplit_cis_val(df, seed=42)
    b = resplit_cis_val(df, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[a.image_id == "tr", "split"].item() == "train"
    assert len(a) == len(df)


def test_invalid_fraction():
    with pytest.raises(ValueError):
        resplit_cis_val(_synthetic(), train_frac=1.0)


def test_on_loaded_metadata(ann_dir):
    out = resplit_cis_val(load_metadata(ann_dir), train_frac=0.5)
    moved = out[(out.orig_split == "cis_val") & (out.split == "train")]
    # one of the two empty bursts and one of the two animal bursts move
    assert sorted(moved.categories.map(tuple).tolist()) == [("empty",), ("opossum",)]
    assert out.loc[out.orig_split == "cis_test", "split"].eq("cis_test").all()
