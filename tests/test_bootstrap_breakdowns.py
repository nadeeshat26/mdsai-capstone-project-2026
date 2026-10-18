import numpy as np
import pandas as pd
import pytest

from ctfilter.evaluation.bootstrap import burst_bootstrap, burst_indices
from ctfilter.evaluation.breakdowns import evaluate_frame, location_type, subgroup_masks
from ctfilter.evaluation.metrics import specificity_at
from ctfilter.evaluation.report import update_results_table


def test_burst_indices_groups_rows():
    rows = burst_indices(["b", "a", "b", "c", "a"])
    assert [r.tolist() for r in rows] == [[0, 2], [1, 4], [3]]


def test_bootstrap_resamples_whole_bursts():
    # Each burst is either all-empty or all-non-empty; the statistic records the share of
    # frames from burst "x" (3 frames). Image-level resampling could give any count;
    # burst-level resampling can only give multiples of 3 frames from "x".
    groups = np.array(["x", "x", "x", "y", "z"])
    y = np.array([1, 1, 1, 0, 1])
    s = np.arange(5, dtype=float)
    seen = set()

    def stat(yy, ss):
        seen.add(int(np.isin(ss, [0, 1, 2]).sum()) % 3)
        return float(len(yy))

    burst_bootstrap(y, s, groups, stat, n_boot=200, seed=1)
    assert seen == {0}


def test_bootstrap_reproducible_and_brackets_point():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), 3)
    y = np.repeat(rng.integers(0, 2, 100), 3)
    s = rng.normal(size=300) + y

    def stat(yy, ss):
        return specificity_at(yy, ss, 0.5)

    a = burst_bootstrap(y, s, groups, stat, n_boot=300, seed=42)
    b = burst_bootstrap(y, s, groups, stat, n_boot=300, seed=42)
    assert a == b
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    assert a["n_valid"] == 300


def test_bootstrap_drops_undefined_replicates():
    # one empty frame: replicates that miss its burst have undefined specificity
    groups = np.array(["a", "b", "c", "d"])
    y = np.array([1, 1, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    r = burst_bootstrap(y, s, groups, lambda yy, ss: specificity_at(yy, ss, 0.5), n_boot=200)
    assert 0 < r["n_valid"] < 200
    assert r["value"] == 1.0


def test_bootstrap_length_mismatch():
    with pytest.raises(ValueError):
        burst_bootstrap([1, 0], [0.1, 0.2], ["a"], lambda y, s: 0.0)


def _frame():
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame(
        {
            "split": ["cis_val"] * 60 + ["trans_val"] * 60,
            "label": rng.integers(0, 2, n),
            "burst_id": np.repeat(np.arange(40), 3).astype(str),
            "is_night": pd.array(rng.integers(0, 2, n).astype(bool), dtype="boolean"),
            "location": rng.choice(["1", "120", "7"], n),
        }
    )
    df["score"] = rng.normal(size=n) + 2 * df["label"]
    return df


def test_location_type_and_masks():
    assert location_type("cis_val") == "seen"
    assert location_type("trans_test") == "unseen"
    df = _frame()
    m = subgroup_masks(df, flash_cams=["120"])
    assert (m["colour"] | m["ir_night"]).all()
    assert not (m["colour"] & m["ir_night"]).any()
    assert not df.loc[m["colour_excl_flash_cams"], "location"].eq("120").any()


def test_evaluate_frame_rows_and_fixed_threshold():
    df = _frame()
    out = evaluate_frame(df, threshold=1.0, n_boot=50, flash_cams=["120"])
    assert set(out["group"]) == {"all", "colour", "ir_night", "colour_excl_flash_cams"}
    assert len(out) == 8
    row = out[(out.split == "cis_val") & (out.group == "all")].iloc[0]
    d = df[df.split == "cis_val"]
    assert row["empty_removed"] == specificity_at(d.label, d.score, 1.0)
    assert row["n"] == 60 and row["location_type"] == "seen"
    assert row["empty_removed_lo"] <= row["empty_removed"] <= row["empty_removed_hi"]
    no_ci = evaluate_frame(df, threshold=1.0, n_boot=0)
    assert "empty_removed_lo" not in no_ci


def test_update_results_table_replaces_model_rows(tmp_path):
    df = _frame()
    bd = evaluate_frame(df, threshold=1.0, n_boot=0)
    path = tmp_path / "results_table.csv"
    update_results_table(path, "m1", bd, "cis_val")
    update_results_table(path, "m2", bd, "cis_val")
    t = update_results_table(path, "m1", bd, "cis_val")
    assert len(t) == 4 and sorted(set(t.model)) == ["m1", "m2"]
    assert pd.read_csv(path).shape[0] == 4
