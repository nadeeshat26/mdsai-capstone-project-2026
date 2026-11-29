"""Step 11 clean-run comparison (scripts/check_clean_run.py) on synthetic outputs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_clean_run.py"


def make_outputs(base: Path, score_shift: float = 0.0, label_flip: bool = False) -> None:
    rng = np.random.default_rng(0)
    n = 40
    meta = pd.DataFrame(
        {
            "image_id": [f"im{i}" for i in range(n)],
            "split": ["cis_val"] * 20 + ["trans_val"] * 20,
            "label": (np.arange(n) % 3 != 0).astype(np.int8),
            "burst_id": [f"b{i // 2}" for i in range(n)],
            "location": ["7"] * n,
            "is_night": pd.array([i % 2 == 0 for i in range(n)], dtype="boolean"),
            "is_lowlight": pd.array([False] * n, dtype="boolean"),
            "channel_diff": rng.random(n),
        }
    )
    if label_flip:
        meta.loc[0, "label"] = 1 - meta.loc[0, "label"]
    (base / "data" / "processed").mkdir(parents=True)
    meta.to_parquet(base / "data" / "processed" / "metadata.parquet")
    (base / "data" / "downloads").mkdir()
    (base / "data" / "downloads" / "manifest.json").write_text(
        json.dumps(
            {"images": {"bytes": 10, "sha256": "ab"}, "annotations": {"bytes": 2, "sha256": "cd"}}
        )
    )
    run = base / "run"
    run.mkdir()
    (run / "run_info.json").write_text(json.dumps({"best_C": 1e-4, "threshold": 0.0}))
    scores = meta[["split", "image_id"]].assign(score=np.linspace(-2, 2, n) + score_shift)
    scores.to_parquet(run / "scores.parquet")
    pd.DataFrame(
        {
            "split": ["cis_val", "trans_val"],
            "location_type": ["seen", "unseen"],
            "group": ["all", "all"],
            "recall": [0.95, 0.92 + score_shift],
            "empty_removed": [0.3, 0.36],
            "pr_auc_empty": [0.6, 0.5],
        }
    ).to_csv(run / "metrics.csv", index=False)


def run_check(new: Path, ref: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--data",
            str(new / "data"),
            "--reference-data",
            str(ref / "data"),
            "--run",
            str(new / "run"),
            "--reference-run",
            str(ref / "run"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads((new / "run" / "clean_run_check.json").read_text())


def test_identical_outputs_pass(tmp_path):
    make_outputs(tmp_path / "ref")
    make_outputs(tmp_path / "new", score_shift=1e-5)  # float noise within tolerance
    code, rep = run_check(tmp_path / "new", tmp_path / "ref")
    assert code == 0 and rep["ok"]
    assert rep["baseline"]["decision_flips"] == 0 and rep["metadata"]["mismatches"]["label"] == 0


def test_differences_fail(tmp_path):
    make_outputs(tmp_path / "ref")
    make_outputs(tmp_path / "new", score_shift=0.01, label_flip=True)
    code, rep = run_check(tmp_path / "new", tmp_path / "ref")
    assert code == 1 and not rep["ok"]
    assert rep["metadata"]["mismatches"]["label"] == 1 and not rep["baseline"]["ok"]
    assert rep["downloads"]["ok"]
