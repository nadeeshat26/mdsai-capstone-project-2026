"""Compare a clean-run reproduction (Step 11) with the original outputs.

Usage (Colab, after the clean run in notebooks/colab_runner.ipynb, Section 11):
    python scripts/check_clean_run.py \
        --data /content/cleanrun/data --reference-data /content/drive/MyDrive/ctfilter/data \
        --run /content/cleanrun/results/baseline_hog \
        --reference-run /content/drive/MyDrive/ctfilter/results/baseline_hog

Checks, each reported as PASS / FAIL:
- downloads: same archive sizes and sha256 as the original manifest;
- metadata: same images, and identical split, label, burst, location and IR-night / low-light
  tags (``processed/metadata.parquet``);
- baseline: same chosen C, threshold within ``--tol``, per-image validation scores within
  ``--tol`` with no decision flips, metrics (recall, empty removed, PR-AUC) within ``--tol``.

Writes ``<run>/clean_run_check.json`` and exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

META_COLUMNS = ["split", "label", "burst_id", "location", "is_night", "is_lowlight"]
METRIC_COLUMNS = ["recall", "empty_removed", "pr_auc_empty"]


def check_downloads(data: Path, ref: Path) -> dict:
    new = json.loads((data / "downloads" / "manifest.json").read_text())
    old = json.loads((ref / "downloads" / "manifest.json").read_text())
    rows = {
        name: {
            "bytes": new.get(name, {}).get("bytes") == e.get("bytes"),
            "sha256": new.get(name, {}).get("sha256") == e.get("sha256"),
        }
        for name, e in old.items()
        if isinstance(e, dict) and "sha256" in e
    }
    return {"ok": bool(rows) and all(all(v.values()) for v in rows.values()), "archives": rows}


def check_metadata(data: Path, ref: Path) -> dict:
    new = pd.read_parquet(data / "processed" / "metadata.parquet").set_index("image_id")
    old = pd.read_parquet(ref / "processed" / "metadata.parquet").set_index("image_id")
    same_ids = set(new.index) == set(old.index)
    out: dict = {"n_new": len(new), "n_reference": len(old), "same_images": same_ids}
    if not same_ids:
        return {**out, "ok": False}
    new = new.loc[old.index]
    diffs = {
        c: int((new[c].astype(str) != old[c].astype(str)).sum()) for c in META_COLUMNS if c in old
    }
    out["mismatches"] = diffs
    out["channel_diff_max_abs"] = float((new["channel_diff"] - old["channel_diff"]).abs().max())
    out["ok"] = all(v == 0 for v in diffs.values())
    return out


def check_baseline(run: Path, ref: Path, tol: float) -> dict:
    ni = json.loads((run / "run_info.json").read_text())
    oi = json.loads((ref / "run_info.json").read_text())
    out: dict = {
        "best_c": [ni["best_C"], oi["best_C"]],
        "threshold": [ni["threshold"], oi["threshold"]],
    }
    keys = ["split", "image_id"]
    ns = pd.read_parquet(run / "scores.parquet").set_index(keys)["score"]
    os_ = pd.read_parquet(ref / "scores.parquet").set_index(keys)["score"]
    same = ns.index.sort_values().equals(os_.index.sort_values())
    out["same_scored_images"] = bool(same)
    if same:
        ns = ns.loc[os_.index]
        out["score_max_abs_diff"] = float((ns - os_).abs().max())
        flips = (ns.to_numpy() >= ni["threshold"]) != (os_.to_numpy() >= oi["threshold"])
        out["decision_flips"] = int(flips.sum())
    keys = ["split", "location_type", "group"]
    nm = pd.read_csv(run / "metrics.csv").set_index(keys)[METRIC_COLUMNS]
    om = pd.read_csv(ref / "metrics.csv").set_index(keys)[METRIC_COLUMNS]
    common = om.index.intersection(nm.index)
    dm = (nm.loc[common] - om.loc[common]).abs()
    out["metric_rows"] = int(len(common))
    out["metric_max_abs_diff"] = {c: float(dm[c].max()) for c in METRIC_COLUMNS}
    out["ok"] = bool(
        ni["best_C"] == oi["best_C"]
        and abs(ni["threshold"] - oi["threshold"]) <= tol
        and same
        and out["score_max_abs_diff"] <= tol
        and out["decision_flips"] == 0
        and len(common) == len(om)
        and all(v <= tol for v in out["metric_max_abs_diff"].values())
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data", required=True, help="clean-run data folder (downloads/, processed/)")
    p.add_argument("--reference-data", required=True)
    p.add_argument("--run", required=True, help="clean-run baseline results folder")
    p.add_argument("--reference-run", required=True)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--skip-downloads", action="store_true", help="no fresh download was made")
    a = p.parse_args()

    report: dict = {}
    if not a.skip_downloads:
        report["downloads"] = check_downloads(Path(a.data), Path(a.reference_data))
    report["metadata"] = check_metadata(Path(a.data), Path(a.reference_data))
    report["baseline"] = check_baseline(Path(a.run), Path(a.reference_run), a.tol)
    report["ok"] = all(v["ok"] for v in report.values() if isinstance(v, dict))
    Path(a.run, "clean_run_check.json").write_text(json.dumps(report, indent=2, default=str))
    for name, r in report.items():
        if isinstance(r, dict):
            print(
                f"{'PASS' if r['ok'] else 'FAIL'}  {name}: "
                f"{json.dumps({k: v for k, v in r.items() if k != 'ok'}, default=str)}"
            )
    print("CLEAN RUN:", "PASS" if report["ok"] else "FAIL")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
