"""Paired burst-bootstrap comparison of models on validation scores.

Usage:
    python scripts/compare_models.py --config configs/compare.yaml

For every pair (``pairs: [[A, B], ...]`` in the config, default: each later model A against
every earlier model B in ``models``) and every split / group, reports
recall and empty removed at each model's own ``cis_val`` threshold and PR-AUC (empty
positive), with a 95% CI of the difference A - B from the same burst resamples.
Writes ``<results_dir>/<output>.csv`` and ``<output>.json`` (``output`` default
``comparisons``). Model names are paths under ``results_dir`` (e.g. ``hybrid/motion_only``).
The ``multi_frame`` group uses ``burst_len`` from ``metadata.parquet``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.evaluation.breakdowns import subgroup_masks
from ctfilter.evaluation.compare import comparison_stats, paired_burst_bootstrap
from ctfilter.evaluation.thresholds import choose_threshold
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.version import code_version

log = get_logger("compare_models")
TEST_SPLITS = {"cis_test", "trans_test"}
KEY = ["image_id", "split", "burst_id", "label", "is_night", "location"]


def load_scores(results_dir: Path, model: str, splits: set[str]) -> pd.DataFrame:
    """``scores.parquet`` of one run restricted to ``splits`` (sorted by split, image_id)."""
    df = pd.read_parquet(results_dir / model / "scores.parquet")
    df = df[df["split"].isin(splits)]
    missing = splits - set(df["split"])
    if missing:
        raise SystemExit(f"{model}: no scores for {sorted(missing)}")
    if df["image_id"].duplicated().any():
        raise SystemExit(f"{model}: duplicate image_id in scores")
    return df.sort_values(["split", "image_id"]).reset_index(drop=True)


def model_threshold(results_dir: Path, model: str, df: pd.DataFrame, split: str, tr: float):
    """Recompute the threshold on ``split`` and check it equals the one the run reported."""
    d = df[df["split"] == split]
    t = choose_threshold(d["label"], d["score"], tr)
    reported = json.loads((results_dir / model / "metrics.json").read_text())["threshold"]
    if not np.isclose(t, reported, rtol=0, atol=1e-6):
        raise SystemExit(f"{model}: threshold {t} differs from reported {reported}")
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-boot", type=int, default=None, help="override evaluation.n_boot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    ev = cfg["evaluation"]
    n_boot = ev["n_boot"] if args.n_boot is None else args.n_boot
    splits = {cfg["threshold_split"], *cfg["evaluate"]}
    if splits & TEST_SPLITS:
        raise SystemExit(f"test splits {sorted(splits & TEST_SPLITS)} are reserved for Step 9")

    if "pairs" in cfg:
        pairs = [tuple(p) for p in cfg["pairs"]]
        models = list(dict.fromkeys(m for p in pairs for m in p))
    else:
        models = list(cfg["models"])
        pairs = [(a, b) for b, a in itertools.combinations(models, 2)]
    out_name = cfg.get("output", "comparisons")

    scores, thresholds = {}, {}
    for m in models:
        scores[m] = load_scores(results_dir, m, splits)
        thresholds[m] = model_threshold(
            results_dir, m, scores[m], cfg["threshold_split"], ev["target_recall"]
        )
        log.info("%s: threshold %.4f", m, thresholds[m])
    ref = scores[models[0]]
    for m, df in scores.items():
        if not df[KEY].equals(ref[KEY]):
            raise SystemExit(f"{m}: frames/labels/bursts differ from {models[0]}")
    if "multi_frame" in cfg["groups"]:
        meta = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "metadata.parquet")
        ref = ref.drop(columns="burst_len", errors="ignore").merge(
            meta[["image_id", "burst_len"]], on="image_id", how="left", validate="1:1"
        )

    rows = []
    for split in cfg["evaluate"]:
        sel = (ref["split"] == split).to_numpy()
        frame = ref[sel].reset_index(drop=True)
        masks = subgroup_masks(frame)
        for group in cfg["groups"]:
            g = masks[group].to_numpy()
            d = frame[g]
            y, bursts = d["label"].to_numpy(), d["burst_id"].to_numpy()
            for a, b in pairs:
                sa = scores[a].loc[sel, "score"].to_numpy()[g]
                sb = scores[b].loc[sel, "score"].to_numpy()[g]
                stats = comparison_stats(thresholds[a], thresholds[b])
                for metric, (fa, fb) in stats.items():
                    r = paired_burst_bootstrap(
                        y, sa, sb, bursts, fa, fb, n_boot=n_boot, seed=cfg["seed"]
                    )
                    rows.append(
                        {
                            "split": split,
                            "group": group,
                            "model_a": a,
                            "model_b": b,
                            "metric": metric,
                            "n": len(y),
                            "n_empty": int((y == 0).sum()),
                            **{k: r[k] for k in ("a", "b", "diff", "diff_lo", "diff_hi")},
                            "n_valid": r["n_valid"],
                            "ci_excludes_0": bool(r["diff_lo"] > 0 or r["diff_hi"] < 0),
                        }
                    )
        log.info("%s done", split)

    out = pd.DataFrame(rows)
    out.to_csv(results_dir / f"{out_name}.csv", index=False, float_format="%.4f")
    write_json(
        {
            "config": cfg,
            "code_version": code_version(),
            "thresholds": thresholds,
            "n_boot": n_boot,
        },
        results_dir / f"{out_name}.json",
    )
    show = out[out["metric"] == "empty_removed"]
    print(show.drop(columns=["metric", "n", "n_valid"]).round(3).to_string(index=False))
    print(f"\n{len(out)} rows -> {results_dir / f'{out_name}.csv'}")


if __name__ == "__main__":
    main()
