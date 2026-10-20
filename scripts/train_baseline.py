"""Train and evaluate the HOG + logistic-regression baseline (Step 4).

Usage:
    python scripts/train_baseline.py --config configs/baseline_colab.yaml

Fits on ``splits.train``, chooses C and the 95%-recall threshold on ``splits.threshold``
(cis_val), and evaluates on ``splits.evaluate`` with that threshold fixed. Test splits are
refused: they are used once, in Step 9.

Writes ``<results_dir>/<run_name>/``: config.json, run_info.json, c_grid.csv, metrics.csv,
metrics.json, scores.parquet (per-image validation scores), model.joblib; and updates
``<results_dir>/results_table.csv``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ctfilter.evaluation.breakdowns import evaluate_frame
from ctfilter.evaluation.metrics import pr_auc_empty
from ctfilter.evaluation.report import update_results_table
from ctfilter.evaluation.thresholds import choose_threshold
from ctfilter.features.hog import cached_hog, hog_length
from ctfilter.models.baseline import score, tune_c
from ctfilter.utils.hardware import hardware_info
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.seed import set_seed
from ctfilter.utils.version import code_version

log = get_logger("train_baseline")
TEST_SPLITS = {"cis_test", "trans_test"}
SCORE_COLUMNS = [
    "image_id",
    "file_name",
    "split",
    "location",
    "burst_id",
    "label",
    "is_night",
    "is_lowlight",
    "score",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--n-boot", type=int, default=None, help="override evaluation.n_boot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = set_seed(cfg["seed"])
    paths, sp, ev = cfg["paths"], cfg["splits"], cfg["evaluation"]
    n_boot = ev["n_boot"] if args.n_boot is None else args.n_boot
    used = {sp["train"], sp["threshold"], *sp["evaluate"]}
    if used & TEST_SPLITS:
        raise SystemExit(f"test splits {sorted(used & TEST_SPLITS)} are reserved for Step 9")

    t0 = time.perf_counter()
    df = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")
    df = df[df["split"].isin(used)].reset_index(drop=True)
    hog_params = {k: v for k, v in cfg["hog"].items() if k != "workers"}
    image_dir = Path(paths["cache_dir"]) / f"img{hog_params['image_size']}"
    feat_dir = Path(paths["cache_dir"]) / "features"
    X, y = {}, {}
    for split in sorted(used):
        d = df[df["split"] == split]
        X[split] = cached_hog(
            d["file_name"].tolist(),
            image_dir,
            feat_dir / f"hog{hog_params['image_size']}_{split}.npz",
            hog_params,
            cfg["hog"].get("workers"),
        )
        y[split] = d["label"].to_numpy().astype(int)
        log.info("HOG %s: %s (%d empty)", split, X[split].shape, int((y[split] == 0).sum()))
    t_feat = time.perf_counter() - t0

    model, grid = tune_c(
        X[sp["train"]],
        y[sp["train"]],
        X[sp["threshold"]],
        y[sp["threshold"]],
        cfg["baseline"]["c_grid"],
        ev["target_recall"],
        cfg["baseline"]["max_iter"],
        seed,
    )
    best_c = float(grid.loc[grid["selected"], "C"].iloc[0])
    log.info("C grid on %s:\n%s", sp["threshold"], grid.to_string(index=False))

    s_thr = score(model, X[sp["threshold"]])
    threshold = choose_threshold(y[sp["threshold"]], s_thr, ev["target_recall"])
    log.info(
        "Threshold (logit) from %s at %.0f%% recall: %.4f",
        sp["threshold"],
        100 * ev["target_recall"],
        threshold,
    )

    scored = []
    for split in sp["evaluate"]:
        d = df[df["split"] == split].copy()
        d["score"] = score(model, X[split])
        scored.append(d[SCORE_COLUMNS])
    scores = pd.concat(scored, ignore_index=True)
    bd = evaluate_frame(
        scores, threshold, ev["target_recall"], n_boot, seed, flash_cams=ev.get("flash_cams", ())
    )

    out = Path(paths["results_dir"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(cfg, out / "config.json")
    write_json(
        {
            "run_name": cfg["run_name"],
            "seed": seed,
            "code_version": code_version(),
            "hardware": hardware_info(),
            "n_images": df["split"].value_counts().to_dict(),
            "hog_length": hog_length(hog_params),
            "best_C": best_c,
            "threshold": threshold,
            "threshold_split": sp["threshold"],
            "target_recall": ev["target_recall"],
            "n_boot": n_boot,
            "train_pr_auc_empty": pr_auc_empty(y[sp["train"]], score(model, X[sp["train"]])),
            "seconds": {"features": round(t_feat, 1), "total": round(time.perf_counter() - t0, 1)},
        },
        out / "run_info.json",
    )
    grid.to_csv(out / "c_grid.csv", index=False, float_format="%.6g")  # keeps C = 1e-05
    bd.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    write_json(
        {"threshold": threshold, "rows": bd.replace({np.nan: None}).to_dict("records")},
        out / "metrics.json",
    )
    scores.to_parquet(out / "scores.parquet", index=False)
    joblib.dump(model, out / "model.joblib")
    table = update_results_table(
        Path(paths["results_dir"]) / "results_table.csv", cfg["run_name"], bd, sp["threshold"]
    )

    cols = [
        "split",
        "group",
        "n",
        "n_empty",
        "recall",
        "empty_removed",
        "empty_removed_lo",
        "empty_removed_hi",
        "pr_auc_empty",
        "empty_removed_oracle",
    ]
    print(bd[[c for c in cols if c in bd]].round(4).to_string(index=False))
    print(f"\nbest C = {best_c}; threshold = {threshold:.4f}; results in {out}")
    print(f"results table: {len(table)} rows -> {paths['results_dir']}/results_table.csv")


if __name__ == "__main__":
    main()
