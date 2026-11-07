"""Fit and evaluate motion / CNN + motion fusion models (Step 7).

Usage:
    python scripts/train_hybrid.py --config configs/hybrid.yaml [--n-boot 0]

For every variant (``motion_only`` once; ``<cnn>+has_motion`` and ``<cnn>+motion`` per CNN):
grouped cross-fitting on ``fit_split`` -> out-of-fold scores -> threshold at the target recall;
refit on all of ``fit_split`` -> scores for the other evaluated splits. Writes
``<results_dir>/hybrid/<run>/`` (config.json, run_info.json, metrics.csv/json,
scores.parquet, model.joblib), ``<results_dir>/hybrid/summary.csv`` and updates
``results_table.csv``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ctfilter.evaluation.breakdowns import evaluate_frame
from ctfilter.evaluation.report import update_results_table
from ctfilter.evaluation.thresholds import choose_threshold
from ctfilter.models.hybrid import (
    FEATURE_SETS,
    burst_folds,
    coefficients,
    cross_fit,
    design_matrix,
    make_model,
)
from ctfilter.utils.hardware import hardware_info
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.seed import set_seed
from ctfilter.utils.version import code_version

log = get_logger("train_hybrid")
TEST_SPLITS = {"cis_test", "trans_test"}
BASE_COLUMNS = [
    "image_id",
    "file_name",
    "split",
    "location",
    "burst_id",
    "label",
    "is_night",
    "is_lowlight",
]
MOTION_COLUMNS = ["burst_len", "has_motion", "changed_frac", "largest_blob_frac"]


def load_frames(results_dir: Path, cnn_runs: list[str], splits: set[str]) -> pd.DataFrame:
    """One row per frame: base columns, ``cnn_logit:<run>`` per CNN, motion features."""
    df = None
    for run in cnn_runs:
        s = pd.read_parquet(results_dir / run / "scores.parquet")
        s = s[s["split"].isin(splits)].rename(columns={"score": f"cnn_logit:{run}"})
        if df is None:
            df = s
        else:
            if (
                not s[BASE_COLUMNS]
                .sort_values("image_id")
                .reset_index(drop=True)
                .equals(df[BASE_COLUMNS].sort_values("image_id").reset_index(drop=True))
            ):
                raise SystemExit(f"{run}: frames differ from {cnn_runs[0]}")
            df = df.merge(s[["image_id", f"cnn_logit:{run}"]], on="image_id", validate="1:1")
    motion = pd.read_parquet(results_dir / "motion" / "motion_features.parquet")
    df = df.merge(motion[["image_id", *MOTION_COLUMNS, "error"]], on="image_id", how="left")
    bad = df["has_motion"].isna() | df["error"].notna()
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} frames without motion features (rerun compute_motion)")
    missing = splits - set(df["split"])
    if missing:
        raise SystemExit(f"no frames for {sorted(missing)}")
    return df.drop(columns="error").sort_values(["split", "image_id"]).reset_index(drop=True)


def runs(cfg) -> list[tuple[str, str, str | None]]:
    """``(run name, variant, cnn run or None)`` for every configured fusion model."""
    out = []
    for v in cfg["variants"]:
        if v not in FEATURE_SETS:
            raise SystemExit(f"unknown variant {v}; choose from {sorted(FEATURE_SETS)}")
        if "cnn_logit" in FEATURE_SETS[v]:
            out += [(f"{c}+{v}", v, c) for c in cfg["cnn_runs"]]
        else:
            out.append((v, v, None))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hybrid.yaml")
    parser.add_argument("--n-boot", type=int, default=None, help="override evaluation.n_boot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = set_seed(cfg["seed"])
    ev, mc = cfg["evaluation"], cfg["model"]
    n_boot = ev["n_boot"] if args.n_boot is None else args.n_boot
    fit_split = cfg["fit_split"]
    splits = {fit_split, *cfg["evaluate"]}
    if splits & TEST_SPLITS:
        raise SystemExit(f"test splits {sorted(splits & TEST_SPLITS)} are reserved for Step 9")
    results_dir = Path(cfg["paths"]["results_dir"])

    t0 = time.perf_counter()
    df = load_frames(results_dir, cfg["cnn_runs"], splits)
    fit = (df["split"] == fit_split).to_numpy()
    y_fit = df.loc[fit, "label"].to_numpy().astype(int)
    folds = burst_folds(y_fit, df.loc[fit, "burst_id"].to_numpy(), cfg["cv"]["n_splits"], seed)
    fold_sizes = (
        pd.DataFrame({"fold": folds, "label": y_fit})
        .groupby("fold")["label"]
        .agg(n="size", n_empty=lambda s: int((s == 0).sum()))
        .to_dict("index")
    )
    log.info("%s folds (n, n_empty): %s", fit_split, fold_sizes)

    summary = []
    for name, variant, cnn in runs(cfg):
        cols = FEATURE_SETS[variant]
        frame = df.assign(cnn_logit=df[f"cnn_logit:{cnn}"]) if cnn else df
        X = design_matrix(frame, cols, mc["eps"])
        oof = cross_fit(X[fit], y_fit, folds, mc["C"], mc["max_iter"], seed)
        threshold = choose_threshold(y_fit, oof, ev["target_recall"])
        model = make_model(mc["C"], mc["max_iter"], seed).fit(X[fit], y_fit)
        scores = df[BASE_COLUMNS + MOTION_COLUMNS].copy()
        scores["score"] = np.nan
        scores.loc[fit, "score"] = oof
        scores.loc[~fit, "score"] = model.decision_function(X[~fit])
        scores = scores[scores["split"].isin(cfg["evaluate"])].reset_index(drop=True)
        bd = evaluate_frame(
            scores, threshold, ev["target_recall"], n_boot, seed, ev.get("flash_cams", ())
        )
        coefs = coefficients(model, cols)

        out = results_dir / "hybrid" / name
        out.mkdir(parents=True, exist_ok=True)
        write_json(
            {**cfg, "run_name": name, "variant": variant, "cnn_run": cnn}, out / "config.json"
        )
        write_json(
            {
                "run_name": name,
                "seed": seed,
                "code_version": code_version(),
                "hardware": hardware_info(),
                "features": cols,
                "cnn_run": cnn,
                "threshold": threshold,
                "threshold_split": f"{fit_split} (out-of-fold)",
                "target_recall": ev["target_recall"],
                "coefficients_standardised": coefs,
                "folds": fold_sizes,
                "n_boot": n_boot,
            },
            out / "run_info.json",
        )
        bd.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
        write_json(
            {"threshold": threshold, "rows": bd.replace({np.nan: None}).to_dict("records")},
            out / "metrics.json",
        )
        scores.to_parquet(out / "scores.parquet", index=False)
        joblib.dump(model, out / "model.joblib")
        update_results_table(results_dir / "results_table.csv", name, bd, f"{fit_split} (OOF)")
        for _, r in bd[bd["group"].isin(["all", "multi_frame"])].iterrows():
            summary.append(
                {
                    "model": name,
                    **r[
                        ["split", "group", "n_empty", "recall", "empty_removed", "pr_auc_empty"]
                    ].to_dict(),
                    **{f"coef_{k}": v for k, v in coefs.items()},
                }
            )
        log.info(
            "%s: threshold %.4f, coefs %s",
            name,
            threshold,
            {k: round(v, 3) for k, v in coefs.items()},
        )

    summ = pd.DataFrame(summary)
    summ.to_csv(results_dir / "hybrid" / "summary.csv", index=False, float_format="%.4f")
    show = summ[["model", "split", "group", "recall", "empty_removed", "pr_auc_empty"]]
    print(show.round(3).to_string(index=False))
    print(
        f"\n{len(summ['model'].unique())} models in {time.perf_counter() - t0:.0f}s "
        f"-> {results_dir / 'hybrid'}"
    )


if __name__ == "__main__":
    main()
