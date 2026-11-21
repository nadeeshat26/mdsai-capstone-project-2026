"""Error analysis of frozen models on the test splits (Step 9).

Usage (Colab, after ``evaluate_test.py score`` and ``prepare_data.py --stage restore-cache``):
    python scripts/error_analysis.py --config configs/final_colab.yaml
        [--models mobilenet_fe_static_int8_mixed resnet50_ft]

For each model (default: the deployed model and ResNet-50): outcomes at the frozen threshold,
likely causes (``analysis/errors.py``), and galleries. Writes to ``<results_dir>/test/``:
``error_causes.csv`` (counts / shares / error rates per cause), ``errors_<model>.parquet``
(per-frame outcome + causes), ``error_review_sample.csv`` (missed animals without a metadata
cause, deployed model, for manual tagging), ``blur_lapvar.parquet`` (sharpness cache); and
``<results_dir>/figures/test_errors_<model>_{missed_animal,kept_empty}.png``,
``test_error_review_sample.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from ctfilter.analysis.eda import compute_blur
from ctfilter.analysis.errors import (
    CAUSES,
    blur_thresholds,
    cause_summary,
    error_table,
    review_sample,
)
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger

log = get_logger("error_analysis")
META_COLUMNS = ["image_id", "max_bbox_frac", "img_width", "img_height", "categories"]


def sharpness(meta: pd.DataFrame, cache_dir: Path, out: Path, n_train: int, seed: int):
    """Laplacian variance of all test frames and a seeded train sample (cached in ``out``)."""
    test_ids = set(meta.loc[meta["split"].isin(["cis_test", "trans_test"]), "image_id"])
    train = meta[meta["split"] == "train"]
    train_ids = set(train.sample(min(n_train, len(train)), random_state=seed)["image_id"])
    want = meta[meta["image_id"].isin(test_ids | train_ids)]
    if out.exists():
        old = pd.read_parquet(out)
        if set(want["image_id"]) <= set(old["image_id"]):
            return old
    d = want[["image_id", "file_name", "split", "is_night", "img_width", "img_height"]].copy()
    d["blur_lapvar"] = compute_blur(d, cache_dir / "img224", 224).to_numpy()
    d.to_parquet(out, index=False)
    return d


def gallery(tab, outcome, cache_dir: Path, path: Path, title: str, n_per_row: int = 6, seed=42):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = tab[tab["outcome"] == outcome]
    groups = [c for c in (*CAUSES, "other") if (d["primary_cause"] == c).any()]
    if not groups:
        return None
    fig, axes = plt.subplots(
        len(groups), n_per_row, figsize=(2.1 * n_per_row, 2.35 * len(groups)), squeeze=False
    )
    for i, cause in enumerate(groups):
        g = d[d["primary_cause"] == cause]
        pick = g.sample(min(n_per_row, len(g)), random_state=seed)
        for j in range(n_per_row):
            ax = axes[i][j]
            ax.axis("off")
            if j >= len(pick):
                continue
            r = pick.iloc[j]
            ax.imshow(Image.open(cache_dir / "img224" / r["file_name"]).convert("RGB"))
            box = "" if pd.isna(r["max_bbox_frac"]) else f" box {100 * r['max_bbox_frac']:.1f}%"
            ax.set_title(
                f"{r['split']} cam {r['location']}\nscore {r['score']:+.2f}{box}", fontsize=7
            )
        axes[i][0].text(
            -0.08,
            0.5,
            f"{cause}\n(n={len(g)})",
            transform=axes[i][0].transAxes,
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0.06, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--small-frac", type=float, default=0.01)
    parser.add_argument("--blur-quantile", type=float, default=0.10)
    parser.add_argument("--n-train", type=int, default=3000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    results_dir, cache_dir = Path(paths["results_dir"]), Path(paths["cache_dir"])
    frozen = json.loads((results_dir / "final_config.json").read_text())
    rules, fm = frozen["rules"], frozen["models"]
    models = args.models or [rules["deployed"], "resnet50_ft"]
    test_dir, fig_dir = results_dir / "test", results_dir / "figures"
    meta = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")

    sharp = sharpness(
        meta, cache_dir, test_dir / "blur_lapvar.parquet", args.n_train, rules["seed"]
    )
    thr_blur = blur_thresholds(sharp[sharp["split"] == "train"], args.blur_quantile)
    log.info("blur thresholds (train %.0f%% quantile): %s", 100 * args.blur_quantile, thr_blur)

    summaries = []
    for m in models:
        s = pd.read_parquet(test_dir / m / "scores.parquet")
        s = s.merge(meta[META_COLUMNS], on="image_id", how="left", validate="1:1")
        s = s.merge(sharp[["image_id", "blur_lapvar"]], on="image_id", how="left")
        tab = error_table(s, fm[m]["threshold"], thr_blur, args.small_frac)
        tab.drop(columns=["categories"]).to_parquet(test_dir / f"errors_{m}.parquet", index=False)
        summaries.append(cause_summary(tab).assign(model=m))
        for outcome, what in (("missed_animal", "missed animals"), ("kept_empty", "kept empties")):
            p = gallery(
                tab,
                outcome,
                cache_dir,
                fig_dir / f"test_errors_{m}_{outcome}.png",
                f"{m}: {what} on the test splits, by likely cause (random examples)",
            )
            log.info("%s %s: %d frames -> %s", m, outcome, (tab["outcome"] == outcome).sum(), p)
        if m == rules["deployed"]:
            rs = review_sample(tab, seed=rules["seed"])
            rs.to_csv(test_dir / "error_review_sample.csv", index=False)
            rtab = tab[tab["image_id"].isin(rs["image_id"])].assign(primary_cause="other")
            gallery(
                rtab,
                "missed_animal",
                cache_dir,
                fig_dir / "test_error_review_sample.png",
                f"{m}: missed animals without a metadata cause (manual review sample)",
                n_per_row=8,
            )
    summ = pd.concat(summaries, ignore_index=True)
    front = ["model", "split", "error", "cause"]
    summ = summ[front + [c for c in summ.columns if c not in front]]
    summ.to_csv(test_dir / "error_causes.csv", index=False, float_format="%.4f")
    write_json(
        {
            "models": models,
            "small_frac": args.small_frac,
            "blur_quantile": args.blur_quantile,
            "blur_thresholds": thr_blur,
            "n_train_sharpness": int((sharp["split"] == "train").sum()),
        },
        test_dir / "error_analysis_info.json",
    )
    show = summ[summ["cause"] != "any"]
    print(
        show[["model", "split", "error", "cause", "n_errors", "share_of_errors", "base_rate"]]
        .round(3)
        .to_string(index=False)
    )
    print(f"\n-> {test_dir / 'error_causes.csv'}; galleries in {fig_dir}")


if __name__ == "__main__":
    main()
