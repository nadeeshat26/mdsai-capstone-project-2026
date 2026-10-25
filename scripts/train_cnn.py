"""Train and evaluate one CNN transfer-learning run (Step 5).

Usage (Colab, T4 GPU):
    python scripts/train_cnn.py --config configs/mobilenet_fe_colab.yaml
    python scripts/train_cnn.py --config configs/mobilenet_ft_colab.yaml
    python scripts/train_cnn.py --config configs/resnet50_colab.yaml

Fits on ``splits.train``, early-stops on validation PR-AUC (empty positive) of
``splits.threshold`` (cis_val), chooses the 95%-recall threshold there, and evaluates on
``splits.evaluate`` with that threshold fixed. Test splits are refused (Step 9 only).
Re-running the same command resumes from the last finished epoch.

Writes ``<results_dir>/<run_name>/``: config.json, run_info.json, history.csv, metrics.csv,
metrics.json, scores.parquet, checkpoints/{last,best}.pt; ``<results_dir>/figures/
cnn_<run_name>_history.png``; and updates ``<results_dir>/results_table.csv``.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.data.dataset import ImageArrayDataset, build_transforms, cached_array
from ctfilter.evaluation.breakdowns import evaluate_frame
from ctfilter.evaluation.report import update_results_table
from ctfilter.evaluation.thresholds import choose_threshold
from ctfilter.models.cnn import build_model, count_parameters
from ctfilter.models.train import TrainConfig, fit, predict
from ctfilter.utils.hardware import get_device, hardware_info
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.seed import set_seed
from ctfilter.utils.version import code_version

log = get_logger("train_cnn")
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
TRAIN_KEYS = {f.name for f in dataclasses.fields(TrainConfig)} - {
    "seed",
    "target_recall",
    "freeze_backbone",
}


def train_config(cfg: dict) -> TrainConfig:
    """TrainConfig from ``cfg['train']`` (unknown keys are an error, to catch typos)."""
    t = dict(cfg["train"])
    t.pop("device", None)
    unknown = set(t) - TRAIN_KEYS
    if unknown:
        raise SystemExit(f"unknown train settings: {sorted(unknown)}")
    return TrainConfig(
        **t,
        seed=cfg["seed"],
        target_recall=cfg["evaluation"]["target_recall"],
        freeze_backbone=bool(cfg["model"]["freeze_backbone"]),
    )


def save_history_plot(history: pd.DataFrame, path: Path, title: str) -> None:
    """Loss curves and validation metrics per epoch; best epoch marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.plot(history["epoch"], history["train_loss"], color="#2a78d6", lw=2, label="train")
    a.plot(history["epoch"], history["val_loss"], color="#eb6834", lw=2, label="val (cis_val)")
    a.set_xlabel("epoch")
    a.set_ylabel("weighted BCE")
    a.legend(frameon=False)
    b.plot(
        history["epoch"], history["val_pr_auc_empty"], color="#2a78d6", lw=2, label="PR-AUC (empty)"
    )
    b.plot(
        history["epoch"],
        history["val_empty_removed_at_recall"],
        color="#1baf7a",
        lw=2,
        label="empty removed @95% recall",
    )
    best = history.loc[history["val_pr_auc_empty"].idxmax(), "epoch"]
    for ax in (a, b):
        ax.axvline(best, color="#52514e", lw=1, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e4e3df", lw=0.6)
    b.set_xlabel("epoch")
    b.legend(frameon=False)
    fig.suptitle(f"{title} (best epoch {best})", fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-boot", type=int, default=None, help="override evaluation.n_boot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = set_seed(cfg["seed"])
    paths, sp, ev, mc = cfg["paths"], cfg["splits"], cfg["evaluation"], cfg["model"]
    n_boot = ev["n_boot"] if args.n_boot is None else args.n_boot
    used = {sp["train"], sp["threshold"], *sp["evaluate"]}
    if used & TEST_SPLITS:
        raise SystemExit(f"test splits {sorted(used & TEST_SPLITS)} are reserved for Step 9")
    tc = train_config(cfg)
    device = get_device(cfg["train"].get("device"))
    log.info("Run %s on %s: %s", cfg["run_name"], device, tc)

    t0 = time.perf_counter()
    df = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")
    df = df[df["split"].isin(used)].reset_index(drop=True)
    size = int(cfg["image_size"])
    image_dir = Path(paths["cache_dir"]) / f"img{size}"
    arrays, frames = {}, {}
    for split in sorted(used):
        d = df[df["split"] == split].reset_index(drop=True)
        arrays[split] = cached_array(
            d["file_name"].tolist(),
            image_dir,
            size,
            Path(paths["cache_dir"]) / "arrays" / f"img{size}_{split}.npy",
        )
        frames[split] = d
        log.info("Images %s: %s (%d empty)", split, arrays[split].shape, int((d.label == 0).sum()))
    t_data = time.perf_counter() - t0

    def dataset(split: str, train: bool) -> ImageArrayDataset:
        tf = build_transforms(train, size, cfg.get("augment"))
        return ImageArrayDataset(arrays[split], frames[split]["label"].to_numpy(), tf)

    model = build_model(mc["arch"], bool(mc.get("pretrained", True)), tc.freeze_backbone)
    params = count_parameters(model)
    log.info("Model %s: %s", mc["arch"], params)
    out = Path(paths["results_dir"]) / cfg["run_name"]
    run_key = {
        "run_name": cfg["run_name"],
        "model": mc,
        "image_size": size,
        "augment": cfg.get("augment"),
        "train_split": sp["train"],
        "val_split": sp["threshold"],
    }
    history, summary = fit(
        model,
        dataset(sp["train"], True),
        dataset(sp["threshold"], False),
        tc,
        out / "checkpoints",
        device,
        run_key=run_key,
        log=log.info,
    )
    t_train = time.perf_counter() - t0 - t_data

    scored = []
    for split in sp["evaluate"]:
        d = frames[split].copy()
        d["score"] = predict(
            model, dataset(split, False), device, tc.eval_batch_size, tc.num_workers
        )
        scored.append(d[SCORE_COLUMNS])
    scores = pd.concat(scored, ignore_index=True)
    thr = scores[scores["split"] == sp["threshold"]]
    threshold = choose_threshold(thr["label"], thr["score"], ev["target_recall"])
    log.info("Threshold (logit) from %s: %.4f", sp["threshold"], threshold)
    bd = evaluate_frame(
        scores, threshold, ev["target_recall"], n_boot, seed, flash_cams=ev.get("flash_cams", ())
    )

    write_json(cfg, out / "config.json")
    write_json(
        {
            "run_name": cfg["run_name"],
            "seed": seed,
            "code_version": code_version(),
            "hardware": hardware_info(),
            "device": device,
            "n_images": df["split"].value_counts().to_dict(),
            "parameters": params,
            "train_config": dataclasses.asdict(tc),
            **summary,
            "threshold": threshold,
            "threshold_split": sp["threshold"],
            "n_boot": n_boot,
            "seconds": {
                "data": round(t_data, 1),
                "train_this_session": round(t_train, 1),
                "total_this_session": round(time.perf_counter() - t0, 1),
                "train_epochs_logged": round(float(history["seconds"].sum()), 1),
            },
        },
        out / "run_info.json",
    )
    history.to_csv(out / "history.csv", index=False, float_format="%.6g")
    bd.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    write_json(
        {"threshold": threshold, "rows": bd.replace({np.nan: None}).to_dict("records")},
        out / "metrics.json",
    )
    scores.to_parquet(out / "scores.parquet", index=False)
    save_history_plot(
        history,
        Path(paths["results_dir"]) / "figures" / f"cnn_{cfg['run_name']}_history.png",
        cfg["run_name"],
    )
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
    print(history.round(4).to_string(index=False))
    print()
    print(bd[[c for c in cols if c in bd]].round(4).to_string(index=False))
    print(
        f"\nbest epoch = {summary['best_epoch']} of {summary['epochs_run']}; "
        f"threshold = {threshold:.4f}; results in {out}"
    )
    print(
        table[["model", "split", "recall", "empty_removed", "pr_auc_empty"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
