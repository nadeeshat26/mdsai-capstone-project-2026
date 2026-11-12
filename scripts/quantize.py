"""Post-training quantisation (PTQ) of the trained CNNs with ONNX Runtime (Step 8).

Usage (Colab, after ``prepare_data.py --stage restore-cache``; a CPU runtime is enough):
    python scripts/quantize.py --config configs/quant_colab.yaml [--n-boot 1000]

For every run in ``ptq.runs``: export the float model to ONNX (dead channels zeroed, see
``models.qat.zero_dead_channels``), check it against PyTorch, then build every listed variant
(``static_int8``, ``static_int8_mixed``, ``static_w8a16``, ``dynamic_int8``, ``float16``), score
``cis_val`` / ``trans_val`` and write ``<results_dir>/quant/<run>_<variant>/`` (model.onnx + the
standard run files). ``<run>_onnx_fp32`` is the float reference. A variant that fails is
recorded, not fatal. ``static_int8_mixed`` keeps the layers under ``float_modules`` in float and
uses the ``ptq.mixed`` calibration. ``--variants`` limits which variants are (re)built.
For ``ptq.sensitivity_runs``: a label-free per-block sensitivity table on train images
(``<run>_sensitivity.csv``, agreement with the float model when one block / all blocks after a
float prefix are INT8).
Updates ``<results_dir>/quant/ptq_summary.csv`` (rows of re-built models are replaced).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ctfilter.data.dataset import load_images, split_frames_and_arrays, train_subsets
from ctfilter.evaluation.metrics import empty_removed_at_recall
from ctfilter.evaluation.runs import save_scored_run
from ctfilter.models.cnn import build_model
from ctfilter.models.qat import float_node_mask, layer_call_order, zero_dead_channels
from ctfilter.models.quantize import (
    OnnxScorer,
    export_onnx,
    onnx_op_counts,
    quantize,
    quantize_static_mixed,
    size_mb,
    torch_logits,
)
from ctfilter.utils.hardware import hardware_info
from ctfilter.utils.io import load_config
from ctfilter.utils.logging import get_logger
from ctfilter.utils.seed import set_seed
from ctfilter.utils.version import code_version

log = get_logger("quantize")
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
]


def load_run_model(results_dir: Path, run: str) -> tuple[torch.nn.Module, dict, dict]:
    """Trained float model of a Step 5 run, its config.json and run_info.json."""
    d = results_dir / run
    cfg = json.loads((d / "config.json").read_text())
    info = json.loads((d / "run_info.json").read_text())
    model = build_model(cfg["model"]["arch"], pretrained=False, freeze_backbone=False)
    sd = torch.load(d / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    return model.eval(), cfg, info


def agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    return {"corr": float(np.corrcoef(a, b)[0, 1]), "max_abs_diff": float(np.abs(a - b).max())}


def block_of(layer: str) -> str:
    """Top-level block of a layer name (``features.3.block.0.0`` -> ``features.3``)."""
    parts = layer.split(".")
    return ".".join(parts[:2]) if parts[0] == "features" else parts[0]


def sensitivity(model, fp32, size, calib, fidel, f_fid, percentile, batch_size) -> pd.DataFrame:
    """Label-free per-block PTQ sensitivity on train images: agreement with the float model
    when (a) only one block is INT8 (``single``) and (b) blocks up to and including it are
    float, the rest INT8 (``float_prefix``), with the ``static_int8_mixed`` scheme."""
    layers = layer_call_order(model, size)
    blocks = list(dict.fromkeys(block_of(n) for n in layers))
    tmp = Path(fp32).with_name("sensitivity_tmp.onnx")
    rows = []
    try:
        for i, b in enumerate(blocks):
            for mode, mask in [
                ("single", [block_of(n) != b for n in layers]),
                ("float_prefix", [blocks.index(block_of(n)) <= i for n in layers]),
            ]:
                if all(mask):
                    continue
                quantize_static_mixed(fp32, tmp, calib, mask, percentile, batch_size)
                rows.append(
                    {
                        "block": b,
                        "mode": mode,
                        "n_int8_layers": len(mask) - sum(mask),
                        "size_ratio": size_mb(tmp) / size_mb(fp32),
                        **agreement(OnnxScorer(tmp).score(fidel), f_fid),
                    }
                )
    finally:
        tmp.unlink(missing_ok=True)
    return pd.DataFrame(rows)


def score_splits(scorer, data, splits) -> pd.DataFrame:
    parts = []
    for split in splits:
        frames, arr = data[split]
        d = frames[SCORE_COLUMNS].copy()
        d["score"] = scorer(arr)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--runs", nargs="*", help="subset of ptq.runs")
    parser.add_argument("--variants", nargs="*", help="subset of each run's variants")
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = set_seed(cfg["seed"])
    paths, ev, cal = cfg["paths"], cfg["evaluation"], cfg["calibration"]
    n_boot = ev["n_boot"] if args.n_boot is None else args.n_boot
    splits = list(dict.fromkeys([cfg["threshold_split"], *cfg["evaluate"]]))
    if set(splits) & TEST_SPLITS:
        raise SystemExit("test splits are reserved for Step 9")
    size = int(cfg["image_size"])
    results_dir = Path(paths["results_dir"])
    qdir = results_dir / "quant"
    table = results_dir / "results_table.csv"

    meta = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")
    train = meta[meta["split"] == "train"].reset_index(drop=True)
    i_cal, i_fid = train_subsets(train, cal["n_images"], cal["n_fidelity"], seed)
    img_dir = Path(paths["cache_dir"]) / f"img{size}"
    calib = load_images(train["file_name"].iloc[i_cal].tolist(), img_dir, size)
    fidel = load_images(train["file_name"].iloc[i_fid].tolist(), img_dir, size)
    qdir.mkdir(parents=True, exist_ok=True)
    train.iloc[i_cal][["image_id", "label"]].to_csv(qdir / "calibration_images.csv", index=False)
    train.iloc[i_fid][["image_id", "label"]].to_csv(qdir / "fidelity_images.csv", index=False)
    data = split_frames_and_arrays(meta, paths["cache_dir"], size, splits)
    log.info(
        "calibration %s, fidelity %s, %s",
        calib.shape,
        fidel.shape,
        {s: d[1].shape for s, d in data.items()},
    )

    runs = {k: v for k, v in cfg["ptq"]["runs"].items() if not args.runs or k in args.runs}
    summary = []
    for run, methods in runs.items():
        model, run_cfg, run_info = load_run_model(results_dir, run)
        clean = copy.deepcopy(model)
        n_dead = zero_dead_channels(clean)
        ref_dir = qdir / f"{run}_onnx_fp32"
        fp32 = export_onnx(clean, ref_dir / "model.onnx", size, cfg["opset"])
        t_fid = torch_logits(model, fidel)
        f_fid = OnnxScorer(fp32).score(fidel)
        export_check = agreement(f_fid, t_fid)
        log.info("%s: %d dead channels zeroed; ONNX fp32 vs PyTorch %s", run, n_dead, export_check)
        if export_check["max_abs_diff"] > 1e-3:
            raise SystemExit(f"{run}: ONNX export differs from PyTorch ({export_check})")
        if run in cfg["ptq"].get("sensitivity_runs", []) and not args.skip_sensitivity:
            sens = sensitivity(
                clean,
                fp32,
                size,
                calib[: cfg["ptq"].get("sensitivity_images", 100)],
                fidel,
                f_fid,
                cfg["ptq"].get("mixed", {}).get("percentile", 99.99),
                cal["batch_size"],
            )
            sens.to_csv(qdir / f"{run}_sensitivity.csv", index=False, float_format="%.4f")
            log.info("%s sensitivity (train fidelity images):\n%s", run, sens.round(4).to_string())
        base_cfg = {**run_cfg, "onnx": True, "source_run": run}
        mixed = {
            **cfg["ptq"].get("mixed", {}),
            "float_mask": float_node_mask(clean, size, cfg.get("float_modules", [])),
        }
        fp32_primary = None
        methods = [m for m in methods if not args.variants or m in args.variants]
        for variant, path in [("onnx_fp32", fp32)] + [(m, None) for m in methods]:
            name = f"{run}_{variant}"
            out = qdir / name
            t0 = time.perf_counter()
            row = {"model": name, "run": run, "variant": variant}
            try:
                if path is None:
                    path = quantize(
                        variant,
                        fp32,
                        out / "model.onnx",
                        calib,
                        {**cfg["static"], "batch_size": cal["batch_size"]},
                        mixed,
                    )
                scorer = OnnxScorer(path)
                fid = agreement(scorer.score(fidel), f_fid)
                scores = score_splits(scorer.score, data, splits)
                info = {
                    "run_name": name,
                    "source_run": run,
                    "variant": variant,
                    "seed": seed,
                    "code_version": code_version(),
                    "hardware": hardware_info(),
                    "size_mb": size_mb(path),
                    "fp32_size_mb": size_mb(fp32),
                    "dead_channels_zeroed": n_dead,
                    "export_check_vs_pytorch": export_check,
                    "fidelity_vs_onnx_fp32_train": fid,
                    "op_counts": onnx_op_counts(path),
                    "settings": (
                        {
                            **cfg["static"],
                            **{k: v for k, v in mixed.items() if k != "float_mask"},
                            "float_modules": cfg.get("float_modules", []),
                            "n_float_nodes": int(sum(mixed["float_mask"])),
                        }
                        if variant == "static_int8_mixed"
                        else cfg["static"]
                        if variant.startswith("static")
                        else {}
                    ),
                    "seconds": round(time.perf_counter() - t0, 1),
                }
                thr, bd = save_scored_run(
                    out,
                    scores,
                    {**base_cfg, "variant": variant},
                    info,
                    ev,
                    cfg["threshold_split"],
                    n_boot,
                    seed,
                    table,
                    name,
                    source_threshold=run_info["threshold"],
                )
                cis = scores[scores["split"] == cfg["threshold_split"]]
                primary = empty_removed_at_recall(cis["label"], cis["score"], ev["target_recall"])
                if variant == "onnx_fp32":
                    fp32_primary = primary
                row.update(
                    size_mb=info["size_mb"],
                    size_ratio=info["size_mb"] / info["fp32_size_mb"],
                    fidelity_corr=fid["corr"],
                    primary_cis_val=primary,
                    loss_pp=100 * (fp32_primary - primary) if fp32_primary is not None else None,
                    trans_val_recall=float(
                        bd.query("split == 'trans_val' and group == 'all'")["recall"].iloc[0]
                    ),
                    trans_val_empty_removed=float(
                        bd.query("split == 'trans_val' and group == 'all'")["empty_removed"].iloc[0]
                    ),
                    threshold=thr,
                    error=None,
                )
            except Exception as e:  # noqa: BLE001 - recorded; the next variant still runs
                log.error("%s failed:\n%s", name, traceback.format_exc())
                row["error"] = f"{type(e).__name__}: {e}"
            summary.append(row)
            log.info("%s: %s", name, {k: v for k, v in row.items() if k not in ("model", "run")})

    summ = pd.DataFrame(summary)
    path = qdir / "ptq_summary.csv"
    if path.exists():  # keep rows of models not rebuilt in this call
        old = pd.read_csv(path)
        summ = pd.concat([old[~old["model"].isin(summ["model"])], summ], ignore_index=True)
        summ = summ.sort_values(["run", "model"], kind="stable").reset_index(drop=True)
    summ.to_csv(path, index=False, float_format="%.4f")
    cols = [
        "model",
        "size_mb",
        "size_ratio",
        "fidelity_corr",
        "primary_cis_val",
        "loss_pp",
        "trans_val_recall",
        "trans_val_empty_removed",
        "error",
    ]
    print(summ.reindex(columns=cols).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
