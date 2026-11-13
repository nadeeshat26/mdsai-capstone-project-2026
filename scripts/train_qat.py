"""Quantisation-aware training of the MobileNets and ONNX Runtime INT8 export (Step 8).

Usage (Colab, T4 GPU runtime, after ``prepare_data.py --stage restore-cache``):
    python scripts/train_qat.py --config configs/quant_colab.yaml [--runs mobilenet_fe]
        [--variants qat2]

For every run in ``qat.runs`` and every variant in ``qat.run_variants`` (settings in
``qat.variants``): start from the Step 5 ``best.pt``, fold BatchNorm, wrap every Conv / Linear
(except the final layer and the variant's ``float_modules``) with fake quantisation that
simulates ORT's static INT8 scheme (``models/qat.py``), and fine-tune all layers with the Step 5
loss, augmentation and early stopping on ``cis_val`` PR-AUC (empty). Activation ranges are
observed (EMA) for ``freeze_ranges_after_epochs``, then frozen or, with ``learn_ranges``,
learned. Checkpoints every epoch to ``<results_dir>/qat/<run>_<variant>/checkpoints``
(re-running resumes). Then:

- ``<results_dir>/qat/<run>_<variant>/``: the simulated (fake-quant PyTorch) model's scores and
  metrics (model ``<run>_<variant>_sim``);
- ``<results_dir>/quant/<run>_<variant>_int8/``: the deployable ORT INT8 model (``model.onnx``)
  built with the learned activation parameters, scored and evaluated like every other run, plus
  its agreement with the simulated model on held-out train images.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.data.dataset import (
    ImageArrayDataset,
    build_transforms,
    split_frames_and_arrays,
    train_subsets,
)
from ctfilter.evaluation.runs import save_scored_run
from ctfilter.models.cnn import count_parameters
from ctfilter.models.qat import W_QMAX, W_QMAX_REDUCED, export_qat_int8, prepare_qat
from ctfilter.models.quantize import OnnxScorer, onnx_op_counts, size_mb, torch_logits
from ctfilter.models.train import TrainConfig, fit, predict
from ctfilter.utils.hardware import get_device, hardware_info
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.seed import set_seed
from ctfilter.utils.version import code_version

log = get_logger("train_qat")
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
ROOT = Path(__file__).resolve().parent


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runs", nargs="*", help="subset of qat.runs")
    parser.add_argument("--variants", nargs="*", help="variants to run (default qat.run_variants)")
    parser.add_argument("--n-boot", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = set_seed(cfg["seed"])
    paths, ev, cal, qc = cfg["paths"], cfg["evaluation"], cfg["calibration"], cfg["qat"]
    n_boot = ev["n_boot"] if args.n_boot is None else args.n_boot
    splits = list(dict.fromkeys([cfg["threshold_split"], *cfg["evaluate"]]))
    if set(splits) & TEST_SPLITS:
        raise SystemExit("test splits are reserved for Step 9")
    size = int(cfg["image_size"])
    results_dir = Path(paths["results_dir"])
    table = results_dir / "results_table.csv"
    device = get_device()
    quantize_script = _load_script("quantize")  # reuse load_run_model / agreement / score_splits

    meta = pd.read_parquet(Path(paths["processed_dir"]) / "metadata.parquet")
    data = split_frames_and_arrays(meta, paths["cache_dir"], size, ["train", *splits])
    train_frames, train_arr = data["train"]
    i_cal, i_fid = train_subsets(train_frames, cal["n_images"], cal["n_fidelity"], seed)
    calib, fidel = np.asarray(train_arr[i_cal]), np.asarray(train_arr[i_fid])

    def dataset(split: str, train: bool) -> ImageArrayDataset:
        frames, arr = data[split]
        return ImageArrayDataset(
            arr, frames["label"].to_numpy(), build_transforms(train, size, cfg.get("augment"))
        )

    tc = TrainConfig(
        **{k: v for k, v in qc["train"].items() if k in TrainConfig.__dataclass_fields__},
        seed=seed,
        target_recall=ev["target_recall"],
        freeze_backbone=False,
    )
    steps_per_epoch = math.ceil(len(train_frames) / tc.batch_size)
    runs = [r for r in qc["runs"] if not args.runs or r in args.runs]
    variants = args.variants or qc["run_variants"]
    unknown = set(variants) - set(qc["variants"])
    if unknown:
        raise SystemExit(f"unknown QAT variants {sorted(unknown)}; see qat.variants")
    ctx = {
        "cfg": cfg,
        "qc": qc,
        "tc": tc,
        "seed": seed,
        "size": size,
        "device": device,
        "results_dir": results_dir,
        "table": table,
        "data": data,
        "splits": splits,
        "ev": ev,
        "n_boot": n_boot,
        "calib": calib,
        "fidel": fidel,
        "dataset": dataset,
        "quantize_script": quantize_script,
        "steps_per_epoch": steps_per_epoch,
    }
    for run in runs:
        for variant in variants:
            run_variant(run, variant, qc["variants"][variant], ctx)


def run_variant(run: str, variant: str, vc: dict, ctx: dict) -> None:
    """QAT of one Step 5 run with one variant's settings, then simulated + ORT INT8 results."""
    cfg, tc, seed, size, device = ctx["cfg"], ctx["tc"], ctx["seed"], ctx["size"], ctx["device"]
    results_dir, table, data, splits = ctx["results_dir"], ctx["table"], ctx["data"], ctx["splits"]
    ev, n_boot, calib, fidel = ctx["ev"], ctx["n_boot"], ctx["calib"], ctx["fidel"]
    dataset, quantize_script = ctx["dataset"], ctx["quantize_script"]
    t0 = time.perf_counter()
    freeze_after = int(vc["freeze_ranges_after_epochs"]) * ctx["steps_per_epoch"]
    model, run_cfg, run_info = quantize_script.load_run_model(results_dir, run)
    qat_model = prepare_qat(
        model,
        freeze_after=freeze_after,
        momentum=vc["ema_momentum"],
        weight_qmax=W_QMAX_REDUCED if cfg["static"].get("reduce_range", True) else W_QMAX,
        float_modules=vc.get("float_modules", []),
        learn_ranges=vc.get("learn_ranges", False),
    )
    tag = f"{run}_{variant}"
    out = results_dir / "qat" / tag
    qc = {**{k: v for k, v in ctx["qc"].items() if k != "variants"}, "variant": variant, **vc}
    run_key = {
        "run": run,
        "qat": qc,
        "image_size": size,
        "augment": cfg.get("augment"),
        "source_threshold": run_info["threshold"],
    }
    log.info(
        "QAT %s (%s) on %s: %s; %s; ranges observed for %d steps",
        run,
        variant,
        device,
        tc,
        vc,
        freeze_after,
    )
    history, summary = fit(
        qat_model,
        dataset("train", True),
        dataset(cfg["threshold_split"], False),
        tc,
        out / "checkpoints",
        device,
        run_key=run_key,
        log=log.info,
        range_lr=vc.get("range_lr"),
    )
    history.to_csv(out / "history.csv", index=False, float_format="%.6g")
    try:
        plot = _load_script("train_cnn").save_history_plot
        plot(history, results_dir / "figures" / f"{variant}_{run}_history.png", f"{variant}_{run}")
    except Exception as e:  # noqa: BLE001 - the figure is optional
        log.warning("history plot failed: %s", e)
    # 1) simulated INT8 (PyTorch fake quantisation)
    sim = []
    for split in splits:
        frames, _ = data[split]
        d = frames[SCORE_COLUMNS].copy()
        d["score"] = predict(
            qat_model, dataset(split, False), device, tc.eval_batch_size, tc.num_workers
        )
        sim.append(d)
    sim_scores = pd.concat(sim, ignore_index=True)
    base_info = {
        "source_run": run,
        "seed": seed,
        "code_version": code_version(),
        "hardware": hardware_info(),
        "device": device,
        "qat": qc,
        "train_config": dataclasses.asdict(tc),
        "parameters": count_parameters(qat_model),
        **summary,
    }
    save_scored_run(
        out,
        sim_scores,
        {**run_cfg, "qat": qc, "simulated": True},
        {**base_info, "run_name": f"{tag}_sim"},
        ev,
        cfg["threshold_split"],
        n_boot,
        seed,
        table,
        f"{tag}_sim",
        source_threshold=run_info["threshold"],
    )

    # 2) deployable ORT INT8 with the learned ranges
    qat_model.cpu().eval()
    name = f"{tag}_int8"
    qdir = results_dir / "quant" / name
    export = export_qat_int8(qat_model, qdir / "model.onnx", size, calib, cfg["opset"])
    scorer = OnnxScorer(qdir / "model.onnx")
    fid_sim = quantize_script.agreement(scorer.score(fidel), torch_logits(qat_model, fidel))
    fp32_ref = results_dir / "quant" / f"{run}_onnx_fp32" / "model.onnx"
    fid_fp32 = (
        quantize_script.agreement(scorer.score(fidel), OnnxScorer(fp32_ref).score(fidel))
        if fp32_ref.exists()
        else None
    )
    scores = quantize_script.score_splits(scorer.score, data, splits)
    info = {
        **base_info,
        "run_name": name,
        "variant": f"{variant}_int8",
        "size_mb": size_mb(qdir / "model.onnx"),
        "qat_float_size_mb": size_mb(export["fp32_path"]),
        "export": export,
        "fidelity_vs_simulated_train": fid_sim,
        "fidelity_vs_original_fp32_train": fid_fp32,
        "op_counts": onnx_op_counts(qdir / "model.onnx"),
        "settings": cfg["static"],
        "seconds_total": round(time.perf_counter() - t0, 1),
    }
    thr, bd = save_scored_run(
        qdir,
        scores,
        {**run_cfg, "onnx": True, "source_run": run, "variant": f"{variant}_int8"},
        info,
        ev,
        cfg["threshold_split"],
        n_boot,
        seed,
        table,
        name,
        source_threshold=run_info["threshold"],
    )
    write_json(fid_sim, out / "fidelity_ort_vs_simulated.json")
    show = bd[bd["group"] == "all"][["split", "recall", "empty_removed", "pr_auc_empty"]]
    log.info(
        "%s: threshold %.4f, size %.2f MB, ORT vs simulated %s\n%s",
        name,
        thr,
        info["size_mb"],
        fid_sim,
        show.round(4).to_string(index=False),
    )
    qat_model.to(device)


if __name__ == "__main__":
    main()
