"""CPU size / latency / throughput of every model, and the Step 8 criteria (laptop).

Usage:
    python scripts/benchmark.py --config configs/benchmark.yaml [--runs 300]

Models: PyTorch float runs (``torch_runs``), HOG + logistic regression, every ONNX model under
``<results_dir>/<quant_dir>/*/model.onnx``, and the motion features. For each thread count:
model-only latency at batch 1 (median / p90 of ``runs`` after ``warmup``), end-to-end latency
(JPEG decode + letterbox + model, real sample images) and throughput at ``throughput_batch``.
Writes ``<results_dir>/efficiency.csv``, ``efficiency.json`` (hardware),
``<results_dir>/quant/criteria.json`` and ``figures/efficiency_tradeoff.png``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.data.cache import model_input
from ctfilter.evaluation.efficiency import (
    criteria_check,
    latency_stats,
    set_torch_threads,
    time_calls,
)
from ctfilter.models.quantize import OnnxScorer, normalise_batch, size_mb
from ctfilter.utils.hardware import hardware_info
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger

log = get_logger("benchmark")
FAMILY_COLOURS = {  # fixed categorical order (validated palette, light mode)
    "mobilenet_fe": "#257de0",
    "mobilenet_ft": "#f47230",
    "resnet50_ft": "#00b894",
    "baseline_hog": "#f2a600",
}
MARKERS = {"float32": "o", "int8": "s", "other": "^"}


def sample_images(sample_dir: Path, n: int = 32) -> list[Path]:
    files = sorted(p for p in Path(sample_dir).glob("*.jpg"))[:n]
    if not files:
        raise SystemExit(f"no sample JPEGs in {sample_dir} (unzip sample.zip there)")
    return files


def bench(predict_one, predict_batch, e2e_one, cfg, runs: int) -> dict[str, float]:
    lat = latency_stats(time_calls(predict_one, cfg["warmup"], runs))
    e2e = latency_stats(time_calls(e2e_one, 5, max(30, runs // 5)))
    thr = latency_stats(
        time_calls(predict_batch, 2, cfg["throughput_runs"]), cfg["throughput_batch"]
    )
    return {
        "ms_median": lat["ms_median"],
        "ms_p90": lat["ms_p90"],
        "e2e_ms_median": e2e["ms_median"],
        "throughput_img_s": thr["images_per_s"],
    }


def torch_entry(results_dir: Path, run: str):
    import torch

    from ctfilter.models.cnn import build_model

    c = json.loads((results_dir / run / "config.json").read_text())
    m = build_model(c["model"]["arch"], pretrained=False)
    w = results_dir / run / "checkpoints" / "best.pt"
    m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    m.eval()

    def run_fn(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return m(torch.from_numpy(x)).numpy()

    return run_fn, size_mb(w)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--runs", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    runs = args.runs or cfg["runs"]
    results_dir = Path(cfg["paths"]["results_dir"])
    size = int(cfg["image_size"])
    files = sample_images(Path(cfg["sample_dir"]))
    imgs = np.stack([model_input(f, size, (224, 96), 95) for f in files])
    x1, xb = (
        normalise_batch(imgs[:1]),
        normalise_batch(np.resize(imgs, (cfg["throughput_batch"], *imgs.shape[1:]))),
    )
    cyc = itertools.cycle(files)

    entries = []  # (name, family, precision, kind, size, factory(threads) -> run_fn)
    for run in cfg["torch_runs"]:
        if (results_dir / run / "checkpoints" / "best.pt").exists():
            _, s = torch_entry(results_dir, run)
            entries.append(
                (
                    f"{run} (PyTorch fp32)",
                    run,
                    "float32",
                    "torch",
                    s,
                    lambda t, r=run: torch_entry(results_dir, r)[0],
                )
            )
    for p in sorted((results_dir / cfg["quant_dir"]).glob("*/model.onnx")):
        info = json.loads((p.parent / "run_info.json").read_text())
        variant = info.get("variant", "")
        prec = "int8" if "int8" in variant else ("float32" if variant == "onnx_fp32" else "other")
        entries.append(
            (
                p.parent.name,
                info.get("source_run", ""),
                prec,
                "onnx",
                size_mb(p),
                lambda t, path=p: OnnxScorer(path, threads=t).run,
            )
        )

    rows = []
    for threads in cfg["threads"]:
        set_torch_threads(threads)
        for name, family, prec, kind, s, factory in entries:
            fn = factory(threads)

            def e2e(fn=fn):
                return fn(normalise_batch(model_input(next(cyc), size, (224, 96), 95)[None]))

            r = bench(lambda fn=fn: fn(x1), lambda fn=fn: fn(xb), e2e, cfg, runs)
            rows.append(
                {
                    "model": name,
                    "family": family,
                    "precision": prec,
                    "kind": kind,
                    "threads": threads,
                    "size_mb": s,
                    **r,
                }
            )
            log.info(
                "%s @%d threads: %.2f ms (e2e %.2f), %.0f img/s",
                name,
                threads,
                r["ms_median"],
                r["e2e_ms_median"],
                r["throughput_img_s"],
            )
        rows += hog_rows(results_dir, cfg, files, threads, runs)
        rows += motion_rows(imgs, cfg, threads, runs)

    eff = pd.DataFrame(rows)
    table = pd.read_csv(results_dir / "results_table.csv")
    acc = table.pivot_table(index="model", columns="split", values=["empty_removed", "recall"])
    acc.columns = [f"{m}_{s}" for m, s in acc.columns]
    eff["acc_key"] = eff["model"].str.replace(r" \(PyTorch fp32\)", "", regex=True)
    eff = eff.merge(acc, left_on="acc_key", right_index=True, how="left").drop(columns="acc_key")
    eff.to_csv(results_dir / "efficiency.csv", index=False, float_format="%.4f")
    write_json({"hardware": hardware_info(), "config": cfg}, results_dir / "efficiency.json")
    crit = criteria(eff, table, results_dir, cfg)
    write_json(crit, results_dir / "quant" / "criteria.json")
    plot(eff, cfg, results_dir / "figures" / "efficiency_tradeoff.png")
    show = [
        "model",
        "threads",
        "size_mb",
        "ms_median",
        "e2e_ms_median",
        "throughput_img_s",
        "empty_removed_cis_val",
    ]
    print(eff.reindex(columns=show).round(3).to_string(index=False))
    print(json.dumps({k: v.get("all_ok") for k, v in crit.items()}, indent=1))


def hog_rows(results_dir: Path, cfg, files, threads: int, runs: int) -> list[dict]:
    import cv2
    import joblib

    from ctfilter.features.hog import hog_features

    run = cfg.get("hog_run")
    if not run or not (results_dir / run / "model.joblib").exists():
        return []
    model = joblib.load(results_dir / run / "model.joblib")
    hp = {
        k: v
        for k, v in json.loads((results_dir / run / "config.json").read_text())["hog"].items()
        if k != "workers"
    }
    s96 = int(hp["image_size"])
    grey = cv2.cvtColor(model_input(files[0], s96, (224, 96), 95), cv2.COLOR_RGB2GRAY)
    cyc = itertools.cycle(files)

    def one(g=grey):
        return model.decision_function(hog_features(g, hp)[None])

    def batch():
        return model.decision_function(
            np.stack([hog_features(grey, hp) for _ in range(cfg["throughput_batch"])])
        )

    def e2e():
        g = cv2.cvtColor(model_input(next(cyc), s96, (224, 96), 95), cv2.COLOR_RGB2GRAY)
        return one(g)

    import threadpoolctl

    with threadpoolctl.threadpool_limits(threads):
        r = bench(one, batch, e2e, cfg, runs)
    return [
        {
            "model": run,
            "family": run,
            "precision": "float32",
            "kind": "sklearn",
            "threads": threads,
            "size_mb": size_mb(results_dir / run / "model.joblib"),
            **r,
        }
    ]


def motion_rows(imgs: np.ndarray, cfg, threads: int, runs: int) -> list[dict]:
    """Motion features per frame (one 3-frame burst / 3); needs the motion config defaults."""
    import cv2

    from ctfilter.features.motion import MotionParams, burst_features

    mcfg = load_config("configs/motion.yaml")["motion"]
    p = MotionParams.from_dict(mcfg)
    box = (0, 0, imgs.shape[2], imgs.shape[1])
    cv2.setNumThreads(threads)
    t = time_calls(lambda: burst_features(list(imgs[:3]), box, p), 5, max(30, runs // 5))
    ms = 1000 * float(np.median(t)) / 3
    return [
        {
            "model": "motion features (per frame)",
            "family": "motion",
            "precision": "float32",
            "kind": "opencv",
            "threads": threads,
            "size_mb": 0.0,
            "ms_median": ms,
            "ms_p90": 1000 * float(np.percentile(t, 90)) / 3,
            "e2e_ms_median": np.nan,
            "throughput_img_s": 1000 / ms,
        }
    ]


def criteria(eff: pd.DataFrame, table: pd.DataFrame, results_dir: Path, cfg) -> dict:
    """Success criteria for every quantised model at ``criteria.threads``."""
    c = cfg["criteria"]
    e = eff[(eff["threads"] == c["threads"]) & (eff["kind"] == "onnx")]
    primary = table[table["split"] == "cis_val"].set_index("model")["empty_removed"]
    out = {}
    for _, r in e.iterrows():
        if r["precision"] == "float32" and r["model"].endswith("onnx_fp32"):
            continue
        src = r["family"]
        fp32 = e[e["model"] == f"{src}_onnx_fp32"]
        if fp32.empty or src not in primary or r["model"] not in primary:
            continue
        loss = 100 * (primary[src] - primary[r["model"]])
        out[r["model"]] = {
            **criteria_check(
                r["size_mb"],
                float(fp32["size_mb"].iloc[0]),
                loss,
                r["ms_median"],
                c["max_size_ratio"],
                c["max_loss_pp"],
                c["max_latency_ms"],
            ),
            "reference": f"{src} (PyTorch fp32 primary metric; ONNX fp32 size)",
            "e2e_ms_median": r["e2e_ms_median"],
            "threads": c["threads"],
        }
    return out


def plot(eff: pd.DataFrame, cfg, path: Path) -> None:
    """Empty removed (cis_val) vs model-only latency at the criteria thread count."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = eff[(eff["threads"] == cfg["criteria"]["threads"]) & eff["empty_removed_cis_val"].notna()]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    labels = cfg.get("plot_labels", {})
    for _, r in d.iterrows():
        colour = FAMILY_COLOURS.get(r["family"], "#6a6a6a")
        ax.scatter(
            r["ms_median"],
            r["empty_removed_cis_val"],
            s=30 + 6 * r["size_mb"] ** 0.9,
            c=colour,
            marker=MARKERS[r["precision"]],
            edgecolors="white",
            linewidths=2,
            zorder=3,
        )
        label = labels.get(r["model"])
        if label:  # selective labels (config ``plot_labels``); all numbers in efficiency.csv
            text, dx, dy = label
            ax.annotate(
                text,
                (r["ms_median"], r["empty_removed_cis_val"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8,
                color="#3a3a3a",
                va="center",
            )
    ax.axvline(cfg["criteria"]["max_latency_ms"], color="#9c9c9c", lw=1, ls="--", zorder=1)
    ax.text(
        cfg["criteria"]["max_latency_ms"],
        ax.get_ylim()[0],
        " 50 ms target",
        fontsize=8,
        color="#6a6a6a",
        va="bottom",
    )
    ax.set_xscale("log")
    ax.set_xlabel(f"Latency per image, batch 1, {cfg['criteria']['threads']} thread (ms, log)")
    ax.set_ylabel("Empty removed at 95% recall (cis_val)")
    ax.grid(True, color="#ececec", lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=f, markersize=8)
        for f, c in FAMILY_COLOURS.items()
        if f in set(d["family"])
    ]
    handles += [
        plt.Line2D([], [], marker=m, ls="", color="#6a6a6a", label=p, markersize=8)
        for p, m in MARKERS.items()
        if p in set(d["precision"])
    ]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="lower right")
    ax.set_title(
        "Accuracy vs CPU latency (marker area ~ file size; unlabelled: see efficiency.csv)",
        fontsize=10,
        loc="left",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
