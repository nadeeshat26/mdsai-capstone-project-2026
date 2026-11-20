"""Final evaluation on the test splits, run once (Step 9).

Two phases:

``score`` (Colab, T4 runtime, after ``prepare_data.py --stage restore-cache`` and the test
motion features)::

    python scripts/evaluate_test.py score --config configs/final_colab.yaml [--models ...]

Reads ``<results_dir>/final_config.json`` (``freeze_final.py``) and refuses to run if a frozen
weights file or threshold changed. For every model (HOG, PyTorch CNNs, ONNX models, then the
fusion models, which need their CNN's test logits): re-score ``check_split`` and stop unless it
reproduces the saved validation scores, then score ``cis_test`` / ``trans_test`` and write
``<results_dir>/test/<model>/scores.parquet`` + ``run_info.json``. Write-once: a model that
already has test scores is skipped unless ``--force`` (every run is logged in
``test/runs.jsonl``).

``report`` (anywhere, reads only the saved test scores; re-runnable)::

    python scripts/evaluate_test.py report --config configs/final.yaml [--workers 8]

Frozen thresholds applied unchanged. Writes to ``<results_dir>/test/``: ``metrics.csv`` (per
model, split, subgroup and unit: ``frame``, ``frame_burst_rule`` = frames inherit the
any-frame burst decision, ``burst`` = one row per burst; burst-bootstrap CIs),
``comparisons_test.csv`` (paired, configured pairs), ``rq2_gaps.csv`` (seen vs unseen and
colour vs IR night, per model), ``criteria_test.json`` and ``summary_tables.md``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ctfilter.evaluation.breakdowns import evaluate_frame, subgroup_masks
from ctfilter.evaluation.compare import comparison_stats, paired_burst_bootstrap
from ctfilter.evaluation.final import (
    burst_max_scores,
    burst_units,
    subset_difference,
    verify_frozen,
)
from ctfilter.evaluation.metrics import pr_auc_empty, recall_at, specificity_at
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.logging import get_logger
from ctfilter.utils.version import code_version

log = get_logger("evaluate_test")
SCORE_COLUMNS = [
    "image_id",
    "file_name",
    "split",
    "location",
    "burst_id",
    "label",
    "is_night",
    "is_lowlight",
    "burst_len",
]
KIND_ORDER = {"hog": 0, "torch": 1, "onnx": 2, "hybrid": 3}


# ----------------------------------------------------------------------------- score


class Scorers:
    """Scores of one frozen model for the frames of a split (metadata order)."""

    def __init__(self, cfg: dict, frozen: dict, meta: pd.DataFrame):
        self.cfg, self.frozen, self.meta = cfg, frozen, meta
        self.paths = cfg["paths"]
        self.results_dir = Path(self.paths["results_dir"])
        self.rules = frozen["rules"]
        self._arrays: dict = {}

    def frames(self, split: str) -> pd.DataFrame:
        d = self.meta[self.meta["split"] == split].reset_index(drop=True)
        if d.empty:
            raise SystemExit(f"no frames for split {split}")
        return d

    def arrays(self, size: int, split: str) -> np.ndarray:
        from ctfilter.data.dataset import split_frames_and_arrays

        key = (size, split)
        if key not in self._arrays:
            self._arrays[key] = split_frames_and_arrays(
                self.meta, self.paths["cache_dir"], size, [split]
            )[split][1]
        return self._arrays[key]

    def make(self, name: str):
        f = self.frozen["models"][name]
        run_dir = self.results_dir / f["run"]
        run_cfg = json.loads((run_dir / "config.json").read_text())
        return getattr(self, f"_{f['kind']}")(name, f, run_dir, run_cfg)

    def _hog(self, name, f, run_dir, run_cfg):
        import joblib

        from ctfilter.features.hog import cached_hog

        model = joblib.load(run_dir / "model.joblib")
        hp = {k: v for k, v in run_cfg["hog"].items() if k != "workers"}
        cache = Path(self.paths["cache_dir"])

        def score(split: str, check: bool = False) -> np.ndarray:
            X = cached_hog(
                self.frames(split)["file_name"].tolist(),
                cache / f"img{hp['image_size']}",
                cache / "features" / f"hog{hp['image_size']}_{split}.npz",
                hp,
                run_cfg["hog"].get("workers"),
            )
            return model.decision_function(X)

        return score

    def _torch(self, name, f, run_dir, run_cfg):
        import torch

        from ctfilter.data.dataset import ImageArrayDataset, build_transforms
        from ctfilter.models.cnn import build_model
        from ctfilter.models.train import predict
        from ctfilter.utils.hardware import get_device

        device = get_device()
        model = build_model(run_cfg["model"]["arch"], pretrained=False, freeze_backbone=False)
        sd = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        model.to(device).eval()
        size = int(run_cfg["image_size"])
        workers = int(self.cfg.get("num_workers", 2))

        def score(split: str, check: bool = False) -> np.ndarray:
            fr = self.frames(split)
            ds = ImageArrayDataset(
                self.arrays(size, split), fr["label"].to_numpy(), build_transforms(False, size)
            )
            with torch.no_grad():
                return predict(model, ds, device, 256, workers)

        return score

    def _onnx(self, name, f, run_dir, run_cfg):
        from ctfilter.models.quantize import OnnxScorer

        scorer = OnnxScorer(run_dir / "model.onnx")
        size = int(run_cfg["image_size"])

        def score(split: str, check: bool = False) -> np.ndarray:
            return scorer.score(self.arrays(size, split), batch_size=64)

        return score

    def _hybrid(self, name, f, run_dir, run_cfg):
        import joblib

        from ctfilter.models.hybrid import FEATURE_SETS, design_matrix

        model = joblib.load(run_dir / "model.joblib")
        cols = FEATURE_SETS[run_cfg["variant"]]
        eps = run_cfg["model"]["eps"]
        cnn = f["cnn_run"]

        def score(split: str, check: bool = False) -> np.ndarray:
            fr = self.frames(split)[["image_id"]]
            mdir = self.rules["val_motion_dir"] if check else self.rules["motion_dir"]
            motion = pd.read_parquet(self.results_dir / mdir / "motion_features.parquet")
            fr = fr.merge(
                motion[["image_id", "has_motion", "changed_frac", "largest_blob_frac", "error"]],
                on="image_id",
                how="left",
                validate="1:1",
            )
            if fr["has_motion"].isna().any() or fr["error"].notna().any():
                raise SystemExit(f"{name}: frames of {split} without motion features ({mdir})")
            if cnn is not None:
                src = (
                    self.results_dir / self.frozen["models"][cnn]["run"] / "scores.parquet"
                    if check
                    else self.results_dir / "test" / cnn / "scores.parquet"
                )
                if not src.exists():
                    raise SystemExit(f"{name}: needs {src} (score {cnn} first)")
                logits = pd.read_parquet(src)[["image_id", "score"]]
                fr = fr.merge(
                    logits.rename(columns={"score": "cnn_logit"}),
                    on="image_id",
                    how="left",
                    validate="1:1",
                )
                if fr["cnn_logit"].isna().any():
                    raise SystemExit(f"{name}: missing {cnn} logits for {split}")
            return model.decision_function(design_matrix(fr, cols, eps))

        return score


def check_against_saved(name: str, frames: pd.DataFrame, new: np.ndarray, run_dir: Path, split):
    saved = pd.read_parquet(run_dir / "scores.parquet")
    saved = saved[saved["split"] == split][["image_id", "score"]]
    d = frames[["image_id"]].assign(new=new).merge(saved, on="image_id", how="left")
    if d["score"].isna().any():
        raise SystemExit(f"{name}: saved {split} scores do not cover all frames")
    diff = np.abs(d["new"].to_numpy() - d["score"].to_numpy())
    return {"split": split, "n": int(len(d)), "max_abs_diff": float(diff.max())}


def cmd_score(cfg: dict, args) -> None:
    from ctfilter.utils.hardware import hardware_info

    results_dir = Path(cfg["paths"]["results_dir"])
    frozen = json.loads((results_dir / "final_config.json").read_text())
    rules, fm = frozen["rules"], frozen["models"]
    names = args.models or list(fm)
    unknown = set(names) - set(fm)
    if unknown:
        raise SystemExit(f"unknown models {sorted(unknown)}")
    deps = {fm[n]["cnn_run"] for n in names if fm[n]["cnn_run"]} - set(names)
    verify_frozen(fm, results_dir, [*names, *deps])
    test_dir = results_dir / "test"
    todo, skipped = [], []
    for n in sorted(names, key=lambda n: KIND_ORDER[fm[n]["kind"]]):
        done = (test_dir / n / "scores.parquet").exists()
        (skipped if done and not args.force else todo).append(n)
    if skipped:
        log.info("already scored, skipped (write-once; --force to redo): %s", skipped)
    if not todo:
        return
    meta = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "metadata.parquet")
    sc = Scorers(cfg, frozen, meta)
    test_dir.mkdir(parents=True, exist_ok=True)
    for n in todo:
        t0 = time.perf_counter()
        f = fm[n]
        score = sc.make(n)
        chk_split = rules["check_split"]
        check = check_against_saved(
            n, sc.frames(chk_split), score(chk_split, check=True), results_dir / f["run"], chk_split
        )
        log.info("%s: check on %s %s", n, chk_split, check)
        if check["max_abs_diff"] > rules["check_tolerance"]:
            raise SystemExit(f"{n}: re-scored {chk_split} differs from the saved scores ({check})")
        parts = []
        for split in rules["test_splits"]:
            d = sc.frames(split)[SCORE_COLUMNS].copy()
            d["score"] = np.asarray(score(split), dtype=float)
            parts.append(d)
        scores = pd.concat(parts, ignore_index=True)
        if scores["score"].isna().any() or not np.isfinite(scores["score"]).all():
            raise SystemExit(f"{n}: non-finite test scores")
        out = test_dir / n
        out.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(out / "scores.parquet", index=False)
        info = {
            "model": n,
            **f,
            "check": check,
            "n_frames": scores["split"].value_counts().to_dict(),
            "code_version": code_version(),
            "hardware": hardware_info(),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        write_json(info, out / "run_info.json")
        with open(test_dir / "runs.jsonl", "a") as fh:
            entry = {
                "time": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "model": n,
                "force": bool(args.force),
                "code_version": info["code_version"],
            }
            fh.write(json.dumps(entry) + "\n")
        log.info("%s: %s scored in %.0fs", n, info["n_frames"], info["seconds"])


# ----------------------------------------------------------------------------- report


def model_metrics(name: str, scores: pd.DataFrame, rules: dict, thr: float, n_boot: int):
    tr, seed, flash = rules["target_recall"], rules["seed"], rules["flash_cams"]
    ev = partial(evaluate_frame, target_recall=tr, n_boot=n_boot, seed=seed, flash_cams=flash)
    parts = [
        ev(scores, thr).assign(unit="frame"),
        ev(scores.assign(score=burst_max_scores(scores)), thr).assign(unit="frame_burst_rule"),
        ev(burst_units(scores), thr).assign(unit="burst"),
    ]
    return pd.concat(parts, ignore_index=True).assign(model=name, threshold=thr)


def pair_rows(pair, scores: dict, thr: dict, rules: dict, n_boot: int) -> list[dict]:
    a, b = pair
    sa, sb = scores[a], scores[b]
    if not sa[["image_id", "label", "burst_id"]].equals(sb[["image_id", "label", "burst_id"]]):
        raise ValueError(f"{a} and {b}: frames differ")
    rows = []
    for split in rules["test_splits"]:
        sel = (sa["split"] == split).to_numpy()
        frame = sa[sel].reset_index(drop=True)
        masks = subgroup_masks(frame, rules["flash_cams"])
        for group in rules["groups"]:
            g = masks[group].to_numpy()
            y, bursts = frame["label"].to_numpy()[g], frame["burst_id"].to_numpy()[g]
            xa = sa.loc[sel, "score"].to_numpy()[g]
            xb = sb.loc[sel, "score"].to_numpy()[g]
            for metric, (fa, fb) in comparison_stats(thr[a], thr[b]).items():
                r = paired_burst_bootstrap(y, xa, xb, bursts, fa, fb, n_boot, rules["seed"])
                rows.append(
                    {
                        "split": split,
                        "group": group,
                        "model_a": a,
                        "model_b": b,
                        "metric": metric,
                        "n": int(len(y)),
                        "n_empty": int((y == 0).sum()),
                        **{k: r[k] for k in ("a", "b", "diff", "diff_lo", "diff_hi", "n_valid")},
                        "ci_excludes_0": bool(r["diff_lo"] > 0 or r["diff_hi"] < 0),
                    }
                )
    return rows


def gap_rows(name: str, s: pd.DataFrame, thr: float, rules: dict, n_boot: int) -> list[dict]:
    stats = {
        "recall": lambda y, x: recall_at(y, x, thr),
        "empty_removed": lambda y, x: specificity_at(y, x, thr),
        "pr_auc_empty": pr_auc_empty,
    }
    cis, trans = rules["test_splits"]
    rows = []

    def add(kind, scope, d, ma, mb, a_name, b_name):
        for metric, f in stats.items():
            r = subset_difference(
                d["label"].to_numpy(),
                d["score"].to_numpy(),
                d["burst_id"].to_numpy(),
                d["split"].to_numpy(),
                ma,
                mb,
                f,
                n_boot,
                rules["seed"],
            )
            rows.append(
                {
                    "model": name,
                    "gap": kind,
                    "scope": scope,
                    "a": a_name,
                    "b": b_name,
                    "metric": metric,
                    **{k: r[k] for k in ("diff", "diff_lo", "diff_hi", "n_valid")},
                    "value_a": r["a"],
                    "value_b": r["b"],
                    "ci_excludes_0": bool(r["diff_lo"] > 0 or r["diff_hi"] < 0),
                }
            )

    masks = subgroup_masks(s, rules["flash_cams"])
    for group in ("all", "colour", "ir_night"):
        g = masks[group].to_numpy()
        d = s[g]
        add("seen_vs_unseen", group, d, d["split"] == cis, d["split"] == trans, cis, trans)
    for split in (cis, trans):
        d = s[s["split"] == split]
        m = subgroup_masks(d, rules["flash_cams"])
        add("colour_vs_ir_night", split, d, m["colour"], m["ir_night"], "colour", "ir_night")
    return rows


def fmt_ci(r: pd.Series, col: str, pct: bool = True) -> str:
    k = 100 if pct else 1
    v, lo, hi = r.get(col), r.get(f"{col}_lo"), r.get(f"{col}_hi")
    if pd.isna(v):
        return "–"
    if pd.isna(lo):
        return f"{k * v:.1f}" if pct else f"{v:.3f}"
    return f"{k * v:.1f} [{k * lo:.1f}, {k * hi:.1f}]" if pct else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def summary_markdown(metrics, comps, gaps, criteria, rules) -> str:
    lines = ["# Step 9 test results (generated by `evaluate_test.py report`)", ""]
    for unit, title in [
        ("frame", "Frame level (frozen thresholds)"),
        ("frame_burst_rule", "Frames with the any-frame burst rule"),
        ("burst", "Burst level (one row per burst)"),
    ]:
        lines += [f"## {title}", ""]
        lines += [
            "| Model | Split | Recall % | Empty removed % | Precision | PR-AUC (empty) |",
            "|---|---|---|---|---|---|",
        ]
        d = metrics[(metrics["unit"] == unit) & (metrics["group"] == "all")]
        for _, r in d.iterrows():
            lines.append(
                f"| {r['model']} | {r['split']} | {fmt_ci(r, 'recall')} | "
                f"{fmt_ci(r, 'empty_removed')} | {r['precision']:.3f} | {r['pr_auc_empty']:.3f} |"
            )
        lines.append("")
    lines += ["## Paired comparisons (A − B, all frames)", ""]
    lines += ["| A | B | Split | Metric | A | B | Diff [95% CI] |", "|---|---|---|---|---|---|---|"]
    c = comps[comps["group"] == "all"] if len(comps) else comps
    for _, r in c.iterrows():
        star = " *" if r["ci_excludes_0"] else ""
        lines.append(
            f"| {r['model_a']} | {r['model_b']} | {r['split']} | {r['metric']} | {r['a']:.3f} | "
            f"{r['b']:.3f} | {r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]{star} |"
        )
    lines += ["", "## RQ2 gaps (A − B)", ""]
    lines += [
        "| Model | Gap | Scope | Metric | A | B | Diff [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in gaps.iterrows():
        star = " *" if r["ci_excludes_0"] else ""
        lines.append(
            f"| {r['model']} | {r['a']} − {r['b']} | {r['scope']} | {r['metric']} | "
            f"{r['value_a']:.3f} | {r['value_b']:.3f} | "
            f"{r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]{star} |"
        )
    lines += ["", "## Success criteria (deployed model)", "", "```", json.dumps(criteria, indent=2)]
    lines += ["```", "", "`*` = 95% CI excludes 0."]
    return "\n".join(lines) + "\n"


def criteria_check(frozen, metrics, comps, rules) -> dict:
    dep, crit = rules["deployed"], rules["criteria"]
    out = {"deployed": dep, "reference": crit["reference"], "splits": {}}
    fr = metrics[(metrics["model"] == dep) & (metrics["unit"] == "frame")]
    for split in rules["test_splits"]:
        r = fr[(fr["split"] == split) & (fr["group"] == "all")]
        c = comps[
            (comps["model_a"] == dep)
            & (comps["model_b"] == crit["reference"])
            & (comps["split"] == split)
            & (comps["group"] == "all")
            & (comps["metric"] == "empty_removed")
        ]
        entry = {}
        if len(r):
            entry["recall"] = float(r["recall"].iloc[0])
            entry["recall_ci"] = [float(r["recall_lo"].iloc[0]), float(r["recall_hi"].iloc[0])]
            entry["recall_ok"] = entry["recall"] >= crit["min_recall"]
            entry["empty_removed"] = float(r["empty_removed"].iloc[0])
        if len(c):
            entry["loss_pp"] = -100 * float(c["diff"].iloc[0])
            entry["loss_pp_ci"] = [
                -100 * float(c["diff_hi"].iloc[0]),
                -100 * float(c["diff_lo"].iloc[0]),
            ]
            entry["loss_ok"] = entry["loss_pp"] <= crit["max_loss_pp"]
        out["splits"][split] = entry
    out["step8_size_latency"] = frozen.get("deployed_step8_criteria")
    return out


def cmd_report(cfg: dict, args) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    frozen = json.loads((results_dir / "final_config.json").read_text())
    rules, fm = frozen["rules"], frozen["models"]
    n_boot = rules["n_boot"] if args.n_boot is None else args.n_boot
    test_dir = results_dir / "test"
    avail = [n for n in fm if (test_dir / n / "scores.parquet").exists()]
    missing = [n for n in fm if n not in avail]
    if not avail:
        raise SystemExit(f"no test scores in {test_dir}: run the score phase first")
    if missing:
        log.warning("no test scores (left out of the report): %s", missing)
    scores = {
        n: pd.read_parquet(test_dir / n / "scores.parquet")
        .sort_values(["split", "image_id"])
        .reset_index(drop=True)
        for n in avail
    }
    thr = {n: fm[n]["threshold"] for n in avail}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        mfut = {n: pool.submit(model_metrics, n, scores[n], rules, thr[n], n_boot) for n in avail}
        pairs = [tuple(p) for p in rules["pairs"] if p[0] in scores and p[1] in scores]
        pfut = [
            pool.submit(pair_rows, p, {p[0]: scores[p[0]], p[1]: scores[p[1]]}, thr, rules, n_boot)
            for p in pairs
        ]
        gfut = [
            pool.submit(gap_rows, n, scores[n], thr[n], rules, n_boot)
            for n in rules["rq2_models"]
            if n in scores
        ]
        metrics = pd.concat([mfut[n].result() for n in avail], ignore_index=True)
        comps = pd.DataFrame([r for f in pfut for r in f.result()])
        gaps = pd.DataFrame([r for f in gfut for r in f.result()])
    front = ["model", "unit", "split", "group"]
    metrics = metrics[front + [c for c in metrics.columns if c not in front]]
    metrics.to_csv(test_dir / "metrics.csv", index=False, float_format="%.4f")
    comps.to_csv(test_dir / "comparisons_test.csv", index=False, float_format="%.4f")
    gaps.to_csv(test_dir / "rq2_gaps.csv", index=False, float_format="%.4f")
    criteria = criteria_check(frozen, metrics, comps, rules) if len(comps) else {}
    write_json(criteria, test_dir / "criteria_test.json")
    (test_dir / "summary_tables.md").write_text(
        summary_markdown(metrics, comps, gaps, criteria, rules)
    )
    write_json(
        {
            "code_version": code_version(),
            "n_boot": n_boot,
            "models": avail,
            "missing": missing,
            "seconds": round(time.perf_counter() - t0, 1),
        },
        test_dir / "report_info.json",
    )
    show = metrics[(metrics["unit"] == "frame") & (metrics["group"] == "all")]
    print(show[["model", "split", "recall", "empty_removed", "pr_auc_empty"]].round(3).to_string())
    print(f"\nreport -> {test_dir} ({time.perf_counter() - t0:.0f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score the test splits (Colab; write-once)")
    s.add_argument("--config", required=True)
    s.add_argument("--models", nargs="*", help="subset of the frozen models")
    s.add_argument("--force", action="store_true", help="re-score models that have test scores")
    r = sub.add_parser("report", help="metrics / comparisons from the saved test scores")
    r.add_argument("--config", required=True)
    r.add_argument("--n-boot", type=int, default=None)
    r.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    {"score": cmd_score, "report": cmd_report}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
