"""Freeze the final models, thresholds and evaluation rules before the test run (Step 9).

Usage (locally, where every run folder is present; commit the output before scoring):
    python scripts/freeze_final.py --config configs/final.yaml

Writes ``<results_dir>/final_config.json``: every model's run folder, weights file + sha256,
threshold (chosen on validation), and the rules (target recall, burst rule, groups, pairs,
bootstrap settings, deployed model, Step 8 size / latency of the deployed model).
Refuses to overwrite an existing file unless ``--force`` (only before any test scoring).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from ctfilter.evaluation.final import freeze_models
from ctfilter.utils.io import load_config, write_json
from ctfilter.utils.version import code_version

RULE_KEYS = (
    "seed",
    "target_recall",
    "n_boot",
    "test_splits",
    "check_split",
    "check_tolerance",
    "burst_rule",
    "groups",
    "flash_cams",
    "motion_dir",
    "val_motion_dir",
    "deployed",
    "pairs",
    "rq2_models",
    "criteria",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    out = results_dir / "final_config.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (frozen); --force only if no test scoring happened yet")
    test_dir = results_dir / "test"
    if test_dir.exists() and any(test_dir.glob("*/scores.parquet")):
        raise SystemExit(f"{test_dir} already holds test scores: models cannot be re-frozen")
    names = set(cfg["models"])
    for a, b in cfg["pairs"]:
        if a not in names or b not in names:
            raise SystemExit(f"pair {a} - {b}: not a final model")
    if not set(cfg["rq2_models"]) <= names or cfg["deployed"] not in names:
        raise SystemExit("rq2_models / deployed must be final models")

    models = freeze_models(cfg["models"], results_dir)
    crit_path = results_dir / "quant" / "criteria.json"
    step8 = json.loads(crit_path.read_text()).get(cfg["deployed"]) if crit_path.exists() else None
    frozen = {
        "frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "code_version": code_version(),
        "rules": {k: cfg[k] for k in RULE_KEYS},
        "models": models,
        "deployed_step8_criteria": step8,
    }
    write_json(frozen, out)
    for name, m in models.items():
        print(f"{name:34s} {m['kind']:6s} thr {m['threshold']:+.4f}  {m['sha256'][:12]}")
    print(f"\n{len(models)} models frozen -> {out} (commit it before the test run)")


if __name__ == "__main__":
    main()
