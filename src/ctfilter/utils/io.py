"""Config loading and small file helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. A top-level ``base:`` key (path relative to this file, or a list
    of paths) names parent configs that are loaded first and deep-merged underneath, in
    order (later bases win, the file itself wins over all bases)."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must be a YAML mapping, got {type(cfg).__name__}")
    base = cfg.pop("base", None)
    if base:
        merged: dict[str, Any] = {}
        for b in [base] if isinstance(base, str) else base:
            merged = deep_merge(merged, load_config(path.parent / b))
        cfg = deep_merge(merged, cfg)
    return cfg


def write_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as pretty JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
