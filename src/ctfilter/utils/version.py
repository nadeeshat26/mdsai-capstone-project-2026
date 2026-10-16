"""Code version for run logs: git commit locally, BUNDLE_INFO.json on Colab."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def code_version(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Return ``{"git_commit", "git_dirty", "source"}`` for the running code.

    Uses ``git`` when the project is a git checkout; otherwise reads the
    ``BUNDLE_INFO.json`` written by ``scripts/make_colab_bundle.py``, looked up in ``root``
    and then the working directory (a non-editable install puts ``root`` in site-packages,
    while Colab scripts run from the unzipped bundle folder).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        return {"git_commit": commit, "git_dirty": bool(dirty), "source": "git"}
    except (OSError, subprocess.CalledProcessError):
        pass
    for info_file in (Path(root) / "BUNDLE_INFO.json", Path.cwd() / "BUNDLE_INFO.json"):
        if not info_file.exists():
            continue
        info = json.loads(info_file.read_text())
        return {
            "git_commit": info.get("git_commit"),
            "git_dirty": info.get("git_dirty"),
            "source": "bundle",
        }
    return {"git_commit": None, "git_dirty": None, "source": "unknown"}
