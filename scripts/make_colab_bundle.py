"""Build a zip of the code for Google Colab (no git clone needed on Colab).

Usage:
    python scripts/make_colab_bundle.py            # -> dist/ctfilter_colab_bundle.zip

Upload the zip to ``MyDrive/ctfilter/`` and run ``notebooks/colab_runner.ipynb``.
The bundle contains BUNDLE_INFO.json with the git commit it was built from, so every
Colab run can be traced back to the exact code version.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["src", "scripts", "configs", "tests", "notebooks"]
INCLUDE_FILES = ["pyproject.toml", "requirements.txt", "requirements-colab.txt", "README.md"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def bundle_info() -> dict:
    """Code-version metadata stored inside the bundle."""
    return {
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain", "--", *INCLUDE_DIRS, *INCLUDE_FILES)),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def build(out: Path) -> Path:
    """Write the bundle zip to ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    info = bundle_info()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in INCLUDE_DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and not EXCLUDE_PARTS.intersection(p.parts) and p.suffix != ".pyc":
                    z.write(p, p.relative_to(ROOT))
        for f in INCLUDE_FILES:
            z.write(ROOT / f, f)
        z.writestr("BUNDLE_INFO.json", json.dumps(info, indent=2))
    print(f"Wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")
    print(json.dumps(info, indent=2))
    if info["git_dirty"]:
        print("NOTE: uncommitted changes are included; commit first for a traceable run.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "dist" / "ctfilter_colab_bundle.zip"))
    build(Path(parser.parse_args().out))


if __name__ == "__main__":
    main()
