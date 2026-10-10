"""Device selection and hardware/environment info for run logs."""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any


def get_device(preferred: str | None = None) -> str:
    """Return the best available torch device name: CUDA -> MPS -> CPU.

    Args:
        preferred: Optional explicit device ("cuda", "mps", "cpu"). If it is
            not available, falls back to auto-detection.
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    available = {
        "cuda": torch.cuda.is_available(),
        "mps": getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preferred and available.get(preferred, False):
        return preferred
    for name in ("cuda", "mps", "cpu"):
        if available[name]:
            return name
    return "cpu"


def cpu_model() -> str:
    """Best-effort human-readable CPU model name."""
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            )
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def in_colab() -> bool:
    """True when running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


LIBRARIES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scikit-image",
    "opencv-python-headless",
    "opencv-python",
    "Pillow",
    "matplotlib",
    "torch",
    "torchvision",
    "onnx",
    "onnxruntime",
    "PyYAML",
)


def library_versions(names: tuple[str, ...] = LIBRARIES) -> dict[str, str | None]:
    """Installed version of each distribution (None if not installed)."""
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out


def hardware_info() -> dict[str, Any]:
    """Collect hardware and library versions to store alongside every run."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "colab": in_colab(),
        "device": get_device(),
    }
    try:
        import numpy

        info["numpy"] = numpy.__version__
    except ImportError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch"] = None
    info["libraries"] = library_versions()
    return info
