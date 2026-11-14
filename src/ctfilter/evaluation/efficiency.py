"""Size, latency and throughput measurement on CPU (Step 8).

- latency: batch 1, ``warmup`` untimed runs, then ``runs`` timed runs; median and p90 (ms);
- throughput: images / s at a larger batch (median over ``runs`` batches);
- the thread count is fixed for both PyTorch and ONNX Runtime and recorded.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def time_calls(fn: Callable[[], Any], warmup: int = 20, runs: int = 300) -> np.ndarray:
    """Wall-clock seconds of ``runs`` calls of ``fn`` after ``warmup`` untimed calls."""
    for _ in range(warmup):
        fn()
    out = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        out[i] = time.perf_counter() - t0
    return out


def latency_stats(seconds: np.ndarray, batch: int = 1) -> dict[str, float]:
    """Median / p90 milliseconds per call and images per second (median call)."""
    med = float(np.median(seconds))
    return {
        "ms_median": 1000 * med,
        "ms_p90": 1000 * float(np.percentile(seconds, 90)),
        "images_per_s": batch / med if med > 0 else float("inf"),
    }


def set_torch_threads(n: int) -> None:
    import torch

    torch.set_num_threads(int(n))


def criteria_check(
    size_mb: float,
    fp32_size_mb: float,
    loss_pp: float,
    latency_ms: float,
    max_size_ratio: float = 1 / 3,
    max_loss_pp: float = 3.0,
    max_latency_ms: float = 50.0,
) -> dict[str, Any]:
    """The Step 8 success criteria for one quantised model."""
    ratio = size_mb / fp32_size_mb
    return {
        "size_ratio": ratio,
        "size_ok": bool(ratio <= max_size_ratio + 1e-9),
        "loss_pp": loss_pp,
        "loss_ok": bool(loss_pp <= max_loss_pp),
        "latency_ms": latency_ms,
        "latency_ok": bool(latency_ms < max_latency_ms),
        "all_ok": bool(
            ratio <= max_size_ratio + 1e-9
            and loss_pp <= max_loss_pp
            and latency_ms < max_latency_ms
        ),
    }
