"""Check ONNX Runtime INT8 correctness on this CPU (int8 kernel saturation check).

Usage:
    python scripts/diagnose_int8.py

ORT's u8 x s8 convolution kernels on x86 CPUs *without* VNNI add pairs of products in int16;
with full-range int8 weights (|w| <= 127) and uint8 activations a pair can reach 64,770 and
saturates (int16 max 32,767). 7-bit weights (|w| <= 63) cannot. This script exports a small
QAT network with both weight ranges and compares ORT's output with the PyTorch simulation:
with graph optimisations off (literal QuantizeLinear / DequantizeLinear, float convolutions)
and on (fused QLinearConv int8 kernels). A gap only in the fused case = kernel saturation.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from ctfilter.models.qat import W_QMAX, W_QMAX_REDUCED, export_qat_int8, prepare_qat
from ctfilter.models.quantize import normalise_batch, torch_logits


def cpu_flags() -> dict[str, bool]:
    try:
        flags = Path("/proc/cpuinfo").read_text().split("flags")[1].split("\n")[0].split()
    except (OSError, IndexError):
        flags = []
    return {f: f in flags for f in ("avx2", "avx512bw", "avx512_vnni", "avx_vnni", "amx_int8")}


def small_net() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.Hardswish(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
    ).eval()


def main() -> None:
    import platform

    print("onnxruntime", ort.__version__, "| torch", torch.__version__, "|", platform.processor())
    print("cpu flags:", cpu_flags())
    imgs = np.random.default_rng(0).integers(0, 255, (24, 64, 64, 3)).astype(np.uint8)
    x = normalise_batch(imgs)
    with tempfile.TemporaryDirectory() as d:
        for qmax in (W_QMAX, W_QMAX_REDUCED):
            q = prepare_qat(small_net(), freeze_after=3, weight_qmax=qmax)
            q.train()
            for i in range(3):
                q(torch.from_numpy(x[i * 8 : (i + 1) * 8]))
            q.eval()
            path = Path(d) / f"q{qmax}.onnx"
            export_qat_int8(q, path, 64)
            sim = torch_logits(q, imgs)
            for level in ("ORT_DISABLE_ALL", "ORT_ENABLE_ALL"):
                so = ort.SessionOptions()
                so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
                s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
                z = s.run(None, {"image": x})[0].ravel()
                print(
                    f"weights |w|<={qmax:3d}  {level:16s} ORT vs simulation: "
                    f"corr {np.corrcoef(z, sim)[0, 1]:.5f}  max|diff| {np.abs(z - sim).max():.4f}"
                )


if __name__ == "__main__":
    main()
