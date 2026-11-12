"""ONNX export and quantisation of the CNN classifiers (Step 8).

- :func:`export_onnx`: PyTorch -> ONNX (input ``image`` float32 ``[N, 3, S, S]``, already
  normalised; output ``logit`` ``[N, 1]``; dynamic batch).
- :func:`quantize_static_int8`: ONNX Runtime static INT8 in QDQ format, calibrated on
  training images (per-channel weights, MinMax activation ranges; settings fixed in
  ``configs/quant.yaml`` before any result).
- Fallbacks in the order of the plan: :func:`quantize_dynamic_int8`, then
  :func:`convert_float16`.
- :class:`OnnxScorer`: batched ONNX Runtime inference on uint8 ``NHWC`` images with the same
  normalisation as training (:func:`normalise_batch`).
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_NAME, OUTPUT_NAME = "image", "logit"
METHODS = ("static_int8", "static_int8_mixed", "static_w8a16", "dynamic_int8", "float16")


def normalise_batch(images: np.ndarray) -> np.ndarray:
    """``(N, H, W, 3)`` uint8 -> ``(N, 3, H, W)`` float32 normalised with ImageNet statistics
    (same as ``build_transforms(train=False)``)."""
    x = np.asarray(images, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def export_onnx(model, path: str | Path, image_size: int, opset: int = 17) -> Path:
    """Export ``model`` (eval mode, CPU) to ``path`` with a dynamic batch dimension."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    kwargs: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # TorchScript exporter: Linear -> Gemm, BatchNorm folded, stable node order (the QAT
        # range mapping and the Conv/Gemm quantisation rely on it). Newer torch defaults to
        # the dynamo exporter.
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            **kwargs,
        )
    import onnx

    onnx.checker.check_model(str(path))
    ops = {n.op_type for n in onnx.load(str(path)).graph.node}
    if "BatchNormalization" in ops or (
        "Gemm" not in ops
        and isinstance(model, torch.nn.Module)
        and any(isinstance(m, torch.nn.Linear) for m in model.modules())
    ):
        raise RuntimeError(
            f"unexpected ONNX graph (ops {sorted(ops)}): BatchNorm not folded "
            "or Linear not exported as Gemm"
        )
    return path


def torch_logits(model, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Float32 logits of uint8 NHWC ``images`` with the PyTorch model on CPU."""
    import torch

    model = model.cpu().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(normalise_batch(images[i : i + batch_size]))
            out.append(model(x).squeeze(1).float().numpy())
    return np.concatenate(out) if out else np.empty(0, np.float32)


class OnnxScorer:
    """ONNX Runtime session on CPU with a fixed number of threads."""

    def __init__(self, path: str | Path, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]

    def run(self, x: np.ndarray) -> np.ndarray:
        """Logits for an already normalised ``(N, 3, H, W)`` batch."""
        if "float16" in self.input.type:
            x = x.astype(np.float16)
        z = self.session.run(None, {self.input.name: x})[0]
        return np.asarray(z, dtype=np.float32).reshape(len(x))

    def score(self, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Float32 logits of uint8 NHWC ``images``."""
        out = [
            self.run(normalise_batch(images[i : i + batch_size]))
            for i in range(0, len(images), batch_size)
        ]
        return np.concatenate(out) if out else np.empty(0, np.float32)


def _reader(images: np.ndarray, batch_size: int):
    from onnxruntime.quantization import CalibrationDataReader

    class ArrayReader(CalibrationDataReader):
        """Feeds normalised calibration batches to the ORT calibrator."""

        def __init__(self) -> None:
            self._it: Iterator[dict[str, np.ndarray]] = iter(
                {INPUT_NAME: normalise_batch(images[i : i + batch_size])}
                for i in range(0, len(images), batch_size)
            )

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._it, None)

    return ArrayReader()


def last_node(path: str | Path, op_type: str = "Gemm") -> str:
    """Name of the last ``op_type`` node in graph order (the final classifier layer)."""
    import onnx

    names = [n.name for n in onnx.load(str(path)).graph.node if n.op_type == op_type]
    if not names:
        raise ValueError(f"no {op_type} node in {path}")
    return names[-1]


def conv_gemm_nodes(path: str | Path) -> list[str]:
    """Names of the Conv / Gemm nodes in graph order."""
    import onnx

    return [n.name for n in onnx.load(str(path)).graph.node if n.op_type in ("Conv", "Gemm")]


def quantize_static_int8(
    fp32_path: str | Path,
    out_path: str | Path,
    calibration_images: np.ndarray,
    batch_size: int = 25,
    per_channel: bool = True,
    calibrate_method: str = "MinMax",
    activation_type: str = "QUInt8",
    weight_type: str = "QInt8",
    op_types: tuple[str, ...] = ("Conv", "Gemm"),
    keep_last_float: bool = True,
    overrides: dict[str, list[dict[str, Any]]] | None = None,
    preprocess: bool = True,
    reduce_range: bool = True,
) -> Path:
    """Static QDQ quantisation calibrated on uint8 NHWC ``calibration_images``.

    - ``op_types``: only these ops are quantised (inputs, weights, outputs); others run in
      float between DequantizeLinear / QuantizeLinear.
    - ``keep_last_float``: the final Gemm (single logit) stays float, so scores are not rounded
      to 256 levels right where the 95%-recall threshold is chosen.
    - ``overrides``: ORT ``TensorQuantOverrides`` (fixed scale / zero point per tensor, e.g.
      ranges learned by QAT); other tensors use the calibrated ranges.
    - ``preprocess``: ORT's recommended shape inference + graph optimisation first (off for
      QAT, whose overrides refer to the exported tensor names).
    - ``reduce_range``: 7-bit weights. Needed for correct results on x86 CPUs without VNNI
      (ORT's u8 x s8 kernels saturate in int16 with full-range int8 weights).
    """
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = Path(fp32_path)
    prep = out_path.with_name(out_path.stem + ".prep.onnx")
    if preprocess:
        quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=False)
        src = prep
    try:
        extra: dict[str, Any] = {}
        if overrides:
            extra["TensorQuantOverrides"] = overrides
        exclude = [last_node(src, "Gemm")] if keep_last_float else []
        quantize_static(
            str(src),
            str(out_path),
            _reader(calibration_images, batch_size),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=list(op_types),
            nodes_to_exclude=exclude,
            per_channel=per_channel,
            reduce_range=reduce_range,
            activation_type=getattr(QuantType, activation_type),
            weight_type=getattr(QuantType, weight_type),
            calibrate_method=getattr(CalibrationMethod, calibrate_method),
            extra_options=extra,
        )
    finally:
        prep.unlink(missing_ok=True)
    return out_path


def _uint8_qparams(rmin: float, rmax: float) -> tuple[float, int]:
    """ORT's asymmetric uint8 scale / zero point for ``[rmin, rmax]`` (0 always included);
    same formula as ``models.qat.act_qparams``."""
    lo, hi = min(float(rmin), 0.0), max(float(rmax), 0.0)
    scale = np.float32((hi - lo) / 255.0)
    if scale < np.finfo(np.float32).tiny:
        return 1.0, 0
    return float(scale), int(np.clip(np.round(-lo / scale), 0, 255))


def calibrate_percentile(
    fp32_path: str | Path,
    tensors: list[str],
    images: np.ndarray,
    percentile: float = 99.99,
    batch_size: int = 25,
    bins: int = 2048,
) -> dict[str, tuple[float, float]]:
    """Two-sided ``percentile`` range of each tensor over the calibration images (the lowest
    and highest ``(100 - percentile) / 2`` % cut, clamped to the observed min / max), like ORT's
    asymmetric percentile calibration. Two passes: min / max, then float64 histograms with fixed
    edges (ORT 1.32's own histogram calibrator fails on near-constant float32 tensors)."""
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(fp32_path))
    inputs = {i.name for i in m.graph.input}
    have = {o.name for o in m.graph.output}
    for t in tensors:
        if t not in inputs and t not in have:
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None)
            )
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]

    def batches():
        for i in range(0, len(images), batch_size):
            x = normalise_batch(images[i : i + batch_size])
            out = dict(zip(names, sess.run(None, {INPUT_NAME: x}), strict=True))
            out[INPUT_NAME] = x
            yield {t: out[t] for t in tensors}

    lo = {t: np.inf for t in tensors}
    hi = {t: -np.inf for t in tensors}
    for b in batches():
        for t, a in b.items():
            lo[t], hi[t] = min(lo[t], float(a.min())), max(hi[t], float(a.max()))
    hist = {t: np.zeros(bins, np.int64) for t in tensors}
    for b in batches():
        for t, a in b.items():
            hist[t] += np.histogram(a.astype(np.float64), bins, range=(lo[t], hi[t]))[0]
    cut = (100.0 - percentile) / 200.0
    out = {}
    for t in tensors:
        edges = np.linspace(lo[t], hi[t], bins + 1) if hi[t] > lo[t] else np.full(bins + 1, lo[t])
        cdf = np.cumsum(hist[t]) / max(1, hist[t].sum())
        r_lo = edges[np.searchsorted(cdf, cut)]
        r_hi = edges[min(bins, np.searchsorted(cdf, 1.0 - cut) + 1)]
        out[t] = (max(float(r_lo), lo[t]), min(float(r_hi), hi[t]))
    return out


def quantize_static_mixed(
    fp32_path: str | Path,
    out_path: str | Path,
    calibration_images: np.ndarray,
    float_mask: list[bool],
    percentile: float = 99.99,
    batch_size: int = 25,
    keep_last_float: bool = True,
    reduce_range: bool = True,
    **_ignored: Any,
) -> Path:
    """Mixed-precision static INT8 (``static_int8_mixed``): Conv / Gemm nodes flagged in
    ``float_mask`` (graph order, see ``models.qat.float_node_mask``) and the final Gemm stay
    float; every other Conv / Gemm gets the same QDQ scheme as the QAT export
    (``models.qat.build_qdq_model``: per-channel symmetric weights, 7-bit with
    ``reduce_range``, int32 bias, uint8 activations) with percentile-calibrated ranges.
    A node whose input is another quantised node's output reuses that tensor's parameters.
    Other ``static`` settings are ignored (fixed by this scheme)."""
    import onnx

    from ctfilter.models.qat import W_QMAX, W_QMAX_REDUCED, build_qdq_model

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g = onnx.load(str(fp32_path)).graph
    nodes = [n for n in g.node if n.op_type in ("Conv", "Gemm")]
    if len(nodes) != len(float_mask):
        raise ValueError(f"float_mask has {len(float_mask)} flags for {len(nodes)} nodes")
    keep = {n.name for n, f in zip(nodes, float_mask, strict=True) if f}
    if keep_last_float:
        keep.add(last_node(fp32_path, "Gemm"))
    quant = [n for n in nodes if n.name not in keep]
    q_outputs = {n.output[0] for n in quant}
    tensors = sorted({n.input[0] for n in quant} | q_outputs)
    ranges = calibrate_percentile(fp32_path, tensors, calibration_images, percentile, batch_size)
    qmax = W_QMAX_REDUCED if reduce_range else W_QMAX
    plan = [
        {
            "node": n.name,
            "input": None if n.input[0] in q_outputs else _uint8_qparams(*ranges[n.input[0]]),
            "output": _uint8_qparams(*ranges[n.output[0]]),
            "weight_qmax": qmax,
        }
        for n in quant
    ]
    build_qdq_model(fp32_path, out_path, plan)
    return out_path


def quantize_dynamic_int8(fp32_path: str | Path, out_path: str | Path) -> Path:
    """Dynamic INT8 of the fully connected layers (MatMul/Gemm); activations quantised at run
    time. Convolutions stay float: ONNX Runtime has no CPU kernel for dynamically quantised
    convolutions (``ConvInteger`` with int8 weights)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(fp32_path),
        str(out_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    return out_path


def convert_float16(fp32_path: str | Path, out_path: str | Path) -> Path:
    """Float16 weights and compute, float32 input/output."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True)
    onnx.save(m, str(out_path))
    return out_path


def quantize(
    method: str,
    fp32_path: Path,
    out_path: Path,
    calib: np.ndarray,
    static: dict,
    mixed: dict | None = None,
) -> Path:
    """Dispatch to one of :data:`METHODS`. ``mixed``: settings of ``static_int8_mixed``
    (``float_mask``, ``percentile``)."""
    if method == "static_int8":
        return quantize_static_int8(fp32_path, out_path, calib, **static)
    if method == "static_int8_mixed":
        if not mixed or mixed.get("float_mask") is None:
            raise ValueError("static_int8_mixed needs mixed['float_mask']")
        return quantize_static_mixed(fp32_path, out_path, calib, **{**static, **mixed})
    if method == "static_w8a16":  # int8 weights, 16-bit activations (computed in float by ORT)
        return quantize_static_int8(
            fp32_path, out_path, calib, **{**static, "activation_type": "QUInt16"}
        )
    if method == "dynamic_int8":
        return quantize_dynamic_int8(fp32_path, out_path)
    if method == "float16":
        return convert_float16(fp32_path, out_path)
    raise ValueError(f"unknown method {method}; choose from {METHODS}")


def size_mb(path: str | Path) -> float:
    """File size in MB (10^6 bytes)."""
    return Path(path).stat().st_size / 1e6


def onnx_op_counts(path: str | Path) -> dict[str, Any]:
    """Count of each op type in the graph (shows how much of the model was quantised)."""
    from collections import Counter

    import onnx

    return dict(Counter(n.op_type for n in onnx.load(str(path)).graph.node).most_common())
