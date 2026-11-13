"""Quantisation-aware training (QAT) that simulates ONNX Runtime's static INT8 QDQ scheme.

Post-training INT8 collapses for MobileNetV3 on this task (early activations have outliers up
to ~±70 while hard-swish only bends in [-3, 3]; see docs/decisions.md). QAT fine-tunes the
network with the quantisation error in the forward pass so the weights adapt to it.

The simulation matches what :func:`ctfilter.models.quantize.quantize_static_int8` produces with
``op_types_to_quantize=["Conv", "Gemm"]`` and the final linear layer kept in float:

- BatchNorm is folded into the preceding convolution (ONNX export folds it as well);
- weights: per-output-channel symmetric, ``scale = max|w| / qmax`` with ``qmax = 63`` by default
  (7-bit: on x86 CPUs without VNNI, ORT's u8 x s8 kernels add pairs of products in int16, which
  saturates for |w| up to 127; ``qmax = 127`` is exact only on VNNI CPUs);
- activations: per-tensor asymmetric uint8 at the input and output of every Conv / Linear,
  ``scale = (max(rmax, 0) - min(rmin, 0)) / 255``; ranges are an exponential moving average of
  the batch min / max during training, frozen after ``freeze_after`` updates;
- a conv whose input is directly the (already quantised) output of another conv does not
  quantise it again -- in the ONNX graph it is the same tensor with one scale.

QAT v2 options (``prepare_qat``):

- ``float_modules``: layers under these module names stay float (mixed precision; e.g. the
  MobileNetV3 stem, whose output range ~±67 leaves hard-swish's [-3, 3] bend ~11 levels);
- ``learn_ranges``: after the EMA observation phase, each activation's scale is learned (LSQ:
  ``log scale`` is a parameter, the zero point stays fixed at its observed value, gradients
  through a straight-through rounding) instead of frozen.

Only core PyTorch ops are used (``torch.fake_quantize_per_*_affine``, straight-through
gradient), not the deprecated ``torch.ao.quantization`` workflow. After training,
:func:`export_qat_int8` writes a QDQ graph with exactly the simulated weights, biases and
activation parameters (:func:`build_qdq_model`).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

A_QMIN, A_QMAX = 0, 255  # uint8 activations
W_QMAX = 127  # symmetric int8 weights in [-127, 127] (default)
W_QMAX_REDUCED = 63  # 7-bit weights: u8 x s8 pair sums fit int16 (x86 without VNNI)
TINY = float(np.finfo(np.float32).tiny)


def act_qparams(rmin: torch.Tensor, rmax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ORT's uint8 asymmetric parameters for the range ``[rmin, rmax]`` (0 always included)."""
    lo, hi = torch.clamp(rmin, max=0.0), torch.clamp(rmax, min=0.0)
    scale = (hi - lo) / (A_QMAX - A_QMIN)
    scale = torch.where(scale < TINY, torch.ones_like(scale), scale)
    zp = torch.clamp(torch.round(A_QMIN - lo / scale), A_QMIN, A_QMAX)
    return scale.float().reshape(()), zp.to(torch.int32).reshape(())


def weight_qparams(w: torch.Tensor, qmax: int = W_QMAX) -> torch.Tensor:
    """Per-output-channel symmetric int8 scales (``max|w| / 127``; 1.0 for all-zero channels)."""
    absmax = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1)
    scale = absmax / qmax
    return torch.where(scale < TINY, torch.ones_like(scale), scale).float()


def fake_quant_weight(w: torch.Tensor, qmax: int = W_QMAX) -> torch.Tensor:
    scale = weight_qparams(w, qmax)
    zp = torch.zeros(w.shape[0], dtype=torch.int32, device=w.device)
    return torch.fake_quantize_per_channel_affine(w, scale, zp, 0, -qmax, qmax)


def fake_quant_bias(
    b: torch.Tensor, in_fq: ActFakeQuant, w: torch.Tensor, qmax: int = W_QMAX
) -> torch.Tensor:
    """int32 bias at scale ``input_scale x weight_scale`` (as stored in the INT8 graph); the
    rounding is applied with a straight-through gradient."""
    s_in, _ = in_fq.scale_zp()
    scale = (s_in.detach() * weight_qparams(w, qmax)).to(b.dtype)
    q = torch.clamp(torch.round(b / scale), -(2**31 - 1), 2**31 - 1) * scale
    return b + (q - b).detach()


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round half to even (like ORT's QuantizeLinear) with an identity gradient."""
    return x + (torch.round(x) - x).detach()


class ActFakeQuant(nn.Module):
    """Per-tensor uint8 fake quantisation with EMA range tracking (training mode only).

    With ``learn=True`` the scale becomes a learned parameter once the EMA phase ends
    (``freeze_after`` updates): ``log_scale`` starts at the observed range's scale, the zero
    point is fixed there (LSQ with a fixed offset). ``log_scale`` carries the attribute
    ``_qat_range = True`` so the optimiser can give it its own learning rate.
    """

    def __init__(self, momentum: float = 0.01, freeze_after: int = -1, learn: bool = False):
        super().__init__()
        self.momentum = momentum
        self.learn = bool(learn)
        self.register_buffer("rmin", torch.tensor(0.0))
        self.register_buffer("rmax", torch.tensor(0.0))
        self.register_buffer("n_updates", torch.tensor(0, dtype=torch.long))
        self.register_buffer("freeze_after", torch.tensor(int(freeze_after), dtype=torch.long))
        if self.learn:
            if int(freeze_after) < 1:
                raise ValueError("learn=True needs an EMA phase (freeze_after >= 1)")
            self.log_scale = nn.Parameter(torch.tensor(0.0))
            self.log_scale._qat_range = True
            self.register_buffer("zp", torch.tensor(0, dtype=torch.long))
            self.register_buffer("learning", torch.tensor(False))

    @property
    def frozen(self) -> bool:
        fa = int(self.freeze_after)
        return 0 <= fa <= int(self.n_updates)

    @property
    def is_learning(self) -> bool:
        return self.learn and bool(self.learning)

    def scale_zp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current ``(scale, zero_point)`` (learned or from the observed range)."""
        if self.is_learning:
            return torch.exp(self.log_scale), self.zp.to(torch.int32)
        return act_qparams(self.rmin, self.rmax)

    def _start_learning(self) -> None:
        with torch.no_grad():
            scale, zp = act_qparams(self.rmin, self.rmax)
            self.log_scale.copy_(torch.log(scale))
            self.zp.copy_(zp.long())
            self.learning.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.learn and self.frozen and not bool(self.learning):
            self._start_learning()
        if self.is_learning:
            scale = torch.exp(self.log_scale)
            zp = self.zp.to(x.dtype)
            q = torch.clamp(_round_ste(x / scale) + zp, A_QMIN, A_QMAX)
            return (q - zp) * scale
        if self.training and not self.frozen:
            with torch.no_grad():
                lo, hi = x.detach().amin(), x.detach().amax()
                if int(self.n_updates) == 0:
                    self.rmin.copy_(lo)
                    self.rmax.copy_(hi)
                else:
                    self.rmin.lerp_(lo, self.momentum)
                    self.rmax.lerp_(hi, self.momentum)
                self.n_updates += 1
        if int(self.n_updates) == 0:  # never observed: cannot quantise yet
            return x
        scale, zp = act_qparams(self.rmin, self.rmax)
        return torch.fake_quantize_per_tensor_affine(x, scale, zp, A_QMIN, A_QMAX)

    def qparams(self) -> tuple[float, int]:
        scale, zp = self.scale_zp()
        return float(scale.detach()), int(zp)


class QuantWrap(nn.Module):
    """A Conv2d / Linear with fake-quantised input, weights and output."""

    def __init__(
        self,
        layer: nn.Module,
        momentum: float = 0.01,
        freeze_after: int = -1,
        weight_qmax: int = W_QMAX,
        learn_ranges: bool = False,
    ):
        super().__init__()
        if not isinstance(layer, nn.Conv2d | nn.Linear):
            raise TypeError(f"QuantWrap supports Conv2d / Linear, got {type(layer).__name__}")
        self.layer = layer
        self.in_fq = ActFakeQuant(momentum, freeze_after, learn_ranges)
        self.out_fq = ActFakeQuant(momentum, freeze_after, learn_ranges)
        self.weight_qmax = int(weight_qmax)
        self._trace: list | None = None  # set by trace_order()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tag = getattr(x, "_qat_producer", None)
        # an in-place op (e.g. the residual ``result += input``) bumps the version: then the
        # tensor is the output of that op, a different ONNX tensor that needs its own range
        producer = tag[0] if tag is not None and tag[1] == x._version else None
        if producer is None:
            x = self.in_fq(x)
            in_fq = self.in_fq
        else:
            in_fq = producer.out_fq
        w = fake_quant_weight(self.layer.weight, self.weight_qmax)
        b = self.layer.bias
        if b is not None and int(in_fq.n_updates) > 0:
            b = fake_quant_bias(b, in_fq, self.layer.weight, self.weight_qmax)
        if isinstance(self.layer, nn.Conv2d):
            c = self.layer
            y = F.conv2d(x, w, b, c.stride, c.padding, c.dilation, c.groups)
        else:
            y = F.linear(x, w, b)
        y = self.out_fq(y)
        y._qat_producer = (self, y._version)  # same unmodified object = same ONNX tensor
        if self._trace is not None:
            self._trace.append((self, producer))
        return y


def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Fold every ``Conv2d -> BatchNorm2d`` pair inside ``nn.Sequential`` containers (eval
    statistics) and replace the BatchNorm with ``Identity``. Returns ``model`` (modified)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    was_training = model.training
    model.eval()
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        keys = list(seq._modules)
        for a, b in zip(keys, keys[1:], strict=False):
            conv, bn = seq._modules[a], seq._modules[b]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                seq._modules[a] = fuse_conv_bn_eval(conv, bn)
                seq._modules[b] = nn.Identity()
    if any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
        raise ValueError("BatchNorm2d left after folding (not preceded by a Conv2d)")
    model.train(was_training)
    return model


def last_linear_name(model: nn.Module) -> str:
    """Qualified name of the final Linear layer (kept in float)."""
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not names:
        raise ValueError("model has no Linear layer")
    return names[-1]


def in_modules(name: str, prefixes) -> bool:
    """``name`` is one of ``prefixes`` or inside one of them (``features.1`` covers
    ``features.1.block.0.0``)."""
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def prepare_qat(
    model: nn.Module,
    freeze_after: int = -1,
    momentum: float = 0.01,
    weight_qmax: int = W_QMAX_REDUCED,
    float_modules: tuple[str, ...] | list[str] = (),
    learn_ranges: bool = False,
) -> nn.Module:
    """Copy of ``model`` with BatchNorm folded and every Conv2d / Linear except the final
    Linear and those under ``float_modules`` wrapped in :class:`QuantWrap`. All parameters are
    trainable. ``learn_ranges``: learned activation scales after ``freeze_after`` updates."""
    m = fold_batchnorm(copy.deepcopy(model))
    keep_float = last_linear_name(m)
    names = [n for n, x in m.named_modules() if isinstance(x, nn.Conv2d | nn.Linear)]
    for p in float_modules:
        if not any(in_modules(n, [p]) for n in names):
            raise ValueError(f"float module {p!r} contains no Conv2d / Linear")
    for name, mod in list(m.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if (
                isinstance(child, nn.Conv2d | nn.Linear)
                and full != keep_float
                and not in_modules(full, float_modules)
            ):
                setattr(
                    mod,
                    child_name,
                    QuantWrap(child, momentum, freeze_after, weight_qmax, learn_ranges),
                )
    for p in m.parameters():
        p.requires_grad = True
    return m


def wrappers(model: nn.Module) -> list[QuantWrap]:
    return [m for m in model.modules() if isinstance(m, QuantWrap)]


@torch.no_grad()
def trace_order(model: nn.Module, image_size: int) -> list[tuple[QuantWrap, QuantWrap | None]]:
    """``(wrapper, producer)`` in execution order for one eval forward (producer = the wrapper
    whose output is this wrapper's input tensor, or None)."""
    log: list = []
    ws = wrappers(model)
    for w in ws:
        w._trace = log
    try:
        was = model.training
        model.eval()
        dev = next(model.parameters()).device
        model(torch.zeros(1, 3, image_size, image_size, device=dev))
        model.train(was)
    finally:
        for w in ws:
            w._trace = None
    if len(log) != len(ws):
        raise RuntimeError(f"{len(ws)} wrappers but {len(log)} calls in one forward pass")
    return log


@torch.no_grad()
def layer_call_order(model: nn.Module, image_size: int) -> list[str]:
    """Qualified names of the Conv2d / Linear layers in execution order (one eval forward);
    matches the order of the Conv / Gemm nodes in the exported ONNX graph."""
    names: list[str] = []
    hooks = [
        mod.register_forward_hook(lambda *_, n=n: names.append(n))
        for n, mod in model.named_modules()
        if isinstance(mod, nn.Conv2d | nn.Linear)
    ]
    try:
        was = model.training
        model.eval()
        dev = next(model.parameters()).device
        model(torch.zeros(1, 3, image_size, image_size, device=dev))
        model.train(was)
    finally:
        for h in hooks:
            h.remove()
    return names


def float_node_mask(model: nn.Module, image_size: int, float_modules) -> list[bool]:
    """Per Conv / Gemm node of ``model``'s ONNX graph (graph order): True if it belongs to
    ``float_modules`` (kept float by mixed-precision quantisation)."""
    return [in_modules(n, float_modules) for n in layer_call_order(model, image_size)]


def to_float_model(qat_model: nn.Module) -> nn.Module:
    """Plain float model (wrappers replaced by their layers) with the QAT-trained weights."""
    m = copy.deepcopy(qat_model).cpu().eval()
    for mod in list(m.modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, QuantWrap):
                setattr(mod, child_name, child.layer)
    return m


def zero_dead_channels(model: nn.Module, rel: float = 1e-6) -> int:
    """Set output channels whose ``max|w|`` is below ``rel`` x the layer maximum to exactly 0.

    ORT computes the int32 bias at scale ``input_scale x weight_scale``; for a near-zero (but
    non-zero) channel that scale is ~1e-20 and the bias overflows, silently replacing the
    channel's output (its bias) with 0. Exactly-zero channels are handled (scale 1.0).
    Returns the number of channels changed. The float model's outputs are unchanged in practice.
    """
    n = 0
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, nn.Conv2d | nn.Linear):
                w = mod.weight
                mx = w.abs().reshape(w.shape[0], -1).amax(dim=1)
                dead = (mx < rel * mx.max()) & (mx > 0)
                if dead.any():
                    w[dead] = 0.0
                    n += int(dead.sum())
    return n


def qdq_plan(
    order: list[tuple[QuantWrap, QuantWrap | None]], onnx_path: str, quantised: list[bool]
) -> list[dict[str, Any]]:
    """Per quantised Conv / Gemm node of the exported float graph: its name, the learned
    ``(scale, zero_point)`` of its input (``None`` when the input is another quantised node's
    output, already quantised there) and of its output.

    ``quantised``: one flag per Conv / Gemm node in graph order (False = stays float: the final
    layer and any ``float_modules``). The quantised nodes are matched one-to-one with the
    traced wrappers; weight shapes and the shared-tensor structure are checked.
    """
    import onnx
    from onnx import numpy_helper

    g = onnx.load(onnx_path).graph
    inits = {i.name: i for i in g.initializer}
    identity_of = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}
    for out, src in identity_of.items():  # de-duplicated constants routed through Identity
        while src in identity_of and src not in inits:
            src = identity_of[src]
        if src in inits:
            inits.setdefault(out, inits[src])
    all_nodes = [n for n in g.node if n.op_type in ("Conv", "Gemm")]
    if len(all_nodes) != len(quantised):
        raise RuntimeError(f"{len(all_nodes)} Conv/Gemm nodes in ONNX but {len(quantised)} layers")
    nodes = [n for n, q in zip(all_nodes, quantised, strict=True) if q]
    if len(nodes) != len(order):
        raise RuntimeError(f"{len(nodes)} Conv/Gemm nodes in ONNX but {len(order)} wrappers")
    out_name: dict[int, str] = {}
    plan = []
    for node, (w, producer) in zip(nodes, order, strict=True):
        shape = tuple(numpy_helper.to_array(inits[node.input[1]]).shape)
        if shape != tuple(w.layer.weight.shape):
            raise RuntimeError(f"{node.name}: weight {shape} != {tuple(w.layer.weight.shape)}")
        if producer is not None and out_name.get(id(producer)) != node.input[0]:
            raise RuntimeError(f"{node.name}: input is not the producer's output tensor")
        plan.append(
            {
                "node": node.name,
                "input": None if producer is not None else w.in_fq.qparams(),
                "output": w.out_fq.qparams(),
                "weight_qmax": w.weight_qmax,
            }
        )
        out_name[id(w)] = node.output[0]
    return plan


def build_qdq_model(fp32_path, out_path, plan: list[dict[str, Any]]) -> dict[str, Any]:
    """Write a QDQ INT8 model from the float graph and ``plan`` (see :func:`qdq_plan`) with
    exactly the simulated parameters, independent of ORT's quantisation tool:

    - weights: int8 per output channel, ``scale = max|w| / 127`` (1.0 for all-zero channels),
      stored as int8 initialisers + ``DequantizeLinear``;
    - bias: int32 at scale ``input_scale x weight_scale`` + ``DequantizeLinear``;
    - activations: ``QuantizeLinear -> DequantizeLinear`` (uint8) on the node's input (for that
      node only, like the simulation: e.g. a residual Add still reads the float tensor) and on
      its output (seen by every consumer).

    ORT fuses ``DQ -> Conv -> Q`` into ``QLinearConv`` at load time.
    """
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(fp32_path))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    by_name = {n.name: n for n in g.node}
    identity_of = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}

    def init_array(name: str) -> np.ndarray:
        """Initializer behind ``name`` (the exporter routes de-duplicated tensors, e.g.
        identical biases, through Identity nodes)."""
        seen = set()
        while name not in inits and name in identity_of and name not in seen:
            seen.add(name)
            name = identity_of[name]
        if name not in inits:
            raise KeyError(f"{name} is not a constant initializer")
        return numpy_helper.to_array(inits[name])

    new_inits: list = []
    pre: dict[str, list] = {}  # node name -> nodes to insert before it
    post: dict[str, list] = {}  # node name -> nodes to insert after it
    n_bias_clipped = 0

    def const(name: str, arr: np.ndarray) -> str:
        new_inits.append(numpy_helper.from_array(arr, name))
        return name

    def qdq(tensor: str, scale: float, zp: int, tag: str) -> tuple[list, str]:
        s = const(f"{tensor}_{tag}_scale", np.array(scale, np.float32))
        z = const(f"{tensor}_{tag}_zp", np.array(zp, np.uint8))
        q_out, dq_out = f"{tensor}_{tag}_q", f"{tensor}_{tag}_dq"
        nodes = [
            helper.make_node("QuantizeLinear", [tensor, s, z], [q_out], name=f"{tensor}_{tag}_Q"),
            helper.make_node(
                "DequantizeLinear", [q_out, s, z], [dq_out], name=f"{tensor}_{tag}_DQ"
            ),
        ]
        return nodes, dq_out

    out_rename: dict[str, str] = {}
    for spec in plan:
        node = by_name[spec["node"]]
        # input activation (this node only)
        if spec["input"] is not None:
            s_in, z_in = spec["input"]
            nodes, dq = qdq(node.input[0], s_in, z_in, f"in_{len(pre)}")
            pre.setdefault(node.name, []).extend(nodes)
            node.input[0] = dq
        else:
            s_in = None  # set below from the producer's output scale
        # weights
        w = init_array(node.input[1]).astype(np.float32)
        axis = 0
        if node.op_type == "Gemm":
            trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
            axis = 0 if trans_b else 1
        wt = np.moveaxis(w, axis, 0)
        absmax = np.abs(wt.reshape(wt.shape[0], -1)).max(axis=1)
        qmax = int(spec.get("weight_qmax", W_QMAX))
        w_scale = (absmax / qmax).astype(np.float32)
        w_scale[w_scale < TINY] = 1.0
        shape = [-1] + [1] * (wt.ndim - 1)
        wq = np.clip(np.round(wt / w_scale.reshape(shape)), -qmax, qmax).astype(np.int8)
        wq = np.moveaxis(wq, 0, axis)
        base = node.input[1]
        wq_name = const(f"{base}_int8", np.ascontiguousarray(wq))
        ws_name = const(f"{base}_scale", w_scale)
        wz_name = const(f"{base}_zp", np.zeros(len(w_scale), np.int8))
        w_dq = f"{base}_dq"
        dq_w = helper.make_node(
            "DequantizeLinear", [wq_name, ws_name, wz_name], [w_dq], name=f"{base}_DQ", axis=axis
        )
        pre.setdefault(node.name, []).append(dq_w)
        node.input[1] = w_dq
        spec["_w_scale"] = w_scale
        spec["_s_in"] = s_in
        # output activation (every consumer)
        s_out, z_out = spec["output"]
        nodes, dq = qdq(node.output[0], s_out, z_out, "out")
        post.setdefault(node.name, []).extend(nodes)
        out_rename[node.output[0]] = dq
        spec["_out_tensor"] = node.output[0]

    # bias needs the input scale; for shared inputs it is the producer's output scale
    out_scale = {s["_out_tensor"]: s["output"][0] for s in plan}
    for spec in plan:
        node = by_name[spec["node"]]
        if len(node.input) < 3 or not node.input[2]:
            continue
        s_in = spec["_s_in"]
        if s_in is None:  # shared input: the producer's output tensor (not renamed yet)
            s_in = out_scale[node.input[0]]
        b = init_array(node.input[2]).astype(np.float64)
        b_scale = (s_in * spec["_w_scale"].astype(np.float64)).astype(np.float32)
        bq = np.round(b / b_scale)
        n_bias_clipped += int((np.abs(bq) > 2**31 - 1).sum())
        bq = np.clip(bq, -(2**31 - 1), 2**31 - 1).astype(np.int32)
        base = node.input[2]
        bq_name = const(f"{base}_int32", bq)
        bs_name = const(f"{base}_scale", b_scale)
        bz_name = const(f"{base}_zp", np.zeros(len(bq), np.int32))
        dq_b = helper.make_node(
            "DequantizeLinear",
            [bq_name, bs_name, bz_name],
            [f"{base}_dq"],
            name=f"{base}_DQ",
            axis=0,
        )
        pre.setdefault(node.name, []).append(dq_b)
        node.input[2] = f"{base}_dq"

    # consumers of quantised outputs read the dequantised tensor (the inserted Q/DQ nodes are
    # not in g.node yet, so the output QuantizeLinear keeps reading the original tensor)
    for node in g.node:
        for i, x in enumerate(node.input):
            if x in out_rename:
                node.input[i] = out_rename[x]
    for o in g.output:
        if o.name in out_rename:
            raise RuntimeError(f"graph output {o.name} would be quantised")

    ordered = []
    for node in g.node:
        ordered += pre.get(node.name, [])
        ordered.append(node)
        ordered += post.get(node.name, [])
    del g.node[:]
    g.node.extend(ordered)
    graph_outputs = {o.name for o in g.output}
    while True:  # drop Identity nodes left without consumers (their constants were inlined)
        consumed = {x for n in g.node for x in n.input} | graph_outputs
        dead = [n for n in g.node if n.op_type == "Identity" and n.output[0] not in consumed]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {x for n in g.node for x in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep + [i for i in new_inits if i.name in used])
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return {"n_quantised_nodes": len(plan), "n_bias_clipped": n_bias_clipped}


def export_qat_int8(
    qat_model: nn.Module,
    out_path,
    image_size: int,
    calibration_images: np.ndarray | None = None,
    opset: int = 17,
) -> dict[str, Any]:
    """QAT model -> ``<out>.fp32.onnx`` (trained float weights) -> QDQ INT8 at ``out_path``
    with the learned activation ranges (:func:`build_qdq_model`). ``calibration_images`` is
    unused (kept for the call signature). Returns export details."""
    from pathlib import Path

    from ctfilter.models.quantize import export_onnx, last_node

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = trace_order(qat_model, image_size)
    wrapped = {n for n, x in qat_model.named_modules() if isinstance(x, QuantWrap)}
    float_model = to_float_model(qat_model)
    layers = layer_call_order(float_model, image_size)
    quantised = [n in wrapped for n in layers]
    n_dead = zero_dead_channels(float_model)
    fp32 = export_onnx(float_model, out_path.with_suffix(".fp32.onnx"), image_size, opset)
    keep = last_node(fp32, "Gemm")
    plan = qdq_plan(order, str(fp32), quantised)
    built = build_qdq_model(fp32, out_path, plan)
    return {
        "fp32_path": str(fp32),
        "n_wrappers": len(order),
        "float_layers": [n for n, q in zip(layers, quantised, strict=True) if not q],
        "n_shared_inputs": sum(p is not None for _, p in order),
        "n_overrides": sum((s["input"] is not None) + 1 for s in plan),
        "dead_channels_zeroed": n_dead,
        "float_node": keep,
        **built,
    }
