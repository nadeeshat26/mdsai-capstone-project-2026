"""ONNX export, PTQ, QAT simulation / export, efficiency helpers and the Step 8 scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

from ctfilter.data.dataset import build_transforms, train_subsets
from ctfilter.evaluation.efficiency import criteria_check, latency_stats, time_calls
from ctfilter.models.cnn import build_model
from ctfilter.models.qat import (
    act_qparams,
    export_qat_int8,
    float_node_mask,
    fold_batchnorm,
    prepare_qat,
    to_float_model,
    trace_order,
    weight_qparams,
    wrappers,
    zero_dead_channels,
)
from ctfilter.models.quantize import (
    METHODS,
    OnnxScorer,
    conv_gemm_nodes,
    export_onnx,
    normalise_batch,
    quantize,
    quantize_static_int8,
    size_mb,
    torch_logits,
)
from ctfilter.models.train import make_optimizer

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)
IMGS = RNG.integers(0, 255, (24, 64, 64, 3)).astype(np.uint8)
FLOAT_STEM = ["features.0", "features.1"]


def small_mobilenet() -> nn.Module:
    torch.manual_seed(0)
    return build_model("mobilenet_v3_small", pretrained=False).eval()


def test_normalise_batch_matches_training_transform():
    tf = build_transforms(False, 64)
    ref = torch.stack([tf(torch.from_numpy(a).permute(2, 0, 1)) for a in IMGS[:4]]).numpy()
    np.testing.assert_allclose(normalise_batch(IMGS[:4]), ref, atol=1e-6)


def test_export_matches_pytorch(tmp_path):
    m = small_mobilenet()
    p = export_onnx(m, tmp_path / "m.onnx", 64)
    np.testing.assert_allclose(OnnxScorer(p).score(IMGS), torch_logits(m, IMGS), atol=1e-4)
    assert OnnxScorer(p, threads=1).score(IMGS[:3], batch_size=2).shape == (3,)  # dynamic batch


@pytest.mark.parametrize("method", METHODS)
def test_every_method_builds_a_runnable_model(tmp_path, method):
    m = small_mobilenet()
    fp32 = export_onnx(m, tmp_path / "m.onnx", 64)
    mixed = {"float_mask": float_node_mask(m, 64, FLOAT_STEM)}
    q = quantize(method, fp32, tmp_path / f"{method}.onnx", IMGS[:10], {"batch_size": 5}, mixed)
    z = OnnxScorer(q).score(IMGS)
    assert np.isfinite(z).all() and z.shape == (24,)
    if method in ("static_int8", "static_int8_mixed", "static_w8a16"):
        assert size_mb(q) < 0.4 * size_mb(fp32)
    if method == "float16":
        assert size_mb(q) < 0.6 * size_mb(fp32)
    if method == "dynamic_int8":  # regression: ConvInteger has no CPU kernel -> FC layers only
        np.testing.assert_allclose(z, OnnxScorer(fp32).score(IMGS), atol=0.2)


def test_static_keeps_last_layer_float(tmp_path):
    import onnx

    fp32 = export_onnx(small_mobilenet(), tmp_path / "m.onnx", 64)
    q = quantize_static_int8(fp32, tmp_path / "q.onnx", IMGS[:10], batch_size=5)
    g = onnx.load(str(q)).graph
    last = [n for n in g.node if n.op_type == "Gemm"][-1]
    # the final Gemm reads float weights (no DequantizeLinear in front of its weight input)
    producers = {o: n.op_type for n in g.node for o in n.output}
    assert producers.get(last.input[1]) != "DequantizeLinear"
    assert g.output[0].name == last.output[0]  # logit straight from the float Gemm


def test_dead_channel_bias_bug_is_avoided(tmp_path):
    """ORT int8: a channel with ~1e-16 weights loses its bias; exactly-zero weights do not."""
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 4, 3, padding=1)
    with torch.no_grad():
        conv.weight[2] *= 1e-16
        conv.bias[:] = torch.tensor([0.5, 1.0, -2.0, 0.3])
    m = nn.Sequential(conv).eval()
    x = RNG.normal(0, 1, (8, 3, 16, 16)).astype(np.float32)

    def int8_channel_means(model):
        import inspect

        kw = (
            {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        )
        torch.onnx.export(
            model,
            torch.from_numpy(x),
            str(tmp_path / "t.onnx"),
            input_names=["image"],
            output_names=["out"],
            opset_version=17,
            **kw,
        )
        from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

        class R:
            def __init__(self):
                self.it = iter([{"image": x}])

            def get_next(self):
                return next(self.it, None)

        quantize_static(
            str(tmp_path / "t.onnx"),
            str(tmp_path / "q.onnx"),
            R(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        s = ort.InferenceSession(str(tmp_path / "q.onnx"), providers=["CPUExecutionProvider"])
        return s.run(None, {"image": x})[0].mean(axis=(0, 2, 3))

    # ORT <= 1.19 loses the bias of the ~1e-16 channel (int32 overflow); fixed in later ORT.
    # Either way, after zeroing the channel the result must be right.
    int8_channel_means(m)
    assert zero_dead_channels(m) == 1
    assert int8_channel_means(m)[2] == pytest.approx(-2.0, abs=0.05)


def test_act_and_weight_qparams_follow_ort_formulas():
    s, z = act_qparams(torch.tensor(-1.0), torch.tensor(3.0))
    assert float(s) == pytest.approx(4 / 255) and int(z) == round(1 / (4 / 255))
    s, z = act_qparams(torch.tensor(0.5), torch.tensor(2.0))  # 0 always inside the range
    assert float(s) == pytest.approx(2 / 255) and int(z) == 0
    s, _ = act_qparams(torch.tensor(0.0), torch.tensor(0.0))
    assert float(s) == 1.0
    w = torch.tensor([[1.0, -2.54], [0.0, 0.0]])
    np.testing.assert_allclose(weight_qparams(w).numpy(), [2.54 / 127, 1.0], rtol=1e-6)


def test_fold_batchnorm_keeps_outputs():
    m = small_mobilenet()
    with torch.no_grad():  # non-trivial BN statistics
        for bn in [x for x in m.modules() if isinstance(x, nn.BatchNorm2d)]:
            bn.running_mean.normal_(0, 0.1)
            bn.running_var.uniform_(0.5, 2.0)
    ref = torch_logits(m, IMGS)
    folded = fold_batchnorm(m)
    assert not any(isinstance(x, nn.BatchNorm2d) for x in folded.modules())
    np.testing.assert_allclose(torch_logits(folded, IMGS), ref, atol=1e-4)


def test_prepare_qat_wraps_all_but_last_linear_and_freezes_ranges():
    m = small_mobilenet()
    q = prepare_qat(m, freeze_after=2)
    ws = wrappers(q)
    n_layers = sum(isinstance(x, nn.Conv2d | nn.Linear) for x in m.modules())
    assert len(ws) == n_layers - 1
    assert isinstance(q.classifier[-1], nn.Linear)  # final layer stays float
    x = torch.from_numpy(normalise_batch(IMGS[:8]))
    q.train()
    for _ in range(4):
        q(x)
    w0 = ws[0].in_fq
    assert int(w0.n_updates) == 2 and w0.frozen
    before = (float(w0.rmin), float(w0.rmax))
    q(x * 5)
    assert (float(w0.rmin), float(w0.rmax)) == before  # frozen
    order = trace_order(q, 64)
    assert sum(p is not None for _, p in order) == 5  # conv -> conv tensors in MobileNetV3-Small
    assert isinstance(to_float_model(q).features[0][0], nn.Conv2d)


def test_inplace_residual_is_not_treated_as_shared():
    class Res(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv2d(3, 3, 1)
            self.b = nn.Conv2d(3, 3, 1)
            self.c = nn.Conv2d(3, 3, 1)
            self.head = nn.Linear(3, 1)

        def forward(self, x):
            y = self.a(x)
            z = self.b(y)  # direct conv -> conv: shared tensor
            z += y  # in place: a new tensor in ONNX
            z = self.c(z)
            return self.head(z.mean((2, 3)))

    q = prepare_qat(Res().eval(), freeze_after=1)
    q.train()
    q(torch.randn(2, 3, 8, 8))
    order = trace_order(q, 8)
    producers = [p is not None for _, p in order]
    assert producers == [False, True, False]


def test_qat_export_matches_simulation_on_small_net(tmp_path):
    torch.manual_seed(0)
    net = nn.Sequential(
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
    q = prepare_qat(net, freeze_after=3)
    q.train()
    x = normalise_batch(IMGS)
    for i in range(3):
        q(torch.from_numpy(x[i * 8 : (i + 1) * 8]))
    q.eval()
    info = export_qat_int8(q, tmp_path / "q.onnx", 64, IMGS[:8])
    assert info["n_wrappers"] == 3 and info["n_overrides"] >= 5
    sim = torch_logits(q, IMGS)
    ort_int8 = OnnxScorer(tmp_path / "q.onnx").score(IMGS)
    assert np.corrcoef(sim, ort_int8)[0, 1] > 0.99
    assert np.abs(sim - ort_int8).max() < 0.05 * (np.ptp(sim) + 1e-6) + 0.05


def test_learned_ranges_start_after_observation_and_are_trained():
    q = prepare_qat(small_mobilenet(), freeze_after=2, learn_ranges=True, float_modules=FLOAT_STEM)
    ws = wrappers(q)
    assert len(ws) == 53 - 5  # 52 convs + hidden Linear wrapped (v1), minus 5 float convs
    x = torch.from_numpy(normalise_batch(IMGS[:8]))
    q.train()
    q(x)
    q(x)
    fq = ws[0].in_fq  # features.2: its input comes from the float block, so it is observed
    assert int(fq.n_updates) == 2 and not fq.is_learning
    s0, z0 = fq.qparams()
    out = q(x)  # observation over: the scale becomes a parameter, initialised from the range
    assert fq.is_learning and int(fq.n_updates) == 2
    s1, z1 = fq.qparams()
    assert z1 == z0 and s1 == pytest.approx(s0, rel=1e-5)
    opt = make_optimizer(q, 1e-4, 0.01, range_lr=0.05)
    assert opt.param_groups[-1]["lr"] == 0.05 and opt.param_groups[-1]["weight_decay"] == 0
    assert len(opt.param_groups[-1]["params"]) == 2 * len(ws)
    out.pow(2).sum().backward()
    assert fq.log_scale.grad is not None and float(fq.log_scale.grad) != 0
    opt.step()
    assert any(p is fq.log_scale for p in opt.param_groups[-1]["params"])
    assert fq.qparams()[0] != s1 and fq.qparams()[1] == z1  # (tiny grads on a random net)
    assert make_optimizer(small_mobilenet(), 1e-4, 0.01).param_groups.__len__() == 2  # Step 5


def test_learned_fake_quant_matches_quantize_dequantize_linear():
    from ctfilter.models.qat import ActFakeQuant

    fq = ActFakeQuant(freeze_after=1, learn=True)
    fq(torch.linspace(-2, 5, 100))  # observation
    fq(torch.zeros(1))  # starts learning
    with torch.no_grad():
        fq.log_scale.fill_(float(np.log(0.031)))
    s, z = fq.qparams()
    x = torch.from_numpy(RNG.normal(1, 3, 1000).astype(np.float32))
    ref = (np.clip(np.round(x.numpy() / np.float32(s)) + z, 0, 255) - z) * np.float32(s)
    np.testing.assert_allclose(fq(x).detach().numpy(), ref, atol=1e-6)


def test_qat_export_with_float_layers_and_learned_ranges(tmp_path):
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.Hardswish(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, 1),
        nn.Hardswish(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
    ).eval()
    q = prepare_qat(net, freeze_after=2, learn_ranges=True, float_modules=["0"])
    opt = make_optimizer(q, 1e-3, 0.0, range_lr=0.05)
    x = torch.from_numpy(normalise_batch(IMGS))
    q.train()
    for i in range(6):  # 2 observation steps, then learned scales move
        opt.zero_grad()
        q(x[i % 3 * 8 : (i % 3 + 1) * 8]).pow(2).mean().backward()
        opt.step()
    q.eval()
    assert all(w.in_fq.is_learning for w in wrappers(q))
    info = export_qat_int8(q, tmp_path / "q.onnx", 64)
    assert info["float_layers"] == ["0", "12"] and info["n_wrappers"] == 3
    sim = torch_logits(q, IMGS)
    ort_int8 = OnnxScorer(tmp_path / "q.onnx").score(IMGS)
    assert np.corrcoef(sim, ort_int8)[0, 1] > 0.99
    assert np.abs(sim - ort_int8).max() < 0.05 * (np.ptp(sim) + 1e-6) + 0.05


def test_mixed_ptq_keeps_float_modules_float(tmp_path):
    import onnx

    m = small_mobilenet()
    mask = float_node_mask(m, 64, FLOAT_STEM)
    fp32 = export_onnx(m, tmp_path / "m.onnx", 64)
    names = conv_gemm_nodes(fp32)
    assert len(mask) == len(names) and sum(mask) == 5
    in_stem = ["/features.0/" in n or "/features.1/" in n for n in names]
    assert in_stem == mask
    out = quantize(
        "static_int8_mixed",
        fp32,
        tmp_path / "q.onnx",
        IMGS[:10],
        {"batch_size": 5},
        {"float_mask": mask, "percentile": 99.9},
    )
    g = onnx.load(str(out)).graph
    inits = {i.name for i in g.initializer}
    float_convs = {n.name for n in g.node if n.op_type in ("Conv", "Gemm") and n.input[1] in inits}
    assert float_convs == {n for n, f in zip(names, mask, strict=True) if f} | {names[-1]}
    assert OnnxScorer(out).score(IMGS).shape == (len(IMGS),)
    with pytest.raises(ValueError):
        quantize("static_int8_mixed", fp32, tmp_path / "x.onnx", IMGS[:10], {}, {})


def test_percentile_calibration_handles_near_constant_tensors(tmp_path):
    """Regression: ORT 1.32's histogram calibrator fails on a near-constant float32 tensor
    (the logit of an untrained toy network varies by ~1e-8)."""
    from ctfilter.models.quantize import INPUT_NAME, calibrate_percentile

    fp32 = export_onnx(small_mobilenet(), tmp_path / "m.onnx", 64)
    names = conv_gemm_nodes(fp32)
    import onnx

    g = onnx.load(str(fp32)).graph
    logit = g.output[0].name
    stem_out = next(n.output[0] for n in g.node if n.name == names[0])
    r = calibrate_percentile(fp32, [logit, stem_out, INPUT_NAME], IMGS[:10], 99.9, batch_size=4)
    z = OnnxScorer(fp32).score(IMGS[:10])
    assert z.min() - 1e-6 <= r[logit][0] <= r[logit][1] <= z.max() + 1e-6
    x = normalise_batch(IMGS[:10])
    assert x.min() <= r[INPUT_NAME][0] < r[INPUT_NAME][1] <= x.max()
    full = calibrate_percentile(fp32, [stem_out], IMGS[:10], 100.0, batch_size=4)[stem_out]
    assert full[0] <= r[stem_out][0] and r[stem_out][1] <= full[1]  # clipping only narrows


def test_train_subsets_disjoint_and_seeded():
    df = pd.DataFrame({"x": range(100)})
    a1, b1 = train_subsets(df, 30, 20, 42)
    a2, b2 = train_subsets(df, 30, 20, 42)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)
    assert len(set(a1) & set(b1)) == 0 and len(a1) == 30 and len(b1) == 20
    with pytest.raises(ValueError):
        train_subsets(df, 90, 20)


def test_efficiency_helpers():
    t = time_calls(lambda: sum(range(100)), warmup=2, runs=10)
    assert t.shape == (10,) and (t >= 0).all()
    s = latency_stats(np.array([0.010, 0.020, 0.030]), batch=4)
    assert s["ms_median"] == pytest.approx(20) and s["images_per_s"] == pytest.approx(200)
    c = criteria_check(1.9, 6.0, 1.0, 10.0)
    assert c["all_ok"] and c["size_ratio"] == pytest.approx(1.9 / 6)
    c = criteria_check(3.1, 6.0, 4.0, 60.0)
    assert not (c["size_ok"] or c["loss_ok"] or c["latency_ok"] or c["all_ok"])


def test_filter_cli_with_onnx_run(tmp_path):
    from PIL import Image

    from ctfilter.cli import run_filter
    from ctfilter.data.cache import model_input

    d = tmp_path / "quant" / "toy_static_int8"
    fp32 = export_onnx(small_mobilenet(), tmp_path / "m.onnx", 64)
    quantize_static_int8(fp32, d / "model.onnx", IMGS[:10], batch_size=5)
    (d / "config.json").write_text(
        json.dumps(
            {
                "model": {"arch": "mobilenet_v3_small"},
                "image_size": 64,
                "cache": {"sizes": [64, 32], "jpeg_quality": 95},
            }
        )
    )
    (d / "run_info.json").write_text(json.dumps({"threshold": 0.0, "variant": "static_int8"}))
    inp = tmp_path / "in"
    inp.mkdir()
    for i in range(5):
        Image.fromarray(IMGS[i]).save(inp / f"{i}.jpg", quality=90)
    info = run_filter(inp, tmp_path / "out", d)
    assert info["n_images"] == 5 and "static_int8" in info["arch"]
    dec = pd.read_csv(tmp_path / "out" / "decisions.csv")
    ref = OnnxScorer(d / "model.onnx").score(
        np.stack([model_input(inp / f"{i}.jpg", 64, (64, 32), 95) for i in range(5)])
    )
    np.testing.assert_allclose(dec.sort_values("file")["score"].to_numpy(), ref, atol=1e-5)


# ------------------------------------------------------------------ scripts end to end


def _project_with_trained_run(tmp_path: Path) -> Path:
    sys.path.insert(0, str(ROOT / "tests"))
    from test_cnn import _fake_project, _run

    cfg = _fake_project(tmp_path, {"train": 40, "cis_val": 18, "trans_val": 18})
    r = _run(cfg)
    assert r.returncode == 0, r.stderr[-3000:]
    c = yaml.safe_load(cfg.read_text())
    qcfg = {
        "base": str(ROOT / "configs" / "quant.yaml"),
        "image_size": c["image_size"],
        "paths": c["paths"],
        "calibration": {"n_images": 8, "n_fidelity": 8, "batch_size": 4},
        "ptq": {
            "runs": {
                "mobilenet_ft": ["static_int8", "static_int8_mixed", "dynamic_int8", "float16"]
            }
        },
        "qat": {
            "runs": ["mobilenet_ft"],
            "run_variants": ["qat", "qat2"],
            "train": {"epochs": 2, "patience": 2, "batch_size": 16, "num_workers": 0},
            "variants": {"qat": {"freeze_ranges_after_epochs": 1}},
        },
        "evaluation": {"n_boot": 5},
    }
    p = tmp_path / "quant.yaml"
    p.write_text(yaml.safe_dump(qcfg))
    return p


def _script(name: str, cfg: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / name),
            "--config",
            str(cfg),
            "--runs",
            "mobilenet_ft",
        ],
        capture_output=True,
        text=True,
        timeout=1200,
    )


def test_quantize_and_qat_scripts_end_to_end(tmp_path):
    cfg = _project_with_trained_run(tmp_path)
    res = tmp_path / "results"
    r = _script("quantize.py", cfg)
    assert r.returncode == 0, r.stderr[-3000:]
    summ = pd.read_csv(res / "quant" / "ptq_summary.csv")
    assert summ["error"].isna().all(), summ["error"].tolist()
    assert set(summ["variant"]) == {
        "onnx_fp32",
        "static_int8",
        "static_int8_mixed",
        "dynamic_int8",
        "float16",
    }
    mixed = json.loads(
        (res / "quant" / "mobilenet_ft_static_int8_mixed" / "run_info.json").read_text()
    )
    assert mixed["settings"]["n_float_nodes"] == 1 + 4 + 3 + 3 + 5  # blocks 0-4 (SE in 1, 4)
    sens = pd.read_csv(res / "quant" / "mobilenet_ft_sensitivity.csv")
    assert set(sens["mode"]) == {"single", "float_prefix"} and len(sens) == 14 + 13
    assert sens["size_ratio"].between(0.2, 1.05).all()  # (corr can be NaN on a toy model)
    assert sens["block"].iloc[0] == "features.0" and "classifier" in set(sens["block"])
    for v in summ["model"]:
        info = json.loads((res / "quant" / v / "run_info.json").read_text())
        assert "at_source_threshold" in info and (res / "quant" / v / "model.onnx").exists()
    ref = json.loads((res / "quant" / "mobilenet_ft_onnx_fp32" / "run_info.json").read_text())
    assert ref["export_check_vs_pytorch"]["max_abs_diff"] < 1e-3

    r = _script("train_qat.py", cfg)
    assert r.returncode == 0, r.stderr[-3000:]
    qd = res / "quant" / "mobilenet_ft_qat_int8"
    info = json.loads((qd / "run_info.json").read_text())
    assert info["export"]["n_wrappers"] == 53  # 52 convs + first classifier Linear
    # recorded (not asserted: a 2-epoch toy model is in the collapsed regime; agreement of a
    # trained network is covered by test_qat_export_matches_simulation_on_small_net)
    assert np.isfinite(info["fidelity_vs_simulated_train"]["corr"])
    assert (res / "qat" / "mobilenet_ft_qat" / "checkpoints" / "best.pt").exists()
    info2 = json.loads((res / "quant" / "mobilenet_ft_qat2_int8" / "run_info.json").read_text())
    n_float = 1 + 4 + 3 + 3 + 5  # blocks 0-4
    assert info2["export"]["n_wrappers"] == 53 - n_float
    assert len(info2["export"]["float_layers"]) == n_float + 1  # + the final Linear
    assert info2["variant"] == "qat2_int8" and info2["qat"]["learn_ranges"] is True
    table = pd.read_csv(res / "results_table.csv")
    assert {
        "mobilenet_ft_qat_int8",
        "mobilenet_ft_qat_sim",
        "mobilenet_ft_qat2_int8",
        "mobilenet_ft_qat2_sim",
        "mobilenet_ft_static_int8",
        "mobilenet_ft_static_int8_mixed",
    } <= set(table["model"])
    s = pd.read_parquet(qd / "scores.parquet")
    assert set(s["split"]) == {"cis_val", "trans_val"} and s["score"].notna().all()


def test_int8_weights_are_7_bit_by_default(tmp_path):
    """Full-range int8 weights saturate ORT's u8 x s8 kernels on x86 without VNNI."""
    import onnx
    from onnx import numpy_helper

    q = prepare_qat(small_mobilenet(), freeze_after=1)
    assert {w.weight_qmax for w in wrappers(q)} == {63}
    q.train()
    q(torch.from_numpy(normalise_batch(IMGS[:4])))
    q.eval()
    export_qat_int8(q, tmp_path / "qat.onnx", 64)
    fp32 = export_onnx(small_mobilenet(), tmp_path / "m.onnx", 64)
    quantize_static_int8(fp32, tmp_path / "ptq.onnx", IMGS[:10], batch_size=5)
    for path in (tmp_path / "qat.onnx", tmp_path / "ptq.onnx"):
        int8 = [
            numpy_helper.to_array(i)
            for i in onnx.load(str(path)).graph.initializer
            if numpy_helper.to_array(i).dtype == np.int8 and numpy_helper.to_array(i).ndim > 1
        ]
        assert int8 and max(int(np.abs(a.astype(int)).max()) for a in int8) <= 64, path.name
