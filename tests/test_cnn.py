import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from ctfilter.data.dataset import ImageArrayDataset, build_transforms, cached_array
from ctfilter.models.cnn import build_model, count_parameters, head_of, set_train_mode
from ctfilter.models.train import (
    TrainConfig,
    fit,
    pos_weight,
    predict,
    warmup_cosine,
    weighted_bce,
)

ROOT = Path(__file__).resolve().parents[1]
SIZE = 64


def _images(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Separable toy data: empty = smooth background, non-empty = bright square added."""
    rng = np.random.default_rng(seed)
    labels = (np.arange(n) % 3 != 0).astype(int)  # 1/3 empty
    imgs = np.empty((n, SIZE, SIZE, 3), np.uint8)
    for i, lab in enumerate(labels):
        a = np.full((SIZE, SIZE, 3), 70, np.float64) + rng.normal(0, 4, (SIZE, SIZE, 1))
        if lab:
            r, c = rng.integers(8, 40, 2)
            a[r : r + 16, c : c + 16] = 235
        imgs[i] = a.clip(0, 255).astype(np.uint8)
    return imgs, labels


def _datasets(n_train=48, n_val=24):
    xt, yt = _images(n_train, 0)
    xv, yv = _images(n_val, 1)
    return (
        ImageArrayDataset(xt, yt, build_transforms(True, SIZE)),
        ImageArrayDataset(xv, yv, build_transforms(False, SIZE)),
    )


def _cfg(**kw) -> TrainConfig:
    base = dict(
        epochs=2,
        patience=5,
        batch_size=16,
        eval_batch_size=32,
        lr=1e-3,
        num_workers=0,
        amp=False,
        seed=42,
    )
    base.update(kw)
    return TrainConfig(**base)


def _model(freeze=False):
    torch.manual_seed(0)
    return build_model("mobilenet_v3_small", pretrained=False, freeze_backbone=freeze)


# ---------------------------------------------------------------- models


@pytest.mark.parametrize("arch", ["mobilenet_v3_small", "resnet50"])
def test_build_model_single_logit(arch):
    m = build_model(arch, pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, SIZE, SIZE)).shape == (2, 1)


def test_fit_rejects_freeze_mismatch(tmp_path):
    train_ds, val_ds = _datasets(12, 6)
    with pytest.raises(ValueError, match="freeze_backbone"):
        fit(_model(freeze=True), train_ds, val_ds, _cfg(), tmp_path / "c", "cpu")
    with pytest.raises(ValueError, match="freeze_backbone"):
        fit(_model(), train_ds, val_ds, _cfg(freeze_backbone=True), tmp_path / "c", "cpu")


def test_unknown_arch():
    with pytest.raises(ValueError, match="arch"):
        build_model("vgg", pretrained=False)


def test_freeze_backbone_trains_only_head(tmp_path):
    m = _model(freeze=True)
    head = {id(p) for p in head_of(m).parameters()}
    for p in m.parameters():
        assert p.requires_grad == (id(p) in head)
    c = count_parameters(m)
    assert 0 < c["trainable"] < c["total"]
    set_train_mode(m, freeze_backbone=True)
    bns = [mod for mod in m.features.modules() if isinstance(mod, nn.BatchNorm2d)]
    assert bns and not any(b.training for b in bns)
    assert head_of(m).training
    before = {k: v.clone() for k, v in m.state_dict().items()}
    train_ds, val_ds = _datasets(32, 12)
    fit(
        m,
        train_ds,
        val_ds,
        _cfg(epochs=1, freeze_backbone=True),
        ckpt_dir=tmp_path / "c",
        device="cpu",
        log=lambda *_: None,
    )
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("classifier.") for k in changed)  # BN stats untouched


# ---------------------------------------------------------------- data


def test_transforms_and_dataset():
    x, y = _images(4)
    ds = ImageArrayDataset(x, y, build_transforms(False, SIZE))
    img, lab, idx = ds[1]
    assert img.shape == (3, SIZE, SIZE) and img.dtype == torch.float32
    assert lab.item() == y[1] and idx == 1
    assert torch.equal(ds[1][0], ds[1][0])  # eval transform is deterministic
    tr = ImageArrayDataset(x, y, build_transforms(True, SIZE))
    assert tr[0][0].shape == (3, SIZE, SIZE)
    with pytest.raises(ValueError):
        ImageArrayDataset(x, y[:2], build_transforms(False, SIZE))


def test_cached_array_roundtrip_and_rebuild(tmp_path):
    x, _ = _images(5)
    names = []
    for i, a in enumerate(x):
        Image.fromarray(a).save(tmp_path / f"{i}.png")
        names.append(f"{i}.png")
    path = tmp_path / "arr" / "img.npy"
    a = cached_array(names, tmp_path, SIZE, path, workers=1)
    assert a.shape == (5, SIZE, SIZE, 3) and np.array_equal(np.asarray(a), x)  # png: lossless
    (tmp_path / "0.png").unlink()
    assert np.array_equal(cached_array(names, tmp_path, SIZE, path, workers=1), a)  # cache hit
    with pytest.raises(FileNotFoundError):
        cached_array(names[::-1], tmp_path, SIZE, path, workers=1)  # different list: rebuild


# ---------------------------------------------------------------- training pieces


def test_pos_weight_and_schedule():
    assert pos_weight([1, 1, 1, 0]) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        pos_weight([1, 1])
    assert warmup_cosine(0, 10, 100) == pytest.approx(0.1)
    assert warmup_cosine(9, 10, 100) == pytest.approx(1.0)
    assert warmup_cosine(10, 10, 100) == pytest.approx(1.0)
    assert warmup_cosine(55, 10, 100) == pytest.approx(0.5)
    assert warmup_cosine(100, 10, 100) == pytest.approx(0.0)


def test_weighted_bce_matches_torch():
    y = np.array([1, 0, 1, 0, 1], dtype=float)
    z = np.array([2.0, -1.0, -0.5, 3.0, 0.1])
    ref = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.3]))(torch.tensor(z), torch.tensor(y))
    assert weighted_bce(y, z, 0.3) == pytest.approx(float(ref), rel=1e-6)


def test_fit_learns_and_writes_checkpoints(tmp_path):
    train_ds, val_ds = _datasets()
    m = _model()
    hist, summary = fit(
        m, train_ds, val_ds, _cfg(epochs=4), tmp_path / "c", "cpu", log=lambda *_: None
    )
    assert list(hist["epoch"]) == [1, 2, 3, 4]
    assert (tmp_path / "c" / "last.pt").exists() and (tmp_path / "c" / "best.pt").exists()
    assert hist["train_loss"].iloc[-1] < hist["train_loss"].iloc[0]
    assert summary["best_epoch"] == int(hist.loc[hist["val_pr_auc_empty"].idxmax(), "epoch"])
    z = predict(m, val_ds, "cpu", num_workers=0)
    best = torch.load(tmp_path / "c" / "best.pt", weights_only=True)
    assert all(torch.equal(best[k], v) for k, v in m.state_dict().items())  # best restored
    assert z.shape == (len(val_ds),)


def test_resume_matches_uninterrupted_run(tmp_path):
    train_ds, val_ds = _datasets()
    cfg = _cfg(epochs=3)
    ref_model = _model()
    ref_hist, _ = fit(
        ref_model, train_ds, val_ds, cfg, tmp_path / "ref", "cpu", log=lambda *_: None
    )

    class CrashError(Exception):
        pass

    def crash_after_first_epoch(msg):
        if msg.startswith("epoch  1/"):
            raise CrashError

    with pytest.raises(CrashError):
        fit(_model(), train_ds, val_ds, cfg, tmp_path / "res", "cpu", log=crash_after_first_epoch)
    messages = []
    resumed = _model()
    res_hist, _ = fit(resumed, train_ds, val_ds, cfg, tmp_path / "res", "cpu", log=messages.append)
    assert messages[0].startswith("Resumed") and "after epoch 1" in messages[0]
    cols = [c for c in ref_hist.columns if c != "seconds"]
    pd.testing.assert_frame_equal(ref_hist[cols], res_hist[cols])
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v, resumed.state_dict()[k]), k


def test_finished_run_is_not_retrained_and_settings_are_checked(tmp_path):
    train_ds, val_ds = _datasets(24, 12)
    fit(_model(), train_ds, val_ds, _cfg(epochs=1), tmp_path / "c", "cpu", log=lambda *_: None)
    msgs = []
    hist, _ = fit(
        _model(), train_ds, val_ds, _cfg(epochs=1), tmp_path / "c", "cpu", log=msgs.append
    )
    assert len(hist) == 1 and len(msgs) == 1 and "done=True" in msgs[0]
    with pytest.raises(RuntimeError, match="different settings"):
        fit(_model(), train_ds, val_ds, _cfg(epochs=1, lr=0.1), tmp_path / "c", "cpu")


def test_early_stopping(tmp_path):
    train_ds, val_ds = _datasets(24, 12)
    hist, summary = fit(
        _model(freeze=True),
        train_ds,
        val_ds,
        _cfg(epochs=10, patience=1, lr=0.0, freeze_backbone=True),
        tmp_path / "c",
        "cpu",
        log=lambda *_: None,
    )
    # frozen backbone (BN stats fixed) + lr 0 -> outputs never change -> no improvement
    # after epoch 1 -> stop after epoch 2
    assert len(hist) == 2 and summary["early_stopped"] and summary["best_epoch"] == 1


# ---------------------------------------------------------------- script


def _fake_project(tmp_path: Path, splits: dict[str, int]) -> Path:
    img_dir = tmp_path / "cache" / f"img{SIZE}"
    img_dir.mkdir(parents=True)
    rows = []
    for split, n in splits.items():
        x, y = _images(n, seed=len(rows))
        for i in range(n):
            name = f"{split}_{i}.jpg"
            Image.fromarray(x[i]).save(img_dir / name, quality=95)
            rows.append(
                {
                    "image_id": name,
                    "file_name": name,
                    "split": split,
                    "location": "120" if i % 5 == 0 else "7",
                    "burst_id": f"{split}_{i//2}",
                    "label": np.int8(y[i]),
                    "is_night": i % 3 == 0,
                    "is_lowlight": False,
                }
            )
    processed = tmp_path / "processed"
    processed.mkdir()
    df = pd.DataFrame(rows)
    df["is_night"] = df["is_night"].astype("boolean")
    df["is_lowlight"] = df["is_lowlight"].astype("boolean")
    df.to_parquet(processed / "metadata.parquet", index=False)
    cfg = {
        "base": str(ROOT / "configs" / "mobilenet_ft.yaml"),
        "image_size": SIZE,
        "paths": {
            "processed_dir": str(processed),
            "cache_dir": str(tmp_path / "cache"),
            "results_dir": str(tmp_path / "results"),
        },
        "model": {"pretrained": False},
        "train": {"epochs": 2, "batch_size": 16, "num_workers": 0, "device": "cpu"},
        "evaluation": {"n_boot": 10},
    }
    path = tmp_path / "cnn_test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _run(cfg: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_cnn.py"), "--config", str(cfg)],
        capture_output=True,
        text=True,
    )


def test_train_cnn_script_end_to_end(tmp_path):
    cfg = _fake_project(tmp_path, {"train": 32, "cis_val": 18, "trans_val": 18, "cis_test": 6})
    r = _run(cfg)
    assert r.returncode == 0, r.stderr[-3000:]
    out = tmp_path / "results" / "mobilenet_ft"
    for f in (
        "config.json",
        "run_info.json",
        "history.csv",
        "metrics.csv",
        "metrics.json",
        "scores.parquet",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
    ):
        assert (out / f).exists(), f
    assert (tmp_path / "results" / "figures" / "cnn_mobilenet_ft_history.png").exists()
    info = json.loads((out / "run_info.json").read_text())
    assert info["threshold_split"] == "cis_val" and info["epochs_run"] == 2
    assert set(pd.read_parquet(out / "scores.parquet")["split"]) == {"cis_val", "trans_val"}
    m = pd.read_csv(out / "metrics.csv")
    assert m[(m.split == "cis_val") & (m.group == "all")]["recall"].iloc[0] >= 0.95
    r2 = _run(cfg)  # finished run: resumes as done, re-evaluates, same threshold
    assert r2.returncode == 0, r2.stderr[-3000:]
    assert json.loads((out / "run_info.json").read_text())["threshold"] == info["threshold"]


def test_train_cnn_refuses_test_split(tmp_path):
    cfg = _fake_project(tmp_path, {"train": 6, "cis_val": 6})
    c = yaml.safe_load(cfg.read_text())
    c["splits"] = {"evaluate": ["cis_val", "trans_test"]}
    cfg.write_text(yaml.safe_dump(c))
    r = _run(cfg)
    assert r.returncode != 0 and "reserved for Step 9" in r.stderr
