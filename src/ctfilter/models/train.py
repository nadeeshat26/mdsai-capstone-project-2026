"""Training loop for the CNN classifiers.

- Loss: ``BCEWithLogitsLoss(pos_weight = n_empty / n_non_empty)`` (non-empty is label 1 and the
  majority class, so it is down-weighted: the same balance as ``class_weight="balanced"``).
- Optimiser: AdamW (no weight decay on biases / norm parameters), per-step schedule with
  linear warm-up then cosine decay to 0 over the full epoch budget.
- Mixed precision (float16 autocast + GradScaler) on CUDA for training only; validation
  scores are computed in float32.
- After every epoch: score the validation split, log metrics, save ``last.pt`` (model,
  optimiser, scheduler, scaler, history, early-stopping state); save ``best.pt`` (weights only)
  when the monitored metric improves. Early stopping after ``patience`` epochs without
  improvement; the best weights are restored at the end.
- Resume: if ``last.pt`` exists for the same run settings, training continues after the last
  finished epoch. Shuffling, augmentation and dropout are re-seeded from ``(seed, epoch)`` at
  the start of every epoch, so a resumed run follows the same path as an uninterrupted one.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ctfilter.evaluation.metrics import empty_removed_at_recall, pr_auc, pr_auc_empty
from ctfilter.models.cnn import set_train_mode
from ctfilter.utils.seed import seed_worker

MONITOR = "pr_auc_empty"  # higher is better


@dataclass
class TrainConfig:
    """Settings shared by every CNN run (one fixed budget for all models)."""

    epochs: int = 20
    patience: int = 5
    batch_size: int = 64
    eval_batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    num_workers: int = 2
    amp: bool = True
    seed: int = 42
    target_recall: float = 0.95
    freeze_backbone: bool = False


def pos_weight(labels) -> float:
    """``n_empty / n_non_empty`` for ``BCEWithLogitsLoss(pos_weight=...)``."""
    y = np.asarray(labels)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"need both classes in training data, got {n_pos} non-empty, {n_neg} empty"
        )
    return n_neg / n_pos


def make_optimizer(
    model: nn.Module, lr: float, weight_decay: float, range_lr: float | None = None
) -> torch.optim.AdamW:
    """AdamW over trainable parameters; weight decay only on weight matrices / kernels.

    Learned quantisation scales (parameters marked ``_qat_range``, see ``models/qat.py``) get
    their own group: learning rate ``range_lr`` (default ``lr``), no weight decay.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    ranges = [p for p in params if getattr(p, "_qat_range", False)]
    rest = [p for p in params if not getattr(p, "_qat_range", False)]
    groups = [
        {"params": [p for p in rest if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in rest if p.ndim <= 1], "weight_decay": 0.0},
    ]
    if ranges:
        groups.append({"params": ranges, "weight_decay": 0.0, "lr": range_lr or lr})
    return torch.optim.AdamW(groups, lr=lr)


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warm-up to 1, then cosine decay to 0 at ``total_steps``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _seed_epoch(seed: int, epoch: int) -> int:
    s = seed * 1000 + epoch
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s)  # also seeds CUDA
    return s


def make_loader(
    ds: Dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int, device: str
) -> DataLoader:
    """DataLoader with a seeded generator (shuffle order and worker seeds follow ``seed``)."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        pin_memory=device == "cuda",
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    ds: Dataset,
    device: str,
    batch_size: int = 256,
    num_workers: int = 2,
) -> np.ndarray:
    """Logits for every item of ``ds`` in dataset order (eval mode, float32).

    Scoring is always full precision: float16 logits would create ties exactly where the
    95%-recall threshold is chosen.
    """
    model.eval()
    out = np.empty(len(ds), dtype=np.float32)
    loader = make_loader(ds, batch_size, False, num_workers, 0, device)
    for x, _, idx in loader:
        z = model(x.to(device, non_blocking=True)).squeeze(1)
        out[idx.numpy()] = z.float().cpu().numpy()
    return out


def weighted_bce(y: np.ndarray, z: np.ndarray, pw: float) -> float:
    """Mean ``BCEWithLogits(pos_weight=pw)`` of logits ``z`` (float64, numerically stable)."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    log_sig = -np.logaddexp(0.0, -z)  # log sigmoid(z)
    log_one_minus = -np.logaddexp(0.0, z)  # log (1 - sigmoid(z))
    return float(np.mean(-(pw * y * log_sig + (1 - y) * log_one_minus)))


def _save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(
    model: nn.Module,
    train_ds: Dataset,
    val_ds: Dataset,
    cfg: TrainConfig,
    ckpt_dir: str | Path,
    device: str,
    run_key: dict[str, Any] | None = None,
    log=print,
    range_lr: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train with early stopping on validation PR-AUC (empty positive); resume if possible.

    ``run_key`` (e.g. arch, image size) is stored with the checkpoint together with ``cfg``;
    resuming with different settings raises instead of silently mixing runs.
    ``range_lr``: learning rate of learned quantisation scales (QAT; include it in ``run_key``).
    Returns the per-epoch history and a summary; ``model`` ends with the best weights.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    key = json.dumps({"cfg": asdict(cfg), "run": run_key or {}}, sort_keys=True, default=str)

    frozen_params = any(not p.requires_grad for p in model.parameters())
    if frozen_params != cfg.freeze_backbone:
        raise ValueError(
            f"cfg.freeze_backbone={cfg.freeze_backbone} but the model "
            f"{'has' if frozen_params else 'has no'} frozen parameters"
        )
    model.to(device)
    y_train = np.asarray(train_ds.labels)
    y_val = np.asarray(val_ds.labels).astype(int)
    pw = pos_weight(y_train)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay, range_lr)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    total, warmup = cfg.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, warmup, total)
    )
    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"epoch": 0, "history": [], "best": -math.inf, "best_epoch": None, "bad": 0}
    state["done"] = False
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["key"] != key:
            raise RuntimeError(
                f"{last_path} was written with different settings; delete {ckpt_dir} to restart"
            )
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        log(f"Resumed from {last_path} after epoch {state['epoch']} (done={state['done']})")

    while not state["done"] and state["epoch"] < cfg.epochs:
        epoch = state["epoch"]
        t0 = time.perf_counter()
        seed = _seed_epoch(cfg.seed, epoch)
        set_train_mode(model, cfg.freeze_backbone)
        loader = make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, seed, device)
        run_loss, n_seen = 0.0, 0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run_loss += loss.item() * len(y)
            n_seen += len(y)

        z = predict(model, val_ds, device, cfg.eval_batch_size, cfg.num_workers)
        row = {
            "epoch": epoch + 1,
            "train_loss": run_loss / n_seen,
            "val_loss": weighted_bce(y_val, z, pw),
            "val_pr_auc_empty": pr_auc_empty(y_val, z),
            "val_pr_auc": pr_auc(y_val, z),
            "val_empty_removed_at_recall": empty_removed_at_recall(y_val, z, cfg.target_recall),
            "lr_end": scheduler.get_last_lr()[0],
            "seconds": round(time.perf_counter() - t0, 1),
        }
        improved = row[f"val_{MONITOR}"] > state["best"]
        if improved:
            state.update(best=row[f"val_{MONITOR}"], best_epoch=epoch + 1, bad=0)
            _save(model.state_dict(), best_path)
        else:
            state["bad"] += 1
        row["best"] = improved
        state["history"].append(row)
        state["epoch"] = epoch + 1
        state["done"] = state["bad"] >= cfg.patience or state["epoch"] >= cfg.epochs
        _save(
            {
                "key": key,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "state": state,
            },
            last_path,
        )
        log(
            f"epoch {row['epoch']:>2}/{cfg.epochs} train_loss {row['train_loss']:.4f} "
            f"val_loss {row['val_loss']:.4f} val_pr_auc_empty {row['val_pr_auc_empty']:.4f} "
            f"val_empty_removed@{cfg.target_recall:.2f} {row['val_empty_removed_at_recall']:.4f} "
            f"({row['seconds']:.0f}s){' *' if improved else ''}"
        )

    if state["best_epoch"] is None:
        raise RuntimeError("no epoch finished; nothing to restore")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    history = pd.DataFrame(state["history"])
    summary = {
        "best_epoch": state["best_epoch"],
        f"best_val_{MONITOR}": state["best"],
        "epochs_run": state["epoch"],
        "early_stopped": state["bad"] >= cfg.patience and state["epoch"] < cfg.epochs,
        "pos_weight": pw,
        "steps_per_epoch": steps_per_epoch,
    }
    return history, summary
