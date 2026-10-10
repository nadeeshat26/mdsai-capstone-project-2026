"""Global seeding for reproducible runs (seed 42 everywhere by default)."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """Seed Python, NumPy and (if installed) PyTorch.

    Args:
        seed: The seed value.
        deterministic: If True, request deterministic cuDNN/PyTorch kernels.
            This can slow GPU training slightly; ops without a deterministic
            implementation only emit a warning (``warn_only=True``).

    Returns:
        The seed that was set.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Required by some CUDA ops (cuBLAS) for determinism.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def seed_worker(worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn`` that derives per-worker seeds from torch's seed."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
