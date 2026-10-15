"""Smoke tests: package imports, seeding is reproducible, hardware info is populated."""

import random

import numpy as np

import ctfilter
from ctfilter.utils.hardware import get_device, hardware_info
from ctfilter.utils.seed import DEFAULT_SEED, set_seed


def test_package_imports():
    assert ctfilter.__version__


def test_default_seed_is_42():
    assert DEFAULT_SEED == 42


def test_set_seed_reproducible():
    set_seed(42)
    a = (random.random(), np.random.rand(3))
    set_seed(42)
    b = (random.random(), np.random.rand(3))
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])


def test_set_seed_torch_reproducible():
    try:
        import torch
    except ImportError:
        return
    set_seed(42)
    x = torch.rand(4)
    set_seed(42)
    y = torch.rand(4)
    assert torch.equal(x, y)


def test_hardware_info_fields():
    info = hardware_info()
    for key in ("python", "cpu_model", "cpu_count", "device"):
        assert key in info
    assert get_device() in {"cuda", "mps", "cpu"}
