"""Numerical and eligibility checks for oneDNN temporal analysis."""

import shutil
from ctypes.util import find_library
from pathlib import Path

import pytest
import torch

from bench.subspace_arithmetic import (
    Native,
    channels,
    decision,
    errors,
    library,
    phantom,
    rate,
)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    caps = getattr(torch.cpu, "get_capabilities", lambda: {})()
    if not (
        caps.get("avx512_bf16")
        and shutil.which("g++")
        and (find_library("dnnl") or "").startswith("libdnnl.so.3")
        and (Path(torch.__file__).parent / "include/oneapi/dnnl/dnnl.hpp").exists()
    ):
        pytest.skip("needs AVX512 BF16, g++ and oneDNN 3")
    return library(tmp_path_factory.mktemp("arithmetic"))


def test_native_wide_accumulation(lib):
    # Both terms are exactly representable. Their sum needs a wider accumulator.
    u = torch.zeros(8, 64)
    u[:, 0] = 1
    u[:, -1] = 2**-10
    x = torch.full((64, 513), 1 - 2j, dtype=torch.complex64)
    op = Native(lib, u, 513)
    y = op(x)
    torch.testing.assert_close(y, x[:8] * (1 + 2**-10), rtol=0, atol=0)
    assert (channels(y).bfloat16().float() != channels(y)).all()
    # Opposing echoes collapse under BF16, even with full precision accumulation.
    u[:, -1] = -1
    x[-1] += 2**-10
    assert not Native(lib, u, 513)(x).count_nonzero()
    assert Native(lib, u, 513, bf16=False)(x).real.eq(-(2**-10)).all()


def test_odd_shape_and_phase(lib):
    w, x, t, r = phantom(67, 8, 513)
    y = Native(lib, w, 513)(x)
    u = w.bfloat16().double()
    z = torch.view_as_complex(torch.view_as_real(x).bfloat16().double())
    rounded = u.cdouble() @ z
    torch.testing.assert_close(y.cdouble(), rounded, atol=5e-6, rtol=5e-6)
    ref = w.cdouble() @ x.cdouble()
    metrics = errors(w, t, r, y, ref, rate(w, ref, t))
    assert 1e-4 < metrics["relative"] < 0.002
    assert metrics["rate_drift"] < 0.004


def test_bad_proposals(lib):
    w, x, t, r = phantom(64, 8, 513)
    op = Native(lib, w, 513)
    for bad in (x.conj(), x[:, :-1], x.real, x.clone().requires_grad_()):
        with pytest.raises(ValueError, match="complex64"):
            op(bad)
    with torch.autograd.forward_ad.dual_level():
        with pytest.raises(ValueError, match="complex64"):
            op(torch.autograd.forward_ad.make_dual(x, x))
    with pytest.raises(ValueError, match="packed"):
        op.product(channels(x))
    with pytest.raises(ValueError, match="fixed finite"):
        Native(lib, w.requires_grad_(), 513)
    with pytest.raises(ArithmeticError, match="out of range"):
        Native(lib, torch.full_like(w, torch.finfo(torch.float32).max), 513)
    with pytest.raises(ArithmeticError, match="nonfinite"):
        errors(w, t, r, op(x * float("inf")), None, None)
    with pytest.raises(ArithmeticError, match="invalid log"):
        errors(w, t, r, op(x * 0), None, None)


def test_screen_requires_both_metrics():
    stats = {
        "full": dict(relative=1e-6, rate_drift=1e-6, median_ms=2),
        "approx": dict(relative=1e-3, rate_drift=2e-3, median_ms=1),
    }
    assert decision(stats, 0.001, 0.002)["fastest"] == "approx"
    assert decision(stats, 0.0001, 0.002)["fastest"] == "full"
    assert decision(stats, 0.001, 0.001)["fastest"] == "full"
    assert decision(stats, 0.0, 0.0)["fastest"] is None
