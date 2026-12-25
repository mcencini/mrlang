"""Wavelet steps written as loops for a processor (LowerWavelet.cpp), compiled
here: the kernels that ship may be older than the source."""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))

import mrlang as mr  # noqa: E402
from mrlang import _apply, _runtime  # noqa: E402


@pytest.fixture(autouse=True)
def compiled_here(monkeypatch, tmp_path_factory):
    """No library that ships: every kernel is compiled, once for all tests."""
    cache = tmp_path_factory.getbasetemp() / "kernels"
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(cache))

    def kernel(text, even, kind, double=False, better=None, inside=None):
        _runtime.runtime(kind)
        fn = _runtime._jit(text, even, kind)
        fn.restype = None
        return fn

    monkeypatch.setattr(_apply, "kernel", kernel)


def steps(x, blocks, bank, transpose):
    """The sums of `mri.dwt`, one after the other."""
    x = x.clone()
    for axis, extents in reversed(blocks) if transpose else blocks:
        block = tuple(slice(0, n) for n in extents)
        n, taps = extents[axis], bank.shape[1]
        W = torch.zeros(n, n, dtype=x.dtype)
        for band in range(2):
            for k in range(n // 2):
                for j in range(taps):
                    W[band * (n // 2) + k, (2 * k + j) % n] += bank[band, j]
        part = torch.movedim(x[block], axis, -1)
        part = part @ (W if transpose else W.T)
        x[block] = torch.movedim(part, -1, axis)
    return x


@pytest.mark.parametrize("taps", [2, 3, 4, 6, 8, 12])
@pytest.mark.parametrize(
    "shape, axes",
    [
        ((9, 16, 20), (1, 2)),  # images enough for one to a thread
        ((2, 8, 24), (1, 2)),  # too few
        ((12, 8, 36), (0, 1, 2)),  # slices, then the axis through them
        ((24, 44), (0, 1)),
        ((40,), (0,)),
        ((8, 4, 3), (0, 1)),  # a last axis shorter than a register
    ],
)
def test_wavelet_steps_are_their_sums(shape, axes, taps):
    g = torch.Generator().manual_seed(taps)
    bank = torch.randn(2, taps, generator=g)
    blocks, factors, shared = [], [], {}
    for level in range(2):
        extents = tuple(n >> level if a in axes else n for a, n in enumerate(shape))
        for a in axes:
            blocks.append((a, extents))
            factors.insert(0, mr.Dwt(shape, a, extents, bank, shared))
    W = factors[0]
    for f in factors[1:]:
        W = W @ f
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    for op, transpose in ((W, False), (W.H, True)):
        want = steps(x, blocks, bank, transpose)
        kept = x.clone()
        assert float((op(x) - want).norm() / want.norm()) < 1e-5
        assert torch.equal(x, kept)


def test_a_wavelet_inside_a_product_writes_over_no_input():
    g = torch.Generator().manual_seed(1)
    shape = (10, 16, 24)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    w = torch.rand(shape, generator=g)
    W = mr.Wavelet(shape, (1, 2), 2, "db2")
    A = W.H @ mr.Diagonal(w, shape) @ W
    kept = x.clone()
    assert float((A(x) - W.H(w * W(x))).norm() / x.norm()) < 1e-6
    assert torch.equal(x, kept)


@pytest.mark.parametrize("name", ["haar", "db4"])
def test_a_wavelet_in_double_precision(name):
    shape = (9, 16, 24)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(shape, dtype=torch.complex128, generator=g)
    W = mr.Wavelet(shape, (1, 2), 2, name)
    c = W(x)
    assert c.dtype == x.dtype
    single = W(x.to(torch.complex64))
    assert 0 < float((c - single).norm() / x.norm()) < 1e-6
    assert float((W.H(c) - x).norm() / x.norm()) < 1e-6  # filters are single
