"""Wavelet steps written as loops for a processor (LowerWavelet.cpp), compiled
here: the kernels that ship may be older than the source."""

import ctypes
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))

import mrlang as mr  # noqa: E402
from mrlang import _apply, _compile, _runtime  # noqa: E402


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


ZERO, MIRROR, PERIODIC = 0, 2, 4


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    """The functions of runtime/cpu/wavelet.cpp, for one line or 8 beside each
    other: ``(what, lie, x, n, high, filters, edges)`` works on ``x`` in place."""
    out, level = tmp_path_factory.mktemp("lines") / "lines.so", _runtime.cpu_level()
    _compile.build_library([(_compile.WAVELET_LINES, False)], "cpu", out, (level,))
    _runtime.runtime("cpu")
    lib = ctypes.CDLL(str(_compile.leveled(out, level)))
    kinds = [ctypes.c_void_p, *[ctypes.c_int64] * 4, ctypes.c_void_p]
    kinds += [ctypes.c_int64] * 2 + [ctypes.c_void_p]

    def run(what, lie, x, n, high, filters, edges):
        fn = getattr(lib, f"mrlang_wavelet_{what}_{lie}")
        fn.restype, fn.argtypes = None, kinds
        taps = filters.shape[1]
        work = torch.full(((n + 5 * taps + 16) * 16,), float("nan"))
        stride, reals = 2 * x.stride(0), 2 * x[0].numel()
        fn(x.data_ptr(), stride, n, high, reals, filters.data_ptr(), taps, edges,
           work.data_ptr())  # fmt: skip

    return run


def splitting(n, high, filters, edges):
    """The matrix of a split, from the formula of runtime/wavelet.h."""
    taps = filters.shape[1]
    m = n // 2 if edges == PERIODIC else (n + taps - 1) // 2
    W = torch.zeros(high + m, n)
    for j in range(m):
        for r in range(taps):
            i = 2 * j + 1 - r
            if edges == PERIODIC:
                i %= n
            elif edges == MIRROR and not 0 <= i < n:
                i = -1 - i if i < 0 else 2 * n - 1 - i
            if 0 <= i < n:
                W[j, i] += filters[0, r]
                W[high + j, i] += filters[1, r]
    return W


@pytest.mark.parametrize("lie, beside", [("along", 1), ("partly", 5), ("across", 8)])
@pytest.mark.parametrize("edges", [ZERO, MIRROR, PERIODIC])
@pytest.mark.parametrize("taps", [2, 4, 6, 8, 10])
def test_lines_of_any_size_and_edge(lines, lie, beside, edges, taps):
    g = torch.Generator().manual_seed(taps)
    filters = torch.randn(2, taps, generator=g)
    for n in (10, 16, 37, 64):
        if edges == PERIODIC and n % 2:
            continue
        m = n // 2 if edges == PERIODIC else (n + taps - 1) // 2
        high = m if edges == PERIODIC else m + 3  # a gap between the bands
        W = splitting(n, high, filters, edges).to(torch.complex64)
        room = high + m + 1
        x = torch.randn(room, beside, dtype=torch.complex64, generator=g)
        c = x.clone()
        lines("split", lie, c, n, high, filters, edges)
        assert torch.allclose(c[:-1], W @ x[:n], atol=1e-5)
        assert torch.equal(c[-1], x[-1])
        back = x.clone()
        lines("join", lie, back, n, high, filters, edges)
        assert torch.allclose(back[:n], W.T @ x[:-1], atol=1e-5)
        assert torch.equal(back[-1], x[-1])
