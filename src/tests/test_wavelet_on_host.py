"""The card's levels in one pass (runtime/cuda/wavelet.cu), run on the CPU against
the steps along one axis after the other."""

import contextlib
import ctypes
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _apply, _wavelet
from mrlang._solvers import soft_threshold
from mrlang._wavelet import AnyWavelet


def rel(a, b):
    return float((a - b).norm() / b.norm())


pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return card_on_host.library("wavelet", tmp_path_factory.mktemp("wavelet"))


@pytest.fixture(scope="module")
def step(library):
    return library.mrlang_cuda_wavelet_levels


def on_a_card(m, **entries):
    """What ``AnyWavelet`` asks a card for, answered by ``entries``."""
    module = types.SimpleNamespace(**entries)
    m.setattr(_wavelet, "wavelet_library", lambda kind: module)
    m.setattr(_wavelet, "_card", lambda t: True)
    m.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    stream = types.SimpleNamespace(cuda_stream=0)
    m.setattr(torch.cuda, "current_stream", lambda: stream)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize(
    "shape, axes, family, edges, levels",
    [
        ((2, 40, 34, 27), (1, 2, 3), "dau2", "mirror", None),
        ((40, 33, 3), (0, 1), "db4", "mirror", None),
        ((16, 32, 2, 40), (0, 1, 3), "dau2", "periodic", None),
        ((33, 200), (0, 1), "haar", "mirror", None),  # the last levels: one axis
        ((60, 20, 17), (0, 1, 2), "cdf44", "mirror", None),
        ((20, 34), (0, 1), "dau2", "mirror", 1),
    ],
)
def test_a_level_in_one_pass(step, shape, axes, family, edges, levels, joint):
    W = AnyWavelet(shape, axes, levels, family, edges=edges)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    shift = [3 + a if a in axes else 0 for a in range(len(shape))]
    t, every = 0.7, tuple(range(len(shape)))
    c = soft_threshold(W(torch.roll(x, shift, every)), t, ())
    want = torch.roll(W.inverse(c), [-s for s in shift], every)

    def sizes(v):
        return (ctypes.c_int64 * len(v))(*v)

    a = x.clone()
    c = torch.full(W.oshape, float("nan"), dtype=torch.complex64)  # gaps stay
    modes = (ctypes.c_int32 * 2)(*W.modes)

    def run(threshold, there, again):
        error = step(
            *(ctypes.c_void_p(v.data_ptr()) for v in (a, c)),
            *(len(shape), sizes(shape), sizes(W.oshape), sizes(shift)),
            *(W.steps, ctypes.c_int64(len(W.steps)), W.filters, W.taps, modes),
            *(ctypes.c_float(threshold), there, again, None, None),
        )
        assert error == 0

    if joint:  # the threshold in between is the caller's
        run(0.0, 1, 0)
        c.copy_(soft_threshold(c, t, ()))
        run(0.0, 0, 1)
    else:
        run(t, 1, 1)
    assert float((a - want).norm() / want.norm()) < 1e-6


def test_what_is_left_to_the_steps_along_one_axis(step):
    W = AnyWavelet((64,), (0,))
    a = torch.zeros(64, dtype=torch.complex64)
    n = (ctypes.c_int64 * 1)(64)
    modes = (ctypes.c_int32 * 2)(*W.modes)
    at = ctypes.c_void_p(a.data_ptr())
    steps = W.steps, ctypes.c_int64(len(W.steps)), W.filters, W.taps, modes
    assert (
        step(at, at, 1, n, n, None, *steps, ctypes.c_float(0.1), 1, 1, None, None) == 2
    )


@pytest.mark.parametrize(
    "shape, axes, edges",
    [
        ((2, 40, 32, 24), (1, 2, 3), "mirror"),
        ((2, 40, 32, 24), (1, 2, 3), "periodic"),
        ((3, 101, 75), (1, 2), "mirror"),  # gaps inside the finest low band
    ],
)
def test_single_transforms(step, shape, axes, edges, monkeypatch):
    """What ``AnyWavelet`` hands to the card, for all four of its maps."""
    W = AnyWavelet(shape, axes, edges=edges)
    x = torch.randn(W.ishape, dtype=torch.complex64)
    c = torch.randn(W.oshape, dtype=torch.complex64)
    kept = x.clone(), c.clone()
    ran = []

    def through(op, v):
        want = op(v)
        image, bands = (want, v.clone()) if op.adjoint else (v, torch.zeros_like(want))
        image = torch.empty_like(image) if op.adjoint else image

        def call(*given):
            ran.append(step(*given[:-1], None))
            return ran[-1]

        room = (
            None if op.adjoint else torch.empty(2 * W(x).numel(), dtype=torch.complex64)
        )
        with monkeypatch.context() as m:
            on_a_card(m, mrlang_cuda_wavelet_levels=call)
            done = op._levels(image, bands, op.adjoint, room)
        if done:
            assert rel(image if op.adjoint else bands, want) < 1e-6
        return done

    assert through(W, x) and through(W.inverse, c) and through(W.inverse.H, x)
    # The transpose of mirrored edges stays with the steps along one axis.
    assert through(W.H, c) == (edges == "periodic")
    assert not any(ran)
    assert torch.equal(x, kept[0]) and torch.equal(c, kept[1])


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4"])
@pytest.mark.parametrize(
    "shape, axes, levels",
    [((3, 64, 48), (1, 2), 3), ((40, 32, 48), (0, 1, 2), 2), ((48, 2, 64), (0, 2), 1)],
)
def test_the_compilers_transform(library, shape, axes, levels, wavelet, monkeypatch):
    """``mr.Wavelet`` in the passes of the card's module, there and back."""
    W = mr.Wavelet(shape, axes, levels, wavelet)
    g = torch.Generator().manual_seed(4)
    x, c = (torch.randn(shape, dtype=torch.complex64, generator=g) for _ in range(2))
    want, back, kept = W(x), W.H(c), c.clone()
    entry = library.mrlang_cuda_wavelet_aligned
    calls = {"mrlang_cuda_wavelet_aligned": lambda *given: entry(*given[:-1], None)}
    on_a_card(monkeypatch, **calls)
    D = mr.Diagonal(torch.rand(shape), shape)
    for op, count in ((W, 1), (W.H, 1), (W.H @ D @ W, 2)):
        steps = _apply._wavelets(op._factors())
        assert sum(isinstance(f, _wavelet.Levels) for f in steps) == count
        assert len(steps) == 2 * count - 1
    (there,), (home,) = (_apply._wavelets(op._factors()) for op in (W, W.H))
    assert rel(there._apply_native(x), want) < 1e-6
    assert rel(home._apply_native(c), back) < 1e-6 and torch.equal(c, kept)


def test_an_older_module_leaves_the_compilers_transform_alone(monkeypatch):
    on_a_card(monkeypatch, mrlang_cuda_wavelet_levels=None)
    assert mr.Wavelet.at_once(mr.Wavelet((64, 64))._factors()[0]) is None
