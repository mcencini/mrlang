"""The card's levels in one pass (runtime/cuda/wavelet.cu), run on the CPU against
the steps along one axis after the other."""

import ctypes

import card_on_host
import pytest
import torch
from mrlang._solvers import soft_threshold
from mrlang._wavelet import AnyWavelet

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    lib = card_on_host.library("wavelet", tmp_path_factory.mktemp("wavelet"))
    return lib.mrlang_cuda_wavelet_levels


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
            *(ctypes.c_float(threshold), there, again, None),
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
    assert step(at, at, 1, n, n, None, *steps, ctypes.c_float(0.1), 1, 1, None) == 2
