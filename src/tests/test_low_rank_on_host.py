"""The card's low-rank kernels (runtime/cuda/low_rank.cu), run on the CPU against the
CPU's own code, which test_encodings_priors.py checks against `eigh`."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _priors

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]


@pytest.fixture(params=(40, 200), autouse=True)
def registers(request, monkeypatch):
    """Of every kernel, which decide the threads of a block: 40 leave the A40 room for
    128 threads a stretch of a row, 200 make the blocks of small matrices narrower."""
    monkeypatch.setenv("MRLANG_HOST_REGISTERS", str(request.param))


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    lib = card_on_host.library("low_rank", tmp_path_factory.mktemp("low_rank"))
    lib.mrlang_cuda_low_rank.restype = ctypes.c_char_p
    lib.mrlang_cuda_low_rank_derivative.restype = ctypes.c_char_p
    lib.mrlang_cuda_low_rank_room.restype = ctypes.c_int64
    return lib


@pytest.mark.parametrize(
    "shape, axes, joint, options",
    [
        ((3, 12, 10), (1, 2), None, dict(block=(4, 5))),
        ((4, 8, 9, 8), (1, 2, 3), None, dict(block=(4, 3, 4))),
        ((9, 8, 8), (1, 2), None, dict(block=4)),
        ((20, 8, 6), (1, 2), None, dict(block=2)),  # more frames than voxels
        ((2, 9, 12), (1, 2), None, dict(block=5, window=3)),
        ((12, 6, 9), (1, 2), None, dict(block=(2, 3), window=1)),
        ((2, 10, 11), (1, 2), None, dict(block=5, window=3)),
        ((3, 8, 70), (1, 2), None, dict(block=(4, 5), overlapping=True)),
        ((2, 2, 6, 6, 10), (2, 3, 4), (1,), dict(block=(3, 2, 5), overlapping=True)),
        ((9, 4, 8), (1, 2), None, dict(block=(2, 4), overlapping=True)),
        # two stretches of rows, two of columns
        ((4, 5, 70, 66), (1, 2, 3), None, dict(block=(2, 5, 8), overlapping=True)),
        # the planes in several turns
        ((2, 40, 6, 9), (1, 2, 3), None, dict(block=(3, 2, 4), overlapping=True)),
        ((4, 6, 12), (2,), (0,), dict(block=3, overlapping=True)),
        ((6, 4, 6), (1, 2), None, dict(block=2, overlapping=True)),  # grid by grid
        # sizes that the block does not divide
        ((3, 14, 11), (1, 2), None, dict(block=(5, 4))),
        ((2, 9, 11, 7), (1, 2, 3), None, dict(block=(4, 3, 2))),
        ((20, 7, 5), (1, 2), None, dict(block=2)),
        ((9, 13, 11), (1, 2), None, dict(block=5)),
        ((3, 9, 70), (1, 2), None, dict(block=(4, 8), overlapping=True)),
        ((3, 5, 200), (1, 2), None, dict(block=(4, 8), overlapping=True)),
    ],
)
def test_kernels(card, shape, axes, joint, options):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    prior = mr.priors.LocallyLowRank(axes, 1.0, joint, **options)
    block, _, _ = prior._grid(shape)
    window = prior._window()
    shifts = None if prior.overlapping else [1] * len(axes)
    want = x.clone()
    t = 0.5 * min(shape[0], 8) ** 0.5 + 1.0
    assert _priors._shrink_in_place(want, t, block, axes, joint, shifts, window)
    assert 0.05 < float(want.norm() / x.norm()) < 0.95
    table = _priors._low_rank_table(
        *(shape, "cpu", block, axes, joint, None, shifts, window)
    )
    room = torch.full(
        (card.mrlang_cuda_low_rank_room(len(shape), table, 0),),
        *(float("nan"),),
        dtype=torch.complex64,
    )
    at = [ctypes.c_void_p(v.data_ptr()) for v in (x, room)]
    error = card.mrlang_cuda_low_rank(
        *(at[0], len(shape), table, ctypes.c_float(t), at[1], None)
    )
    assert error is None
    assert float((x - want).norm() / want.norm()) < 1e-6


@pytest.mark.parametrize(
    "shape, axes, joint, options",
    [
        ((3, 8, 10), (1, 2), None, dict(block=(4, 5))),
        ((20, 8, 6), (1, 2), None, dict(block=2)),
        ((3, 8, 70), (1, 2), None, dict(block=(4, 5), overlapping=True)),
        ((2, 2, 6, 6, 10), (2, 3, 4), (1,), dict(block=(3, 2, 5), overlapping=True)),
        ((9, 4, 8), (1, 2), None, dict(block=(2, 4), overlapping=True)),
        ((6, 4, 6), (1, 2), None, dict(block=2, overlapping=True)),  # grid by grid
        # sizes that the block does not divide
        ((3, 14, 11), (1, 2), None, dict(block=(5, 4))),
        ((2, 9, 11, 7), (1, 2, 3), None, dict(block=(4, 3, 2))),
        ((20, 7, 5), (1, 2), None, dict(block=2)),
        ((9, 13, 11), (1, 2), None, dict(block=5)),
        ((3, 9, 70), (1, 2), None, dict(block=(4, 8), overlapping=True)),
        ((3, 5, 200), (1, 2), None, dict(block=(4, 8), overlapping=True)),
    ],
)
def test_derivative(card, shape, axes, joint, options):
    gen = torch.Generator().manual_seed(0)
    x, g = (torch.randn(shape, dtype=torch.complex64, generator=gen) for _ in range(2))
    prior = mr.priors.LocallyLowRank(axes, 1.0, joint, randshift=False, **options)
    window, t = prior._window(), torch.tensor(1.5, requires_grad=True)
    table = prior._table(shape, "cpu")
    leaf = x.clone().requires_grad_()
    out = _priors._LowRankStep.apply(leaf, t, table, window)
    want, slope = torch.autograd.grad(out, (leaf, t), g)
    size = card.mrlang_cuda_low_rank_room(len(shape), table, 1)
    room = torch.full((size,), float("nan"), dtype=torch.complex64)
    kept, again, total = x.clone(), g.clone(), ctypes.c_double(0.0)
    at = [ctypes.c_void_p(v.data_ptr()) for v in (x, g, room)]
    error = card.mrlang_cuda_low_rank_derivative(
        *(at[0], len(shape), table, ctypes.c_float(1.5), at[1]),
        *(ctypes.byref(total), at[2], None),
    )
    assert error is None and torch.equal(x, kept)
    assert float((g - want).norm() / want.norm()) < 1e-6
    assert abs(total.value - float(slope)) < 1e-5 * abs(float(slope))
    # A weight that is not learned: nobody asks for the slope.
    at[1] = ctypes.c_void_p(again.data_ptr())
    error = card.mrlang_cuda_low_rank_derivative(
        *(at[0], len(shape), table, ctypes.c_float(1.5), at[1]),
        *(None, at[2], None),
    )
    assert error is None and torch.equal(again, g)
