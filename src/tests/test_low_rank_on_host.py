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


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    lib = card_on_host.library("low_rank", tmp_path_factory.mktemp("low_rank"))
    lib.mrlang_cuda_low_rank.restype = ctypes.c_char_p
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
        ((3, 8, 70), (1, 2), None, dict(block=(4, 5), overlapping=True)),
        ((2, 2, 6, 6, 10), (2, 3, 4), (1,), dict(block=(3, 2, 5), overlapping=True)),
        ((9, 4, 8), (1, 2), None, dict(block=(2, 4), overlapping=True)),
        ((4, 6, 12), (2,), (0,), dict(block=3, overlapping=True)),
        ((6, 4, 6), (1, 2), None, dict(block=2, overlapping=True)),  # grid by grid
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
        (card.mrlang_cuda_low_rank_room(len(shape), table),),
        *(float("nan"),),
        dtype=torch.complex64,
    )
    at = [ctypes.c_void_p(v.data_ptr()) for v in (x, room)]
    error = card.mrlang_cuda_low_rank(
        *(at[0], len(shape), table, ctypes.c_float(t), at[1], None)
    )
    assert error is None
    assert float((x - want).norm() / want.norm()) < 1e-6
