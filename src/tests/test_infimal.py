"""The Fourier steps of an infimal convolution in C++ against PyTorch's."""

import itertools

import mrlang as mr
import pytest
import torch
from mrlang import _native
from mrlang._infimal import Pair
from mrlang._linop import Gradient

SHAPES = (
    (1, 1),
    (9,),
    (7, 8),
    (1, 7, 8),
    (3, 1, 8, 6),
    (5, 1, 8, 1, 6),
    (2, 3, 6, 1, 4, 5),
)


def pairs(shape):
    for k in range(1, len(shape) + 1):
        for axes in itertools.combinations(range(len(shape)), k):
            first = Gradient(shape, axes, [1.0 + i for i in range(k)])
            yield Pair(shape, first, Gradient(shape, axes[-1:], [0.5]))
            yield Pair(shape, first, None)
    yield Pair(shape, None, None)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["N", "share", "rest"])
def test_the_step_is_that_of_pytorch(shape, kind):
    g = torch.Generator().manual_seed(0)
    b = torch.randn(shape, dtype=torch.complex64, generator=g)
    how = {"iters": 6, "tol": 0.0, "lam": 1.0}
    for pair in pairs(shape):
        op = getattr(pair, kind)
        there = _native.Program(op, _native.Pool([b, b.clone()]))
        assert there.native, op
        ours, theirs = mr.cg(op, b, **how), mr.cg(op._apply_native, b, **how)
        assert float((ours - theirs).norm() / theirs.norm()) < 2e-6, op
