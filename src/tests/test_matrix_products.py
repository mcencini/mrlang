"""One matrix along an axis, against ``einsum``: every way the kernels have."""

import mrlang as mr
import pytest
import torch
from mrlang._linop import Matrices

# Shape, axis, sums, axes behind the last ones the matrix varies along: whole
# registers and parts of one, more terms than a block holds, and odd rests.
CASES = [
    ((7, 33), 1, 20, 0),
    ((37, 600), 1, 37, 0),
    ((3, 50), 1, 16, 0),
    ((9, 5), 1, 3, 0),
    ((5, 9, 21), 1, 6, 0),
    ((5, 9, 3, 40), 1, 4, 0),
    ((5, 9, 3, 40), 1, 7, 1),
    ((5, 9, 3, 40), 1, 7, 2),
    ((2, 9, 40), 1, 5, 1),
    ((20, 70, 17), 1, 35, 1),
    ((20, 4, 3), 1, 4, 1),
    ((11, 17), 0, 5, 0),
    ((11, 17), 0, 5, 1),
]


def random(*shape):
    return torch.randn(shape, dtype=torch.complex64)


def run(A, x):
    try:
        return A(x)
    except mr.MissingKernel:
        pytest.skip("no shipped kernel for this product (runs with MRLANG_JIT=1)")


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("shape, axis, sums, varies", CASES)
def test_a_matrix_along_an_axis_is_the_sum_it_stands_for(
    shape, axis, sums, varies, real
):
    behind = shape[len(shape) - varies :]
    W = random(sums, shape[axis], *behind)
    W = W.real.contiguous() if real else W
    letters = "abcd"[: len(shape)]
    out = letters.replace(letters[axis], "z")
    entry = "z" + letters[axis] + letters[len(shape) - varies :]
    before, x = random(*shape), random(*shape)
    A = mr.Mix(W, shape, axis=axis) @ mr.Diagonal(before)
    W = W.to(torch.complex64)
    want = torch.einsum(f"{entry},{letters}->{out}", W, before * x)
    assert (run(A, x) - want).norm() < 2e-6 * want.norm()
    y = random(*want.shape)
    want = before.conj() * torch.einsum(f"{entry},{out}->{letters}", W.conj(), y)
    assert (run(A.H, y) - want).norm() < 2e-6 * want.norm()


def test_coil_maps_and_a_matrix_for_every_place_are_one_kernel():
    maps, G, x = random(6, 21, 3, 20), random(9, 21, 3, 20), random(21, 3, 20)
    A = mr.Mix(G, maps.shape, axis=1) @ mr.Coils(maps, x.shape)
    want = torch.einsum("lyzx,cyzx,yzx->clzx", G, maps, x)
    assert (run(A, x) - want).norm() < 2e-6 * want.norm()
    back = torch.einsum("lyzx,cyzx,clzx->yzx", G.conj(), maps.conj(), want)
    assert (run(A.N, x) - back).norm() < 2e-6 * back.norm()


@pytest.mark.parametrize(
    "shape, axis, over, sums, varies",
    [
        ((3, 2, 5, 9, 40), 3, 1, 12, 1),  # an echo train at a place (_line_times.py)
        ((3, 2, 5, 9, 40), 3, 2, 7, 0),
        ((6, 21, 17), 1, 1, 8, 1),
        ((6, 21, 17), 1, 1, 37, 0),
        ((4, 5, 33), 2, 2, 6, 0),
        ((1, 21, 17), 1, 1, 16, 1),
        ((3, 40), 1, 1, 5, 0),
    ],
)
def test_a_matrix_for_every_place_before_its_axis(shape, axis, over, sums, varies):
    lead, behind = shape[axis - over : axis], shape[len(shape) - varies :]
    W, before = random(*lead, sums, shape[axis], *behind), random(*shape)
    letters = "abcde"[: len(shape)]
    entry = letters[axis - over : axis] + "z" + letters[axis]
    entry += letters[len(shape) - varies :]
    out = letters.replace(letters[axis], "z")
    x = random(*shape)
    A = Matrices(W, shape, axis, over) @ mr.Diagonal(before)
    want = torch.einsum(f"{entry},{letters}->{out}", W, before * x)
    assert (run(A, x) - want).norm() < 2e-6 * want.norm()
    back = torch.einsum(f"{entry},{out}->{letters}", W.conj(), want) * before.conj()
    assert (run(A.H, want) - back).norm() < 2e-6 * back.norm()
    assert (run(A.N, x) - back).norm() < 2e-6 * back.norm()  # no rule reads it as a Mix


def test_matrices_that_do_not_fit_are_refused():
    for shape, axis, over in [((5, 9, 4), 1, 2), ((4, 9, 4), 1, 1), ((5, 8, 4), 1, 1)]:
        with pytest.raises(ValueError, match="do not apply"):
            Matrices(random(5, 3, 9), shape, axis, over)
