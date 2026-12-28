"""Rearranging operators and convolution, against their matrices."""

import mrlang as mr
import pytest
import torch
from mrlang._shape import Permute
from test_algebra import DEVICES, check, cplx, matrix, rel


def indices(shape, move, device):
    """The matrix of an operator that only moves entries, from what ``move``
    does to their numbers."""
    n = int(torch.tensor(shape).prod())
    where = move(torch.arange(n).reshape(shape)).flatten()
    return torch.eye(n, dtype=torch.complex64, device=device)[where.to(device)]


@pytest.mark.parametrize("device", DEVICES)
def test_operators_that_move_entries(device):
    shape = (3, 4, 5)
    for op, move in (
        (mr.Permute(shape, (2, 0, 1)), lambda x: x.permute(2, 0, 1)),
        (mr.Permute(shape, (0, 2, 1)), lambda x: x.permute(0, 2, 1)),
        (mr.Reshape((6, 10), shape), lambda x: x.reshape(6, 10)),
        (mr.Extract((1, 0, 2), (2, 4, 3), shape), lambda x: x[1:3, :, 2:]),
        (mr.Roll(shape, 2, 1), lambda x: x.roll(2, 1)),
        (mr.Roll(shape, 2, 2, "symmetric"), lambda x: x[..., [1, 0, 0, 1, 2]]),
        (mr.Roll(shape, -2, 2, "reflect"), lambda x: x[..., [2, 3, 4, 3, 2]]),
    ):
        check(op, indices(shape, move, device), device)
    F = mr.FFT(shape, (-2, -1))
    full, rows = matrix(F, device), torch.arange(60).reshape(shape)
    for key in (1, -1, (slice(None), 2), (slice(1, 3), ..., slice(0, 2))):
        check(F[key], full[rows[key].flatten().to(device)], device)
        assert F[key].oshape == tuple(rows[key].shape)


def test_what_cancels():
    P, R = mr.Permute((3, 4, 5), (2, 0, 1)), mr.Roll((3, 4, 5), 2, 1)
    for op in (P.H @ P, P @ P.H, R.N, R @ mr.Roll((3, 4, 5), -2, 1)):
        assert isinstance(op, mr.Identity)
    F = mr.FFT((3, 4, 5), (-1,))
    assert (F.H @ R.H @ R @ F).plan().count("copy") == 0
    assert F[...] is F


def test_moves_between_weights_that_are_conjugated():
    w = torch.randn(4, 6, dtype=torch.complex64)
    turn, W = Permute((4, 6), (1, 0)), mr.Diagonal(w, (4, 6))
    op = turn.H @ mr.Diagonal(w.T.contiguous(), (6, 4)).H @ turn
    x = torch.randn(4, 6, dtype=torch.complex64)
    torch.testing.assert_close(op(x), W.H(x))
    torch.testing.assert_close((turn @ W.H @ turn.H)(x.T), W.H(x).T)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["wrap", "same", "valid", "full"])
def test_convolution(device, mode):
    kernel, n = cplx(2, 3, seed=5), (5, 6)
    # The full convolution, entry by entry; the others are cut from it.
    full = torch.zeros(6, 8, 5, 6, dtype=torch.complex64)
    for i in range(2):
        for j in range(3):
            for a in range(5):
                for b in range(6):
                    full[a + i, b + j, a, b] = kernel[i, j]
    if mode == "same":  # symmetric: from (w - 1) // 2 on
        full = full[0:5, 1:7]
    elif mode == "valid":
        full = full[1:5, 2:6]
    elif mode == "wrap":
        full[0] += full[5]
        full[:, :2] += full[:, 6:]
        full = full[:5, :6].roll(-1, 1)
    A = mr.Convolve(kernel.to(device), n, (0, 1), mode)
    check(A, full.reshape(-1, 30).to(device), device)


@pytest.mark.parametrize("device", DEVICES)
def test_moves_in_slabs(device):
    shape = (6, 8, 10)
    D = mr.Diagonal(cplx(*shape, seed=1).to(device))
    x = cplx(*shape, seed=2).to(device)
    for op in (
        mr.Permute(shape, (0, 2, 1)),
        mr.Extract((0, 1, 2), (6, 4, 5), shape),
        mr.Roll(shape, 3, 2),
        mr.Roll(shape, -3, 1, "reflect"),
        mr.Convolve(cplx(1, 3, 3).to(device), shape, (1, 2)),
    ):
        A = op @ D
        want, y = A(x), cplx(*A.oshape, seed=3).to(device)
        back = A.H(y)
        with mr.memory(slab=2):
            B = op @ mr.Diagonal(D.weights)
            assert rel(B(x), want) < 1e-6 and rel(B.H(y), back) < 1e-6
            assert "slab" in B.plan(device)


def test_results_are_the_callers_own():
    """A solver works in place on what an operator returns."""
    x = cplx(4, 1, 5)
    for op in (
        mr.Permute((4, 1, 5), (0, 1, 2)),
        mr.Permute((4, 1, 5), (1, 0, 2)),
        mr.Reshape((20,), (4, 1, 5)),
        mr.Extract((0, 0, 0), (4, 1, 5), (4, 1, 5)),
        mr.Roll((4, 1, 5), 0),
    ):
        kept = x.clone()
        op(x).zero_()
        op.H(op(x)).zero_()
        assert torch.equal(x, kept), op


def test_what_is_refused():
    k, s = cplx(3, 3), (8, 8)
    for bad in (
        lambda: mr.Permute((3, 4), (0, 0)),
        lambda: mr.Permute((3, 4), (0, 2)),
        lambda: mr.Reshape((5,), (3, 4)),
        lambda: mr.Extract((3,), (4,), (6,)),
        lambda: mr.Extract((-1,), (4,), (6,)),
        lambda: mr.Extract((0,), (4,), (6, 6)),
        lambda: mr.Roll((4,), 1, 1),
        lambda: mr.Roll((4,), 1, 0, "mirror"),
        lambda: mr.Roll((4,), 4, 0, "reflect"),
        lambda: mr.Convolve(k, s, (0, 1), "circular"),
        lambda: mr.Convolve(k, s, (0, 1), "full", "symmetric"),
        lambda: mr.Convolve(k, s, (0, 0)),
        lambda: mr.Convolve(k, s, 0),
        lambda: mr.Convolve(cplx(3), s, 0),
        lambda: mr.Convolve(cplx(9, 9), s, (0, 1), "wrap"),
        lambda: mr.Convolve(cplx(9, 9), s, (0, 1), "valid"),
    ):
        with pytest.raises(ValueError):
            bad()
    F = mr.FFT(s, 0)
    for key in (8, slice(0, 8, 2), slice(3, 3), (0, 0, 0), (..., ...), "x", True):
        with pytest.raises(IndexError):
            F[key]
    with pytest.raises(TypeError):
        iter(F)
