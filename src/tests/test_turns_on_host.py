"""Kernels for transforms there and back with phases that follow from the place
(runtime/cuda/lines/turns.cuh, which the compiler writes the loads and stores
of): against the same steps one by one in torch."""

import math

import mrlang as mr
import pytest
import torch
from mrlang._apply import _memref
from mrlang._linop import FFT, Ramp, resolved
from test_frontend import _host_line_kernel

SHAPE, ITEMS, COILS = (6, 10, 21), 3, 2
KEEP, SPEND = 6, 8  # mrlang_lines_tune
LEGS = {
    "one, innermost": [2],
    "one, outermost": [0],
    "outer ones together": [0, 1],
    "innermost between": [1, 2, 1],
    "a rotation": [2, 1, 0, 1, 2],
}


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def numbers(items, legs):
    g = torch.Generator().manual_seed(1)
    lead = (ITEMS,) if items else ()
    return 0.3 * torch.randn(*lead, legs, 3, dtype=torch.float64, generator=g)


def product(shape, p, axes):
    """The compiler's description, and what it says step by step."""
    lead, A = len(shape) - 3, None
    for j, axis in enumerate(axes):
        F = FFT(shape, axes=(lead + axis,), centred=False)
        leg = F.H @ Ramp(shape, p[..., j, :], lead + axis) @ F
        A = leg if A is None else leg @ A

    def steps(x, adjoint):
        order = list(enumerate(axes))
        for j, axis in reversed(order) if adjoint else order:
            n = [
                (torch.arange(m) - m // 2).reshape(
                    [-1 if a == d else 1 for a in range(3)]
                )
                for d, m in enumerate(SHAPE)
            ]
            hi, lo = (n[a] for a in range(3) if a != axis)
            f = torch.fft.fftfreq(SHAPE[axis], dtype=torch.float64)
            f = f.reshape([-1 if a == axis else 1 for a in range(3)])
            each = p[..., j, :].reshape(*p.shape[:-2], 1, 1, 1, 3)
            by = each[..., 2] + lo * each[..., 0] + hi * each[..., 1]
            phase = torch.polar(torch.ones_like(by * f), -2 * math.pi * f * by)
            phase = phase.conj() if adjoint else phase
            x = torch.fft.fft(x.to(torch.complex128), dim=axis - 3) * phase
            x = torch.fft.ifft(x, dim=axis - 3)
        return x

    return A, steps


@pytest.mark.parametrize("adjoint", [False, True], ids=["forward", "adjoint"])
@pytest.mark.parametrize("beside", ["alone", "phase", "coils", "items"])
@pytest.mark.parametrize("name", LEGS)
def test_legs_are_one_kernel(name, beside, adjoint, tmp_path):
    axes, items = LEGS[name], beside == "items"
    shape = (ITEMS, *SHAPE) if items else SHAPE
    T, steps = product(shape, numbers(items, len(axes)), axes)
    A, before, after = T, None, None
    if beside == "phase":
        before = cplx(*SHAPE, seed=3)
        A = T @ mr.Multiply(before)
    elif beside == "coils":
        after = cplx(COILS, *SHAPE, seed=4)
        A = mr.Coils(after, SHAPE) @ T
    elif items:  # one image, a phase and numbers of its own for each of them
        before = cplx(ITEMS, *SHAPE, seed=5)
        A = T @ mr.Multiply(before, ishape=SHAPE)
    A = A.H if adjoint else A
    x = cplx(*A.ishape, seed=2)
    if adjoint:
        want = x if after is None else (after.conj() * x).sum(0)
        want = steps(want, True)
        want = want if before is None else before.conj() * want
        want = want.sum(0) if items else want
    else:
        want = steps(x if before is None else before * x, False)
        want = want if after is None else after * want
    made = _host_line_kernel(A, tmp_path, define=["MRLANG_LINES_LIBRARY"])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    tune = fn.library.mrlang_lines_tune
    given = [a for w in weights for a in _memref(resolved(w))]

    def run(x, y):
        assert fn(*_memref(x), *given, *_memref(y)) == 0
        return y

    kept = x.clone()
    assert _rel(run(x, torch.full(A.oshape, 7 + 0j)), want) < 1e-6
    # Added to what is there; and with the input as its working memory.
    there = cplx(*A.oshape, seed=6)
    for spend in (0, 1):
        assert tune(SPEND, spend) == 0 and tune(KEEP, 1) == 0
        try:
            y = run(x, there.clone())
        finally:
            assert tune(SPEND, 0) == spend and tune(KEEP, 0) == 1
        assert _rel(y, there + want) < 1e-6
        assert spend or torch.equal(x, kept)


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def test_what_is_no_leg_is_refused():
    p = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="last three axes"):
        Ramp((4, *SHAPE), p, axis=0)
    with pytest.raises(ValueError, match="double precision"):
        Ramp(SHAPE, p.float(), axis=0)
    with pytest.raises(ValueError, match="numbers are"):
        Ramp((4, *SHAPE), p[None], axis=1)
