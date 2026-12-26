"""Kernels for transforms there and back with phases that follow from the place
(runtime/cuda/lines/turns.cuh, which the compiler writes the loads and stores
of): against the same steps one by one in torch."""

import ctypes
import math
import pathlib

import mrlang as mr
import pytest
import torch
from mrlang import _call
from mrlang._apply import _memref
from mrlang._linop import FFT, Ramp, resolved
from test_frontend import _host_line_kernel

SHAPE, ITEMS, COILS = (6, 10, 22), 3, 2
ODD = (6, 10, 21)  # a length that a card leaves to the plain kernel
KEEP, SPEND, ASK = 6, 8, 9  # mrlang_lines_tune
LEGS = {
    "one, innermost": [2],
    "one, outermost": [0],
    "outer ones together": [0, 1],
    "innermost between": [1, 2, 1],
    "a rotation": [2, 1, 0, 1, 2],
    "still at both ends": [2, 1, 0, 1, 2],
    "still in between": [2, 1, 0, 1, 2],
    "still": [2, 1, 0],
}
#: Those that move nothing, which a kernel leaves out.
STILL = {"still at both ends": [0, 4], "still in between": [1, 2], "still": [0, 1, 2]}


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
                for d, m in enumerate(shape[-3:])
            ]
            hi, lo = (n[a] for a in range(3) if a != axis)
            f = torch.fft.fftfreq(shape[lead + axis], dtype=torch.float64)
            f = f.reshape([-1 if a == axis else 1 for a in range(3)])
            each = p[..., j, :].reshape(*p.shape[:-2], 1, 1, 1, 3)
            by = each[..., 2] + lo * each[..., 0] + hi * each[..., 1]
            phase = torch.polar(torch.ones_like(by * f), -2 * math.pi * f * by)
            phase = phase.conj() if adjoint else phase
            x = torch.fft.fft(x.to(torch.complex128), dim=axis - 3) * phase
            x = torch.fft.ifft(x, dim=axis - 3)
        return x

    return A, steps


LANES = pathlib.Path(__file__).with_name("lanes_on_host.h")
#: What the kernel is compiled for: a processor, or a card, whose blocks are run
#: by one thread, or by as many as a card has, which meet where a card's do.
WAYS = {"processor": ["MRLANG_LINES_LIBRARY"], "card": [], "a thread a place": []}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("adjoint", [False, True], ids=["forward", "adjoint"])
@pytest.mark.parametrize("beside", ["alone", "phase", "coils", "items"])
@pytest.mark.parametrize("name", LEGS)
def test_legs_are_one_kernel(name, beside, adjoint, way, tmp_path):
    more = ()
    if way == "a thread a place":
        if (name, beside) not in (("a rotation", "coils"), ("a rotation", "items")):
            pytest.skip("slow, and the same passes as in a rotation")
        more = ("-include", str(LANES), "-pthread")
    axes, items = LEGS[name], beside == "items"
    image = ODD if way == "processor" else SHAPE
    shape = (ITEMS, *image) if items else image
    p = numbers(items, len(axes))
    p[..., STILL.get(name, []), :] = 0
    T, steps = product(shape, p, axes)
    A, before, after = T, None, None
    if beside == "phase":
        before = cplx(*image, seed=3)
        A = T @ mr.Multiply(before)
    elif beside == "coils":
        after = cplx(COILS, *image, seed=4)
        A = mr.Coils(after, image) @ T
    elif items:  # one image, a phase and numbers of its own for each of them
        before = cplx(ITEMS, *image, seed=5)
        A = T @ mr.Multiply(before, ishape=image)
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
    made = _host_line_kernel(A, tmp_path, define=WAYS[way], more=more)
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
    # What it says of itself, having done nothing; and one array for both.
    y = torch.full(A.oshape, 7 + 0j)
    assert tune(ASK, 1) == 0
    try:
        said = fn(*_memref(x), *given, *_memref(y))
    finally:
        tune(ASK, 0)
    assert (y == 7).all()
    if items and way != "processor":  # a card launches them one by one
        assert not said & 16
    else:
        assert said & 16 and said & _call.ADDS
        assert bool(said & _call.IN_PLACE) == (not items)
    if A.ishape == A.oshape:
        y = kept.clone()
        assert _rel(run(y, y), want) < 1e-6


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def test_a_card_leaves_an_odd_length_alone(tmp_path):
    A, _ = product(ODD, numbers(False, 2), [0, 2])
    made = _host_line_kernel(A, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    x, y = cplx(*ODD), torch.full(ODD, 7 + 0j)
    given = [a for w in weights for a in _memref(resolved(w))]
    assert fn(*_memref(x), *given, *_memref(y)) == 1 and bool((y == 7).all())
    fn.library.mrlang_lines_tune(ASK, 1)
    assert fn(*_memref(x), *given, *_memref(y)) == 1  # nor says it can do it


@pytest.mark.parametrize("spend", [False, True])
def test_a_kernel_behind_python_writes_over_what_nobody_reads(spend):
    """As the card's line kernels are called (``_call.Launch``): two kernels one after
    the other need one array, or none beside an input that nobody needs."""
    wrote = []

    def kernel(*args):
        x, y = args[0].value, args[2].value
        wrote.append((x, y))
        n = math.prod(SHAPE) * 2
        a, b = ((ctypes.c_float * n).from_address(p) for p in (x, y))
        for i in range(n):
            b[i] = 2 * a[i]

    kernel.in_place = lambda *args: True
    steps = [(kernel, [0, 0, 0, 0], 2, SHAPE)] * 2
    run = _call.Launch(steps, torch.complex64, torch.device("cpu")).run
    for _ in range(2):  # it is asked once
        x = cplx(*SHAPE)
        kept = x.clone()
        y = run(x, None, spend=spend)
        assert torch.equal(y, 4 * kept) and torch.equal(x, kept) == (not spend)
        assert wrote[-1][0] == wrote[-1][1] == y.data_ptr()
        assert (wrote[-2][0] == wrote[-2][1]) == spend


def test_what_is_no_leg_is_refused():
    p = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="last three axes"):
        Ramp((4, *SHAPE), p, axis=0)
    with pytest.raises(ValueError, match="double precision"):
        Ramp(SHAPE, p.float(), axis=0)
    with pytest.raises(ValueError, match="numbers are"):
        Ramp((4, *SHAPE), p[None], axis=1)
