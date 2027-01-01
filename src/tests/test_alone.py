"""Products on their own, outside a solve, with a pattern alike along an axis."""

import mrlang as mr
import pytest
import torch
from mrlang import priors

SHAPE = (10, 12, 14)


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def rand(*shape, seed=3):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def encoding(kind):
    """An encoding with a pattern alike along the first axis, and its image's shape."""
    maps, mask = cplx(3, *SHAPE), (rand(1, *SHAPE[1:]) > 0.4).float()
    shape, how = SHAPE, {"mask": mask}
    if kind in ("basis", "basis in bfloat16"):
        basis = torch.linalg.qr(cplx(6, 3))[0].mH
        how = {"mask": (rand(6, *mask.shape) > 0.5).float(), "basis": basis}
        shape = (3, *SHAPE)
    if kind.endswith("bfloat16"):
        how["storage"] = torch.bfloat16
    if kind == "kernels":
        maps = mr.CoilKernels(cplx(3, 4, 5, 6), SHAPE)
        F = mr.FFT(maps.oshape, (-3, -2, -1))
        return mr.Sampling(mask, F.oshape) @ F @ maps, shape
    A = mr.Sense(maps, **how)
    if kind == "phase":
        A = A @ mr.Diagonal(torch.polar(torch.ones(SHAPE), 6 * rand(*SHAPE)), SHAPE)
    return A, shape


def whole(op, x, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("MRLANG_PLACES", "0")
        return op(x)


@pytest.mark.parametrize("shared", [False, True])
def test_a_sum_of_shots_with_a_phase_each(shared):
    maps, shots = cplx(3, *SHAPE), []
    for i in range(3):
        mask = (rand(1, *SHAPE[1:], seed=i) > 0.4).float()
        turn = torch.polar(torch.ones(SHAPE), 6 * rand(*SHAPE, seed=9 + i))
        own = maps if shared else cplx(3, *SHAPE, seed=20 + i)
        shots.append(mr.Sense(own, mask=mask) @ mr.Diagonal(turn, SHAPE))
    x, N = cplx(*SHAPE), shots[0].N + shots[1].N + 0.5 * shots[2].N
    want = shots[0].H(shots[0](x)) + shots[1].H(shots[1](x))
    want += 0.5 * shots[2].H(shots[2](x))
    for _ in range(2):
        assert (N(x) - want).norm() < 1e-5 * want.norm()


def test_weights_written_into_are_seen(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "4")
    A, shape = encoding("mask")
    x = cplx(*shape)
    A.N(x)
    for f in A._factors():
        if type(f) is mr.Coils:
            f.weights.mul_(2)
    B, _ = encoding("mask")
    want = 4 * whole(B.N, x, monkeypatch)
    assert (A.N(x) - want).norm() < 1e-5 * want.norm()


def test_gradients_go_through(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "4")
    A, shape = encoding("basis")
    x, y = cplx(*shape).requires_grad_(), cplx(*shape, seed=9)
    (A.N(x).conj() * y).sum().real.backward()
    want = A.H(A(y))
    assert (x.grad - want).norm() < 1e-5 * want.norm()


@pytest.mark.parametrize("kind", ["mask", "basis"])
def test_a_solve_with_a_prior_of_ones_own(kind, monkeypatch):
    """Nobody knows what it looks at, so the solver has the image as it lies."""
    A, shape = encoding(kind)
    b = A.H(A(cplx(*shape)))
    own = priors.ImplicitPrior(lambda v, *_: v * 0.9)

    def solve():
        return mr.fista(A.N, b, own, iters=6, step=0.1)

    want = whole(lambda _: solve(), b, monkeypatch)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    assert (solve() - want).norm() < 1e-5 * want.norm()


def test_echo_planar_lines_with_a_field_map_run_as_they_are(monkeypatch):
    """They have a way of their own to go over places, with matrices beside the maps."""
    mask = (rand(1, SHAPE[1], 1) > 0.3).float()
    phase = torch.polar(torch.ones(SHAPE), 6 * rand(*SHAPE))
    A = mr.Sense(cplx(3, *SHAPE), mask=mask, phase=phase)
    times = 0.5 * (torch.arange(SHAPE[1]) - SHAPE[1] // 2)[:, None]
    A = mr.FieldCorrected(A, 0.02 * rand(*SHAPE), times)
    monkeypatch.setenv("MRLANG_PLACES", "3")
    x = cplx(*SHAPE)
    want = A.H(A(x))
    assert (A.N(x) - want).norm() < 1e-5 * want.norm()


@pytest.mark.parametrize("steps", [1, 8])
def test_plane_solve_skips_volume_weight_checks(monkeypatch, steps):
    from mrlang import _layout

    monkeypatch.setenv("MRLANG_PLACES", "1")
    shape = (12, 14)
    op = mr.Sense(cplx(3, *shape), mask=rand(*shape) > 0.4).N
    b = cplx(*shape)
    expected = mr.cg(lambda x: op(x), b, lam=0.1, iters=steps)

    def unexpected(*args):
        pytest.fail("a plane cannot be split into planes")

    monkeypatch.setattr(_layout, "_written", unexpected)
    assert _layout._flat(op) is None
    torch.testing.assert_close(mr.cg(op, b, lam=0.1, iters=steps), expected)
