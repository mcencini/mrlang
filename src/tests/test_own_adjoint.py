"""A product or a sum that is its own adjoint says so (``LinearOperator.H``), and keeps
its one kernel where a gradient applies the adjoint."""

import mrlang as mr
import pytest
import torch
from mrlang import _layout, _tape

G = torch.Generator()


def rand(*shape):
    return torch.rand(*shape, generator=G)


def cplx(*shape):
    return torch.randn(*shape, dtype=torch.complex64, generator=G)


@pytest.fixture(autouse=True)
def _seed():
    G.manual_seed(11)


def _cases():
    n = (6, 8)
    maps, F = mr.Coils(cplx(3, *n), n), mr.FFT((3, *n), (-2, -1))
    other = mr.Coils(cplx(3, *n), n)
    real, complex_ = mr.Diagonal(rand(*n), (3, *n)), mr.Diagonal(cplx(*n), (3, *n))
    N = maps.H @ F.H @ real @ F @ maps
    M = other.H @ F.H @ real @ F @ other
    lead = mr.FFT((3, *n), (0,))
    yield "normal", N, True
    yield "a complex function", maps.H @ F.H @ complex_ @ F @ maps, False
    yield "other maps", maps.H @ F.H @ real @ F @ other, False
    yield "another transform", F.H @ real @ lead, False
    yield "the same way twice", F @ real @ F, False
    yield "a real sum", 2.0 * N + 0.5 * M, True
    yield "a complex sum", N + 1j * M, False
    yield "blocks", mr.block_diag([N, M]), True
    yield "stacked", mr.stack([N, M]), False


@pytest.mark.parametrize("at", range(9))
def test_what_is_its_own_adjoint(at):
    name, A, own = list(_cases())[at]
    assert (A.H is A) == own, name
    x, y = cplx(*A.ishape), cplx(*A.oshape)
    left, right = torch.vdot(y.ravel(), A(x).ravel()), torch.vdot(
        A.H(y).ravel(), x.ravel()
    )
    assert abs(left - right) < 1e-4 * abs(left), name
    if own:
        apart = [(a, t) for a, t in getattr(A, "terms", ())]
        assert all(t.H is t for _, t in apart)


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("phased", [False, True])
def test_a_gradient_applies_the_kernel_of_the_forward_pass(rank, phased, monkeypatch):
    """In the order of the kernels, a few places at a time, it ran as five of them."""
    shape = (12, 16, 20)
    mask = (rand(*((5, 1) if rank else (1,)), *shape[1:]) < 0.5).float()
    basis = torch.linalg.qr(torch.randn(5, 3, generator=G))[0].T if rank else None
    A = mr.Sense(cplx(4, *shape), mask=mask, basis=basis)
    flat = _layout._flat(A.N)
    turn = torch.exp(1j * rand(*shape)) if phased else None
    for made in (flat.normal(), flat.lies(turn)):
        assert made.H is made
    seen, program = [], _tape.Compiled._program

    def look(self, op):
        made = program(self, op)
        seen.append(len(made.steps))
        return made

    monkeypatch.setattr(_tape.Compiled, "_program", look)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    b = A.H(A(cplx(*A.ishape))).requires_grad_()
    net = mr.Unrolled(mr.FISTABlock(mr.priors.L1(0.01)), 3)
    for p in net.parameters():
        p.requires_grad_(False)
    x = net(A.N, b)
    count = len(seen)
    x.abs().square().sum().backward()
    assert count and len(seen) > count
    if set(seen[:count]) == {1}:  # there is such a kernel here
        assert set(seen) == {1}
