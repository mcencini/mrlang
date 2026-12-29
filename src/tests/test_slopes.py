"""The derivative of a prior's step in the solvers' own C++, against PyTorch's."""

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _native
from mrlang import priors as P

SHAPE = (3, 24, 18)
PRIORS = {
    "wavelet": lambda **k: P.Wavelet((-2, -1), 0.05, **k),
    "joint wavelet": lambda **k: P.Wavelet((-2, -1), 0.08, (0,), **k),
    "periodic": lambda **k: P.Wavelet((-2, -1), 0.05, edges="periodic", **k),
    "cdf44": lambda **k: P.Wavelet((-2, -1), 0.05, family="cdf44", **k),
    "low rank": lambda **k: P.LocallyLowRank((-2, -1), 0.05, block=6, **k),
    "every block": lambda: P.LocallyLowRank((-2, -1), 0.05, block=4, overlapping=True),
    "cosines": lambda **k: P.LocallySparse((-2, -1), 0.05, block=6, **k),
    "mean": lambda **k: P.Average(
        P.Wavelet((-2, -1), 0.04, **k), P.LocallySparse((-2, -1), 0.04, block=6, **k)
    ),
    "mean with soft": lambda **k: P.Average(P.Wavelet((-2, -1), 0.05, **k), P.L1(0.01)),
}


def problem():
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(4, *SHAPE, dtype=torch.complex64, generator=g)
    maps /= maps.abs().square().sum(0).sqrt()
    A = mr.Sense(maps, mask=torch.rand(SHAPE[1:], generator=g) < 0.6)
    x, v = torch.randn(2, *SHAPE, dtype=torch.complex64, generator=g)
    return A.N, A.N(x), v


def solved(solver, N, b, prior):
    if solver == "fista":
        return mr.fista(N, b, prior, step=0.9, iters=12)
    return mr.admm(N, b, prior, rho=0.3, iters=12, cg_iters=5, cg_tol=0.0)


def both(solver, prior):
    """The gradient, and the derivative in forward mode."""
    N, b, v = problem()
    given = b.clone().requires_grad_()
    (solved(solver, N, given, prior()).conj() * v).sum().real.backward()
    with fwAD.dual_level():
        x = solved(solver, N, fwAD.make_dual(b, v), prior())
        return given.grad, fwAD.unpack_dual(x).tangent


@pytest.mark.parametrize("name", PRIORS)
@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_the_slope_in_the_solver(solver, name, monkeypatch):
    calls, called = [], _native.called

    def seen(*args, **how):
        calls.append(args[0])
        return called(*args, **how)

    monkeypatch.setattr(_native, "called", seen)
    ours = both(solver, PRIORS[name])
    assert not calls  # nothing of a step is Python's

    def in_python(self, *_):
        self.why = "a test"

    monkeypatch.setattr(_native.ProxStep, "_slope", in_python)
    theirs = both(solver, PRIORS[name])
    assert calls
    for a, b in zip(ours, theirs, strict=True):  # with the same shifts
        assert float((a - b).norm() / b.norm()) < 1e-4


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize("name", ["wavelet", "joint wavelet", "low rank", "cosines"])
def test_one_step_is_that_of_the_solver(name, ahead, monkeypatch):
    """``prox``, called on its own, runs the kernels of a solve in the array it was
    given; PyTorch, which holds an array for every operation, gives the same."""
    prior = PRIORS[name](randshift=False)
    slope = P.Slope(prior, problem()[1], ahead)
    if ahead and not prior._self_adjoint(SHAPE) and "wavelet" not in name:
        pytest.skip("of blocks there is the transpose only")
    v = problem()[2]
    each = [slope] if name in ("low rank", "cosines") else [prior, slope]
    here = [v.clone() for _ in each]
    made = [p.prox(a, 0.7) for p, a in zip(each, here, strict=True)]
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(made, here, strict=True))
    monkeypatch.setattr(P, "_applied", lambda *_: None)
    for p, a in zip(each, made, strict=True):
        assert torch.linalg.vector_norm(p.prox(v.clone(), 0.7) - a) < 1e-5 * a.norm()


def test_the_check_of_a_gradient_records_nothing(monkeypatch):
    """Whether the gradient of a solve with drawn shifts converged is seen with the
    solve's own kernels."""

    def recorded(*_, **__):
        raise AssertionError("PyTorch records a proximal step")

    monkeypatch.setattr(P, "Linearized", recorded)
    N, b, _ = problem()
    x = solved("fista", N, b.requires_grad_(), PRIORS["wavelet"]())
    x.abs().square().sum().backward()
    assert b.grad.abs().sum() > 0
