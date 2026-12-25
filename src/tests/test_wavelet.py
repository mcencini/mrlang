"""Wavelet transforms of any size (runtime/wavelet.h).  Their agreement with
BART is in test_against_bartorch.py."""

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as ad
from mrlang import _native
from mrlang._priors import Wavelet as Orthogonal
from mrlang._wavelet import AnyWavelet

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
S = (-2, -1)
pytestmark = pytest.mark.parametrize("device", DEVICES)


def cplx(*shape, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(device)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def adjoint(A, x, y):
    left, right = torch.vdot(y.flatten(), A(x).flatten()), torch.vdot(
        A.H(y).flatten(), x.flatten()
    )
    return float((left - right).abs() / (x.norm() * y.norm()))


@pytest.mark.parametrize("family", ["haar", "dau2", "cdf44", "db4"])
@pytest.mark.parametrize(
    "shape, axes",
    [
        ((3, 101, 75), (1, 2)),
        ((101,), (0,)),
        ((2, 40, 33, 27), (1, 2, 3)),
        ((50, 3, 17), (0, 2)),  # not neighbours
        ((300, 16), (0, 1)),  # one axis stops long before the other
        ((21, 5), (0,)),
    ],
)
def test_inverse_and_adjoints(device, shape, axes, family):
    W = AnyWavelet(shape, axes, family=family)
    x, y = cplx(*shape, device=device), cplx(*W.oshape, device=device, seed=1)
    kept = x.clone(), y.clone()
    assert rel(W.inverse(W(x)), x) < 5e-7
    assert adjoint(W, x, y) < 1e-6
    assert adjoint(W.inverse, y, x) < 1e-6
    assert torch.equal(x, kept[0]) and torch.equal(y, kept[1])


@pytest.mark.parametrize("family", ["haar", "db4", "cdf44"])
def test_periodic_edges(device, family):
    W = AnyWavelet((3, 48, 64), (1, 2), family=family, edges="periodic")
    x, y = cplx(3, 48, 64, device=device), cplx(3, 48, 64, device=device, seed=1)
    assert W.oshape == x.shape and rel(W.inverse(W(x)), x) < 5e-7
    assert adjoint(W, x, y) < 1e-6 and adjoint(W.inverse, y, x) < 1e-6
    if family != "cdf44":
        assert rel(W.H(y), W.inverse(y)) < 1e-6
        # The transform of the generated kernels, but for signs and where its
        # grid starts.
        P = Orthogonal((3, 48, 64), (1, 2), 1, family)
        W = AnyWavelet((3, 48, 64), (1, 2), 1, family, edges="periodic")
        s = 2 - W.taps
        assert rel(W(torch.roll(x, (s, s), (1, 2))).abs(), P(x).abs()) < 1e-6


def test_what_is_refused(device):
    with pytest.raises(ValueError, match="odd"):
        AnyWavelet((33, 32), (0, 1), edges="periodic")
    with pytest.raises(ValueError, match="taps"):
        AnyWavelet((8, 64), (0, 1), levels=5, family="db4")
    with pytest.raises(ValueError, match="edges"):
        AnyWavelet((32, 32), (0, 1), edges="zero")
    with pytest.raises(ValueError, match="expected one of"):
        AnyWavelet((32, 32), (0, 1), family="sym8")
    with pytest.raises(NotImplementedError, match="single precision"):
        AnyWavelet((32, 32), (0, 1))(cplx(32, 32, device=device).to(torch.complex128))


@pytest.mark.parametrize(
    "edges, joint", [("mirror", ()), ("mirror", 0), ("periodic", ())]
)
def test_solvers_run_it_in_cpp(device, edges, joint, monkeypatch):
    n, m = (34, 40) if edges == "periodic" else (33, 45)
    A = mr.Sense(
        cplx(4, n, m, device=device),
        (3, n, m),
        mask=(torch.rand(n, m) < 0.6).float().to(device),
    )
    shape = A.ishape
    b = A.H(A(cplx(*shape, device=device, seed=2)))

    def prior():
        return mr.priors.Wavelet(S, 0.05, joint, edges=edges)

    assert "calls Python" not in mr.solver_plan(A.N, [prior()], b)
    fista = dict(step=0.1, iters=12)
    admm = dict(rho=0.5, iters=8, dynamic_rho=True)
    a = mr.fista(A.N, b, prior(), **fista), mr.admm(A.N, b, prior(), **admm)
    monkeypatch.setattr(_native, "library", lambda *_: None)
    c = mr.fista(A.N, b, prior(), **fista), mr.admm(A.N, b, prior(), **admm)
    assert rel(a[0], c[0]) < 1e-5 and rel(a[1], c[1]) < 1e-4


@pytest.mark.parametrize("edges", ["mirror", "periodic"])
def test_gradients_of_the_step(device, edges):
    """Backward and forward mode, against differences."""
    n, m = (36, 20) if edges == "periodic" else (35, 21)
    prior = mr.priors.Wavelet(S, 0.4, randshift=False, edges=edges)
    x, d, w = (cplx(n, m, device=device, seed=s) for s in (0, 1, 2))
    f = lambda v: prior.prox(v, 1.0)  # noqa: E731
    h = 3e-4  # small: the step has a kink wherever a coefficient starts to count
    want = float(torch.vdot(w.flatten(), (f(x + h * d) - f(x - h * d)).flatten()).real)
    want /= 2 * h
    leaf = x.clone().requires_grad_()
    torch.vdot(w.flatten(), f(leaf.clone()).flatten()).real.backward()
    back = float(torch.vdot(leaf.grad.flatten(), d.flatten()).real)
    with ad.dual_level():
        moved = ad.unpack_dual(f(ad.make_dual(x.clone(), d))).tangent
    ahead = float(torch.vdot(w.flatten(), moved.flatten()).real)
    assert abs(back - want) < 2e-3 * abs(want) + 2e-2
    assert abs(ahead - back) < 1e-3 * abs(back) + 1e-3


def test_gradient_through_a_solve(device):
    A = mr.Sense(cplx(4, 33, 21, device=device), mask=torch.ones(33, 21, device=device))
    b = A.H(A(cplx(33, 21, device=device, seed=2)))
    w, d = (cplx(33, 21, device=device, seed=s) for s in (3, 4))
    prior = mr.priors.Wavelet(S, 0.3, randshift=False)

    def solve(b):  # BART's edges: the solution moves a little with the step's length
        return mr.fista(A.N, b, prior, iters=400, pqr=(1, 1, 4))

    h = 1e-2
    want = float(
        torch.vdot(w.flatten(), (solve(b + h * d) - solve(b - h * d)).flatten()).real
    ) / (2 * h)
    leaf = b.clone().requires_grad_()
    torch.vdot(w.flatten(), solve(leaf).flatten()).real.backward()
    got = float(torch.vdot(leaf.grad.flatten(), d.flatten()).real)
    assert abs(got - want) < 1e-2 * abs(want) + 1e-3
