"""Solves for real images, by functions of real images: in C++, as pairs or as complex
ones (``_real.py``), against the loops in PyTorch."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _native, _real, _smooth, _solvers
from mrlang._runtime import solver_library
from test_smooth import Wells, rel

P = mr.priors
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
KINDS = [torch.float32, torch.float64]


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None or solver_library("cpu", True) is None:
        pytest.skip("the solver module is not built")


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def random(shape, seed, dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g).to(device)


def problem(shape, dtype, device):
    """A blur after weights, and a right-hand side."""
    w = random(shape, 0, dtype, device).abs() + 0.3

    def normal(x):
        assert x.dtype == dtype and tuple(x.shape) == shape
        y = w * x + 0.4 * x.roll(1, 0)
        return w * y + 0.4 * y.roll(-1, 0)

    return normal, random(shape, 1, dtype, device), w


def in_python(solve, monkeypatch):
    with monkeypatch.context() as m:
        for module in (_solvers, _smooth):
            m.setattr(module, "is_real", lambda v: False)
        m.setattr(_real, "is_real", lambda v: False)
        return solve()


SOLVES = {
    "cg": lambda N, b: mr.cg(N, b, lam=0.1, iters=9),
    "cg from a start": lambda N, b: mr.cg(N, b, x0=b.flip(0), iters=10, tol=1e-3),
    "nmapg": lambda N, b: mr.nmapg(N, b, Wells(0.2), iters=12, tol=0.0),
    "proximal": lambda N, b: _smooth._nmapg(
        2.0, b, Wells(0.2), None, 9, 0.0, None, None
    ),
    "descend": lambda N, b: _smooth._descend(
        Wells(0.01), b, 3.0, (-0.4, 0.5), 20, 1e-6
    ),
    "descend from nearby": lambda N, b: _smooth._descend(
        Wells(0.01), b, 3.0, (-0.4, 0.5), 2, 0.0, 0.9 * b
    ),
    "inverse": lambda N, b: _smooth._inverse(
        lambda p, out: out.add_(p, alpha=0.3), N, b, 20
    ),
    "eigenvalue": lambda N, b: torch.tensor(mr.max_eig(N, b, 25)),
    "fista": lambda N, b: mr.fista(N, b, P.L1(0.2), step=0.05, iters=9, x0=b),
    "fista with a function": lambda N, b: mr.fista(
        N, b, lambda v, t: v.clamp(min=0.1), step=0.05, iters=9
    ),
    "admm": lambda N, b: mr.admm(N, b, [P.L2(0.2), P.Box(0.1, 0.7)], iters=9),
    "admm, residuals": lambda N, b: mr.admm(
        N, b, P.L1(0.1), iters=40, abstol=1e-3, reltol=1e-3, rho=1.0
    ),
}


@pytest.mark.parametrize("dtype", KINDS)
@pytest.mark.parametrize("shape", [(8, 6), (7, 5)])
@pytest.mark.parametrize("name", SOLVES)
def test_what_the_loops_in_python_give(name, shape, dtype, device, monkeypatch):
    normal, b, _ = problem(shape, dtype, device)
    kept = b.clone()
    got = SOLVES[name](normal, b)
    want = in_python(lambda: SOLVES[name](normal, b), monkeypatch)
    bound = 1e-4 if dtype == torch.float32 else 1e-9
    if name == "eigenvalue":  # from other random starts
        bound = 1e-2
    elif "residuals" in name and dtype == torch.float32:
        # It stops a step sooner or later: a rounding of the data moves it by 4.6e-4.
        bound = 1e-3
    if name != "eigenvalue":
        assert got.dtype == b.dtype and got.shape == b.shape
    assert rel(got, want) < bound and torch.equal(b, kept)


def test_no_loop_runs_in_python(monkeypatch):
    def fail(*_, **__):
        raise AssertionError("a loop in Python")

    for name in ("_cg_in_python", "_fista", "_admm"):
        monkeypatch.setattr(_solvers, name, fail)
    monkeypatch.setattr(_smooth, "_inverse_in_python", fail)
    ran, run = [], _native._launch
    monkeypatch.setattr(
        _native, "_launch", lambda name, *a: ran.append(name) or run(name, *a)
    )
    normal, b, _ = problem((7, 5), torch.float32, "cpu")
    for name, solve in SOLVES.items():
        ran.clear()
        solve(normal, b)
        assert ran, name


@pytest.mark.parametrize(
    "prior",
    [
        P.TotalVariation((0, 1), 0.1),
        P.Wavelet((0, 1), 0.1, randshift=False),
        P.TotalGeneralizedVariation((0, 1), 0.1),
    ],
    ids=["tv", "wavelet", "tgv"],
)
def test_priors_with_a_transform(prior, device):
    """These had no way at all.  At the solution the objective is least."""
    normal, b, _ = problem((16, 32), torch.float32, device)
    x = mr.admm(normal, b, prior, iters=60)
    assert x.dtype == b.dtype
    wide = mr.admm(lambda z: normal(z.real) + 0j, b + 0j, prior, iters=60)
    assert rel(x + 0j, wide) < 1e-6


@pytest.mark.parametrize("solve", ["cg", "fista", "admm", "nmapg"])
def test_the_gradient(solve, device):
    """In the right-hand side and in what the function depends on."""
    _, b, w = problem((7, 5), torch.float64, device)
    c, along = random((7, 5), 5, torch.float64, device), random(
        (7, 5), 6, torch.float64, device
    )

    def value(b, w):
        def normal(x):
            return w * w * x

        many = {"iters": 400}
        x = {
            "cg": lambda: mr.cg(normal, b, lam=0.1, **many),
            "fista": lambda: mr.fista(
                normal, b, lambda v, t: v / (1 + t), step=0.1, **many
            ),
            "admm": lambda: mr.admm(normal, b, P.L2(0.5), **many),
            "nmapg": lambda: mr.nmapg(
                normal, b, Wells(0.01, 1.0), iters=400, tol=1e-12
            ),
        }[solve]()
        return (c * x).sum()

    at = b.clone().requires_grad_(), w.clone().requires_grad_()
    grads = torch.autograd.grad(value(*at), at)
    h = 1e-3
    with torch.no_grad():
        for k, g in enumerate(grads):
            up, down = [b, w], [b, w]
            up[k], down[k] = up[k] + h * along, down[k] - h * along
            want = float(value(*up) - value(*down)) / (2 * h)
            assert math.isclose(float((g * along).sum()), want, rel_tol=1e-4)


def test_an_operator_of_complex_images():
    maps = random((3, 16, 16), 3) + 1j * random((3, 16, 16), 4)
    A = mr.Sense(maps, mask=random((16, 16), 5) > 0)
    b = random((16, 16), 6)
    for solve in (
        lambda b: mr.cg(A.N, b, lam=0.1),
        lambda b: mr.fista(A.N, b, P.L1(0.1)),
        lambda b: mr.admm(A.N, b, P.TotalVariation((0, 1), 0.1)),
    ):
        x = solve(b)
        assert x.is_complex() and rel(x, solve(b + 0j)) < 1e-6
