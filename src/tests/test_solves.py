"""Solves inside solvers, steps and gradients end at their tolerance.

One that never does gives the right image, only late: a residual that was cleared too
early once made deep equilibrium twice as slow, and no comparison of images found it.
So the steps are counted (``Solves`` in runtime/solvers.h).  The limits are the counts
of a plain solve of the same system, which is near, times a margin."""

import mrlang as mr
import pytest
import torch
from mrlang import _native
from mrlang import priors as P

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SHAPE = (24, 20, 16)


@pytest.fixture(autouse=True)
def _built():
    if not hasattr(_native.solver_library("cpu"), "mrlang_cpu_solves"):
        pytest.skip("the solver module is not built, or is an older one")


def random(*shape, seed, device):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(device)


def problem(device):
    """Alike along the first axis, so that solves can go a few places at a time."""
    maps = random(3, *SHAPE, seed=1, device=device)
    mask = random(*SHAPE[1:], seed=2, device=device).real > -0.3
    A = mr.Sense(maps, mask=mask.expand(SHAPE))
    b = A.H(A(random(*SHAPE, seed=3, device=device)))
    return A.N, b / b.abs().max()


def network(device):
    net = torch.nn.Conv3d(2, 2, 3, padding=1)
    torch.nn.init.normal_(net.weight, std=0.05)
    how = dict(patch=16, dtype=None, randshift=False, device=device)
    return P.ImplicitPrior(mr.Denoiser(net.to(device), **how))


def learned(device):
    net = mr.nets.WCRR.pretrained().to(device).requires_grad_(True)
    return P.SmoothPrior(net, 0.05, sigma=0.05)


INNER = dict(rho=0.5, cg_iters=200, cg_tol=1e-4)


def implicit(solve):
    """The gradient of a solver's result, which is a solve of its own."""

    def run(N, b, device):
        x = solve(N, b.requires_grad_(), device)
        x.abs().square().sum().backward()

    return run


def trained(model):
    def run(N, b, device):
        model(device)(N, b).abs().square().sum().backward()

    return run


def equilibrium(prior):
    def model(device):
        return mr.FixedPoint(mr.ADMMBlock(prior(device), **INNER), 30, 1e-3)

    return trained(model)


# What runs, and whether smooth energies are minimized in it too.
WAYS = {
    "cg": (lambda N, b, _: mr.cg(N, b, lam=0.5, iters=200, tol=1e-4), False),
    "its gradient": (
        implicit(lambda N, b, _: mr.cg(N, b, lam=0.5, iters=200, tol=1e-4)),
        False,
    ),
    "admm": (
        lambda N, b, _: mr.admm(N, b, P.TotalVariation((0, 1, 2), 0.01), iters=8, **INNER),  # fmt: skip # noqa: E501
        False,
    ),
    "admm, a network": (
        lambda N, b, device: mr.admm(N, b, network(device), iters=4, **INNER),
        False,
    ),
    "unrolled": (
        trained(lambda device: mr.Unrolled(mr.ADMMBlock(network(device), **INNER), 3)),
        False,
    ),
    "unrolled, an energy": (
        trained(lambda device: mr.Unrolled(mr.ADMMBlock(learned(device), **INNER), 3)),
        True,
    ),
    "deep equilibrium": (equilibrium(network), False),
    "deep equilibrium, an energy": (equilibrium(learned), True),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("places", ["0", "7"])
@pytest.mark.parametrize("name", WAYS)
def test_solves_end_at_their_tolerance(name, places, device, monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", places)
    N, b = problem(device)
    _native.solves(b)
    mr.cg(N, b, lam=0.5, iters=200, tol=1e-6)
    plain = _native.solves(b)[0]
    assert plain.count and not plain.open

    run, energies = WAYS[name]
    run(N, b, device)
    systems, smooth = _native.solves(b)
    print(name, "linear:", systems, "energies:", smooth)
    assert systems.count and not systems.open
    assert systems.most <= 2 * plain.most
    assert bool(smooth.count) == energies and not smooth.open


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("way", ["admm", "unrolled", "alone"])
def test_a_proximal_step_starts_from_the_image(way, device, monkeypatch):
    """Of ADMM, where the result of an energy's step gets ever closer to it."""
    N, b = problem(device)
    prior, how = learned(device), dict(rho=0.5, cg_iters=30, cg_tol=1e-5)

    def solve():
        if way == "admm":
            return mr.admm(N, b, prior, iters=30, **how)
        block = mr.ADMMBlock(prior, **how)
        # A state with ``z + u`` alone, as in a deep equilibrium network.
        return mr.Unrolled(block.settled() if way == "alone" else block, 30)(N, b)

    with torch.no_grad():
        _native.solves(b)
        near, few = solve(), _native.solves(b)[1]
        monkeypatch.setattr(_native, "nearby", lambda *_: None)
        far, many = solve(), _native.solves(b)[1]
    assert few.count == many.count and 3 * few.steps < 2 * many.steps
    assert (near - far).norm() < 1e-3 * far.norm()
