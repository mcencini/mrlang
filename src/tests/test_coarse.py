"""``tools.coarse_to_fine``: fits whose first steps are on a smaller grid."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import tools
from mrlang._coarse import _carried

N, COILS, TIMES = 32, 4, 0.15 * (torch.arange(8) + 0.5)
SETTINGS = dict(alpha=0.01, alpha_min=1e-4, redu=3.0, cg_iters=30)

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _model(spatial):
    return mr.LookLocker(TIMES, spatial)


def _smooth(G, device, seed=1):
    """Smooth maps and coils, as unknowns of ``G``."""
    g = torch.Generator().manual_seed(seed)
    along = [(torch.arange(n) - n // 2) / n for n in G.ishape[1:]]
    r2 = sum(v**2 for v in torch.meshgrid(*along, indexing="ij"))
    bump = torch.exp(-r2 / 0.08)
    x = torch.zeros(G.ishape, dtype=torch.complex64)
    x[0], x[1], x[2] = 1.0 + bump, bump, 1.5 * bump
    c = G.coefficients(x)
    c.copy_(torch.randn(c.shape, dtype=c.dtype, generator=g))
    c *= math.sqrt(math.prod(G.ishape[1:])) / 4
    return x.to(device)


def _spokes(n, count, device):
    turn = torch.arange(len(TIMES) * count) * 1.9416
    along = torch.arange(2 * n) / 2 - n / 2
    way = torch.stack([turn.cos(), turn.sin()], -1)
    traj = (way[:, None] * along[:, None]).reshape(len(TIMES), -1, 2)
    return traj.float().to(device)


@pytest.mark.parametrize("spatial", [(32, 32), (32, 48, 32)])
def test_the_unknowns_mean_the_same_on_every_grid(spatial, device):
    G = mr.JointCoils(_model(spatial), COILS)
    half = tuple(n // 2 for n in spatial)
    small = mr.JointCoils(_model(half), COILS, G.smooth.on_grid(half))
    x = _smooth(G, device)
    there = _carried(x, G, small)
    every = (slice(None), *(slice(None, None, 2) for _ in spatial))
    maps, coils = G.split(x)
    less, seen = small.split(there)
    torch.testing.assert_close(less, maps[every], atol=2e-2, rtol=0)
    torch.testing.assert_close(seen, coils[every], atol=1e-4, rtol=1e-4)
    back = _carried(there, small, G)
    torch.testing.assert_close(G.coefficients(back), G.coefficients(x))
    # Linear between the points, but for the last one of each axis.
    inner = (slice(None), *(slice(0, -1) for _ in spatial))
    torch.testing.assert_close(back[:3][inner], x[:3][inner], atol=6e-2, rtol=0)


@pytest.fixture
def scan(device):
    G = mr.JointCoils(_model((N, N)), COILS)
    x, traj = _smooth(G, device), _spokes(N, 24, device)
    F = mr.DynamicNUFFT(traj, G.oshape) @ G
    x0 = x.clone()
    x0[0], x0[1], x0[2] = 1.5, 0.5, 0.7
    return G, F, F(x), traj, x, x0


def test_on_one_grid_it_is_irgnm(scan):
    G, F, y, traj, _, x0 = scan
    got = tools.coarse_to_fine(G, y, traj, x0, _model, (3,), **SETTINGS)
    # Seen in the data: threads add in any order, and what these say little about is
    # moved by that.
    want = mr.irgnm(F, y, x0, iters=3, **SETTINGS)
    assert float((F(got) - F(want)).norm() / y.norm()) < 1e-2


def test_steps_on_half_the_side_count(scan):
    """Five of them and a full one come as near the data as six full ones, whatever
    the weight of the encoding."""
    G, F, y, traj, _, x0 = scan
    off = lambda x: float((F(x) - y).norm() / y.norm())  # noqa: E731
    given, how = y.clone(), SETTINGS | dict(alpha=0.01 / 16, alpha_min=1e-4 / 16)
    got = tools.coarse_to_fine(G, y, traj, x0, _model, (5, 1), **SETTINGS)
    assert torch.equal(y, given)
    one, most = (mr.irgnm(F, y, x0, iters=k, **SETTINGS) for k in (1, 6))
    assert off(got) < 1.3 * off(most) and off(got) < off(one) / 10
    # The same problem in other units.  Seen in the data, as rounding moves what
    # they say little about.
    less = tools.coarse_to_fine(
        *(G, 0.25 * y, traj, x0, _model, (5, 1)), weight=0.25, **how
    )
    assert float((F(less) - F(got)).norm() / y.norm()) < 1e-2


def test_steps_count_on(scan):
    """A fit in two parts is the fit in one, also where steps grow in number."""
    _, F, y, _, _, x0 = scan
    prior = mr.priors.Parts((3, mr.priors.Wavelet((-2, -1), 0.01)), (1, None))
    how = SETTINGS | dict(prior=prior, relax=(3, 0.5))
    x = mr.irgnm(F, y, x0, iters=2, **how)
    x = mr.irgnm(F, y, x, iters=2, first=2, **how)
    want = mr.irgnm(F, y, x0, iters=4, **how)  # its step length starts at random
    assert float((x - want).norm() / want.norm()) < 5e-4


def test_a_solver_for_each_grid(scan):
    G, _, y, traj, _, x0 = scan
    prior = mr.priors.Wavelet((-2, -1), 0.01)
    each = [mr.Voxelwise(iters=k, last=0) for k in (2, 3)]
    fit = lambda precond: tools.coarse_to_fine(  # noqa: E731
        *(G, y, traj, x0, _model, (1, 1)), prior=prior, precond=precond, **SETTINGS
    )
    one, other, both = fit(each[0]), fit(each[1]), fit(each)
    assert both.isfinite().all()
    assert min(float((both - v).norm() / v.norm()) for v in (one, other)) > 1e-3


def test_a_solver_for_each_step(scan):
    G, F, y, traj, _, x0 = scan
    prior = mr.priors.Wavelet((-2, -1), 0.01)
    few, more = (mr.Voxelwise(iters=k, last=0) for k in (2, 12))
    fit = lambda first: F(  # noqa: E731
        tools.coarse_to_fine(
            *(G, y, traj, x0, _model, (2, 1)),
            prior=prior,
            precond=[first, few],
            **SETTINGS,
        )
    )
    one = fit(few)
    # Two runs of the same fit are up to 3e-3 apart.
    assert float((fit([few, few]) - one).norm() / y.norm()) < 6e-3
    assert float((fit([few, more]) - one).norm() / y.norm()) > 6e-3
    with pytest.raises(ValueError, match="3 preconditioners for 2 steps"):
        fit([few] * 3)


def test_what_it_cannot_do(scan):
    G, _, y, traj, _, x0 = scan
    with pytest.raises(ValueError, match="halved 4 times"):
        tools.coarse_to_fine(G, y, traj, x0, _model, (1, 1, 1, 1, 1))
    with pytest.raises(ValueError, match="same number"):
        traj = traj.clone()
        traj[0, :200] = 0
        tools.coarse_to_fine(G, y, traj, x0, _model, (1, 1))
