"""Nonlinear fits of a series (slices, repetitions) with the model of one, and
arrays that do not belong together."""

import mrlang as mr
import pytest
import torch
from mrlang import tools

FITS, SPATIAL = 3, (6, 8)
SCALE = torch.tensor([1.0, 3.0, 0.3])


def _fse():
    """A compiled model that is fitted by a small matrix for every voxel."""
    M = mr.SequenceModel(
        mr.FSE(torch.full((12,), 140.0), 8.0, TR=2000.0), SPATIAL, ("T1", "T2")
    )
    g = torch.Generator().manual_seed(1)
    T1 = 800 + 400 * torch.rand(FITS, *SPATIAL, generator=g)
    T2 = 60 + 40 * torch.rand(FITS, *SPATIAL, generator=g)
    a = SCALE[:, None, None] * torch.ones(FITS, *SPATIAL)
    truth = torch.stack(
        [M.initial(p, T1=q, T2=r) for p, q, r in zip(a, T1, T2, strict=True)]
    )
    start = torch.stack([M.initial(s, T1=1000.0, T2=80.0) for s in SCALE.tolist()])
    return M, truth, start


def _look_locker():
    M = mr.LookLocker(torch.linspace(0.1, 3.0, 7), SPATIAL)
    g = torch.Generator().manual_seed(1)
    truth = 1 + 0.5 * torch.rand(FITS, *M.ishape, generator=g) + 0j
    return M, truth, torch.ones_like(truth)


def _encoded():
    M, truth, start = _look_locker()
    g = torch.Generator().manual_seed(2)
    maps = torch.randn(4, *SPATIAL, dtype=torch.complex64, generator=g)
    mask = (torch.rand(7, *SPATIAL, generator=g) < 0.8).float()
    return mr.Sense(maps, M.oshape, mask=mask) @ M, truth, start


def _callable():
    t = torch.linspace(0.0, 1.0, 6)[:, None, None]
    M = mr.TorchFunction(
        lambda x: x[0] * torch.exp(-t * x[1]), (2, *SPATIAL), (6, *SPATIAL)
    )
    truth = torch.linspace(0.8, 1.4, FITS)[:, None, None, None]
    truth = truth * torch.ones(FITS, 2, *SPATIAL, dtype=torch.complex64)
    return M, truth, torch.ones_like(truth)


MODELS = {"sequence": _fse, "look-locker": _look_locker, "encoded": _encoded}
MODELS["callable"] = _callable
SOLVERS = {
    "gauss_newton": lambda F, y, x0: mr.gauss_newton(F, y, x0, iters=6, lam=1e-3),
    "irgnm": lambda F, y, x0: mr.irgnm(F, y, x0, x0, iters=5, alpha=0.1, redu=3.0),
    "irgnm, prior": lambda F, y, x0: mr.irgnm(
        F, y, x0, iters=4, alpha=0.1, prior=mr.priors.L2(0.01)
    ),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", MODELS)
def test_every_fit_of_a_series_is_its_own(model, solver):
    F, truth, x0 = MODELS[model]()
    solve = SOLVERS[solver]
    y = torch.stack([F(x) for x in truth])
    want = torch.stack([solve(F, a, b) for a, b in zip(y, x0, strict=True)])
    assert torch.equal(solve(F, y, x0), want)
    assert torch.equal(solve(F, y[None], x0[None]), want[None])
    for data, start in ((y, x0[0]), (y[0], x0), (y.transpose(-1, -2), x0)):
        with pytest.raises(ValueError, match="do not belong together"):
            solve(F, data, start)


@pytest.mark.parametrize("solver", ["gauss_newton", "irgnm"])
def test_the_gradient_of_a_series(solver):
    F, truth, x0 = _encoded()
    y = torch.stack([F(x) for x in truth]).requires_grad_()
    solve = SOLVERS[solver]
    w = torch.randn(x0.shape, dtype=torch.complex64)
    whole = solve(F, y, x0)
    alone = torch.stack([solve(F, a, b) for a, b in zip(y, x0, strict=True)])
    got, want = (
        torch.autograd.grad((v * w.conj()).real.sum(), y)[0] for v in (whole, alone)
    )
    assert want.any() and torch.equal(got, want)


def test_steps_and_callbacks_follow_one_fit():
    F, truth, x0 = _look_locker()
    y = torch.stack([F(x) for x in truth])
    with pytest.raises(ValueError, match="one fit"):
        mr.IRGNMBlock().start(F, y, x0)
    with pytest.raises(ValueError, match="one fit"):
        mr.gauss_newton(F, y, x0, callback=print)


def test_variable_projection_wants_the_same_voxels():
    M, truth, x0 = _fse()
    y = torch.stack([M(x) for x in truth])
    for data, start in ((y, x0[0]), (y[0].transpose(1, 2), x0[0]), (y, x0)):
        with pytest.raises(ValueError):
            mr.varpro(M, data, start)


def test_nlinv_takes_one_image():
    y = torch.randn(FITS, 4, 16, 16, dtype=torch.complex64)
    with pytest.raises(ValueError, match="for each slice or frame"):
        tools.nlinv(y, (16, 16))
