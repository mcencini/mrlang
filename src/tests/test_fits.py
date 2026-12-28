"""Fits of a signal model a few places at a time (``_fits.py``) against the fit of the
whole volume, both solved to the end."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _fits
from mrlang._call import extension
from mrlang._model import _Problem
from mrlang._runtime import formula_library

TIMES = torch.linspace(0.004, 0.05, 6)
SPATIAL = (9, 16, 18)
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


def noise(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def uniform(*shape, seed=0):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


def smooth(low, high, seed=0):
    """A map between two numbers that is another at every place."""
    x = uniform(*SPATIAL, seed=seed)
    return low + (high - low) * x


def echoes(**how):
    scale = {"R2": 50.0, "field": 50.0}
    model = mr.MultiEcho(TIMES, SPATIAL, scale=scale, **how)
    maps = {"R2": smooth(10, 40, 1), "field": smooth(-8, 8, 2), "water": 1.0}
    x = model.initial(**maps)
    x[2] *= torch.polar(smooth(0.8, 1.2, 3), smooth(-1, 1, 4))
    start = model.initial(R2=25.0, water=0.9)
    start[2] = 0.9 * x[2]
    return model, x, start


def recovery():
    model = mr.LookLocker(torch.linspace(0.05, 3.0, 6), SPATIAL)
    x = torch.stack([smooth(0.8, 2, 1), smooth(0.4, 0.6, 2), smooth(0.8, 1, 3)])
    return model, x + 0j, 0.9 * x + 0j


def fingerprint():
    """A property that is known as a map, and images that are coefficients."""
    angles = torch.linspace(10, 60, 40) * (math.pi / 180)
    how = {"T2": smooth(60, 90, 5), "B1": smooth(0.9, 1.1, 6)}
    train, how = mr.MRF(angles, 10.0, TI=20.0), {"known": how, "scale": {"T1": 1000.0}}
    signals = train.operator(SPATIAL, "T1", **how)
    signals = signals(signals.initial(T1=smooth(700, 1300, 7))).flatten(1).real
    basis = torch.linalg.svd(signals, full_matrices=False)[0][:, :5].mT.contiguous()
    model = train.operator(SPATIAL, "T1", basis=basis, **how)
    x = model.initial(T1=smooth(700, 1300, 8), amplitude=noise(1).item())
    return model, x, model.initial(T1=950.0, amplitude=0.9 * x[-1])


MODELS = {"echoes": echoes, "recovery": recovery, "fingerprint": fingerprint}


def problem(model, x, axis, device, phase=False, shared=False, **how):
    """Data of 5 coils whose pattern is alike along ``axis``."""
    maps = noise(5, *SPATIAL, seed=11) / 2
    shape = [1 if shared else model.oshape[0], *SPATIAL]
    shape[1 + axis] = 1
    mask = (uniform(*shape, seed=12) < 0.7).float()
    E = mr.Sense(maps, mask=mask, image_shape=model.oshape, **how)
    if phase:  # of the image, for all contrasts
        turn = torch.polar(torch.ones(SPATIAL), smooth(-2, 2, 13))
        E = E @ mr.Diagonal(turn, model.oshape)
    E = E.to(device)
    F, x = E @ model.to(device), x.to(device)
    return F, F(x) + 2e-4 * noise(*F.oshape, seed=14).to(device)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def both(monkeypatch, solve):
    """``solve()`` of the whole volume, and by four places, with how often the
    latter was planned."""
    made, plan = [], _fits.plan

    def seen(*given):
        made.append(plan(*given))
        return made[-1]

    monkeypatch.setattr(_fits, "plan", seen)
    monkeypatch.setenv("MRLANG_PLACES", "0")
    whole = solve()
    assert not any(made)
    made.clear()
    monkeypatch.setenv("MRLANG_PLACES", "4")
    return whole, solve(), made


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("name", MODELS)
def test_every_place_is_a_fit_of_its_own(name, axis, device, monkeypatch):
    model, x, start = MODELS[name]()
    F, y = problem(model, x, axis, device)
    start = start.to(device)
    how = {"iters": 14, "cg_iters": 60}
    whole, few, made = both(monkeypatch, lambda: mr.gauss_newton(F, y, start, **how))
    assert made[0].axis == axis
    assert rel(whole, x.to(device)) < 5e-2
    assert rel(few, whole) < 2e-3
    assert float((F(few) - y).norm() / (F(whole) - y).norm()) < 1 + 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["phase", "shared", "half", "search", "centre"])
def test_bart_s_steps_of_a_few_places(kind, device, monkeypatch):
    model, x, start = echoes()
    more = {"storage": torch.bfloat16} if kind == "half" else {}
    shape = {"phase": kind == "phase", "shared": kind == "shared"}
    F, y = problem(model, x, 0, device, **shape, **more)
    start = start.to(device)
    block = mr.IRGNMBlock(
        alpha=0.5, redu=3.0, alpha_min=1e-3, cg_iters=60, search=kind == "search"
    )

    def solve():
        state = block.start(F, y, start, start if kind == "centre" else None)
        return block._run(state, 10).x

    whole, few, made = both(monkeypatch, solve)
    assert made[0] is not None
    assert rel(few, whole) < 2e-3


def test_a_few_steps_hold_less_than_the_derivative_of_all():
    """The products and the model of a part have its places alone."""
    model, x, start = echoes()
    F, y = problem(model, x, 0, "cpu")
    fits = _fits.plan(_Problem(F, y), start, 100)
    if fits is None:  # by the rule: not for a volume this small
        return
    seen = []
    fits.solve(lambda P, x, c, share: seen.append((P.b.shape, share)) or x, start, None)
    assert all(shape.numel() < x[:1].numel() * len(TIMES) for shape, _ in seen)


def test_the_gradient_of_a_fit_of_a_few_places(monkeypatch):
    model, x, start = echoes()
    F, y = problem(model, x, 0, "cpu")
    w = noise(*x.shape, seed=20)

    def solve():
        given = y.clone().requires_grad_()
        out = mr.gauss_newton(F, given, start, lam=0.5, iters=20, cg_iters=100)
        (out.conj() * w).sum().real.backward()
        return given.grad

    whole, few, made = both(monkeypatch, solve)
    assert made[0] is not None
    assert rel(few, whole) < 1e-2


def test_what_does_not_leave_the_places_apart(monkeypatch):
    """A pattern in all three directions, a smooth field, a callback."""
    monkeypatch.setenv("MRLANG_PLACES", "4")
    model, x, start = echoes()
    maps = noise(5, *SPATIAL) / 2
    mask = (uniform(len(TIMES), *SPATIAL) < 0.7).float()
    E = mr.Sense(maps, mask=mask, image_shape=model.oshape)
    assert _fits.plan(_Problem(E @ model, E(model(x))), start, 100) is None
    F, y = problem(model, x, 0, "cpu")
    assert _fits.plan(_Problem(F, y), start, 100) is not None
    model = mr.MultiEcho(TIMES, SPATIAL, smooth=(222.0, 32.0))
    F, y = problem(model, x, 0, "cpu")
    assert _fits.plan(_Problem(F, y), start, 100) is None


def test_how_many_places_a_card_fits_at_once():
    """Of the volumes timed on an A40 the faster way, and what fits into a budget."""

    def size(places, plane, budget=8 << 30):
        said = (0, 1, 2), (places, plane, plane), 8, 8, 0, 0, False, False, False
        return extension().fits(said, (True, 1, 60, 6.0, budget), -1, -1)

    assert size(192, 192) == 48
    assert size(96, 128) == 48
    assert size(32, 192) == 16
    one = 8 * 192 * 192 * (8 + 8 * 8)
    assert size(192, 192, 10 * one) <= 10
    assert size(192, 192, 0) == 1


PRIORS = {
    "wavelets": lambda axes: mr.priors.Wavelet(axes, 0.02, joint_axes=(0,)),
    "l1": lambda _: mr.priors.L1(0.02),
    "blocks": lambda axes: mr.priors.LocallyLowRank(axes, 0.002, (0,), block=4),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("name", PRIORS)
def test_a_prior_that_leaves_the_places_apart(name, axis, device, monkeypatch):
    model, x, start = echoes()
    F, y = problem(model, x, axis, device)
    axes = tuple(a for a in (-3, -2, -1) if a != axis - 3)
    how = {"iters": 10, "alpha": 0.5, "redu": 3.0, "alpha_min": 0.05, "cg_iters": 200}
    ridge = torch.tensor([1.0, 1.0, 0.5]).view(3, 1, 1, 1)

    def solve():
        prior = PRIORS[name](axes)
        return mr.irgnm(F, y, start.to(device), prior=prior, ridge=ridge, **how)

    whole, few, made = both(monkeypatch, solve)
    assert made[0].axis == axis and made[0].prior is not None
    assert rel(few, whole) < 5e-3


def test_a_prior_across_the_places_keeps_the_volume_whole(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "4")
    model, x, start = echoes()
    problem_ = _Problem(*problem(model, x, 0, "cpu"))
    for axes, taken in (((-2, -1), True), ((-3, -1), False)):
        prior = mr.priors.Wavelet(axes, 0.02)
        assert (_fits.plan(problem_, start, 100, prior) is not None) == taken
    assert _fits.plan(problem_, start, 100, lambda v, step: v) is None


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("prior", [False, True])
def test_an_equation_of_the_users(axis, prior, monkeypatch):
    """What runs as arithmetic of one voxel works voxel by voxel, with the maps that it
    closes over; the unknowns are real and the last axis."""
    if formula_library("cpu") is None:
        pytest.skip("no kernels for signal equations")
    gain, times = smooth(0.8, 1.2, 1)[..., None], torch.linspace(0.005, 0.05, 6)

    def decay(p):
        return p[..., :1] * gain * torch.exp(-20 * p[..., 1:] * times)

    M = mr.SignalModel(decay)
    x = torch.stack([smooth(0.8, 1.2, 2), smooth(0.5, 1.5, 3)], -1)
    shape = [6, *SPATIAL]
    shape[1 + axis] = 1
    mask = (uniform(*shape, seed=12) < 0.7).float()
    maps = noise(5, *SPATIAL, seed=11) / 2
    F = mr.Sense(maps, mask=mask, image_shape=(6, *SPATIAL)) @ M
    y, start = F(x), torch.ones_like(x)
    how = {"iters": 10, "alpha": 0.5, "redu": 3.0, "alpha_min": 1e-3, "cg_iters": 60}
    if prior:
        axes = tuple(a - 4 for a in range(3) if a != axis)
        how["prior"] = mr.priors.Wavelet(axes, 0.02, joint_axes=(-1,))
        how |= {"cg_iters": 200, "alpha_min": 0.05}
        how["ridge"] = torch.tensor([1.0, 0.5])
    whole, few, made = both(monkeypatch, lambda: mr.irgnm(F, y, start, **how))
    assert made[0].axis == axis
    assert rel(few, whole) < 5e-3
    if not prior:
        assert rel(few, x) < 2e-2


def test_a_function_that_nobody_can_read_keeps_the_volume_whole(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "4")

    def mixes(p):
        return torch.cat([p, p.roll(1, 0)], -1)

    maps, mask = noise(5, *SPATIAL), torch.ones(4, 1, *SPATIAL[1:])
    F = mr.Sense(maps, mask=mask, image_shape=(4, *SPATIAL)) @ mr.SignalModel(mixes)
    start = torch.ones(*SPATIAL, 2)
    assert _fits.plan(_Problem(F, F(start)), start, 100) is None
