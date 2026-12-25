"""Echoes of water and fat (mrlang._echoes): the signal against its formula, its
derivatives, and maps from undersampled data with unknown coils."""

import math

import mrlang as mr
import pytest
import torch
from test_joint import cplx, gen, rel

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
SPATIAL, TIMES = (40, 36), 1.6e-3 * torch.arange(1, 8)
CASES = {
    "R2": {"field": False},
    "R2 and field": {},
    "field": {"decay": False},
    "fat": {"fat": True},
    "fat without decay": {"fat": True, "decay": False},
    "fat's own decay": {"fat": True, "decay": "each"},
    "spin echoes of fat": {"fat": True, "field": False},
}


def model(case: str, device="cpu", **more):
    how = dict(CASES[case]) | more
    if how.get("fat"):
        how["fat"] = mr.fat_signal(TIMES, 3.0).to(device)
    return mr.MultiEcho(TIMES, SPATIAL, **how)


def some(M, device="cpu"):
    x = cplx(*M.ishape, device=device)
    x[: M.reals] = 0.3 + 0.1 * x[: M.reals].real
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_signal_and_derivative(case, projected, device):
    B = torch.randn(3, len(TIMES), generator=gen(7)) if projected else None
    scale = {"water": 1.0}
    scale |= {n: 40.0 for n in ("R2", "R2_fat", "field") if n in model(case).names}
    M = model(case, device, basis=B, scale=scale)
    x = some(M, device)
    p, t = M.split(x), TIMES.to(device)[:, None, None]
    want = p["water"] * torch.exp(-t * p.get("R2", 0 * t))
    if "fat" in p:
        its = p.get("R2_fat", p.get("R2", 0 * t))
        shift = mr.fat_signal(TIMES, 3.0).to(device)[:, None, None]
        want = want + p["fat"] * shift * torch.exp(-t * its)
    want = want * torch.exp(2j * math.pi * t * p.get("field", 0 * t))
    if projected:
        want = torch.einsum("kt,t...->k...", B.to(device, want.dtype), want)
    y, J = M._evaluate_and_linearize(x)
    assert rel(M(x), want) < 1e-6 and rel(y, want) < 1e-6
    d, h = cplx(*M.ishape, seed=1, device=device), 1e-2
    assert rel(J(d), (M(x + h * d) - M(x - h * d)) / (2 * h)) < 1e-3
    v = cplx(*y.shape, seed=2, device=device)
    a, b = (J(d).conj() * v).sum().real, (d.conj() * J.H(v)).sum().real
    assert abs(float(a - b)) < 1e-4 * float(J(d).norm() * v.norm())
    s, half = M._approximate(x, None)
    assert rel(s, want) < 1e-6 and rel(half(d), J(d)) < 5e-3


def test_fat_as_bart_has_it():
    """``calc_fat_modulation`` written out."""
    shifts = torch.tensor([-3.8, -3.4, -2.6, -1.94, -0.39, 0.6]).double()
    parts = torch.tensor([0.086, 0.537, 0.165, 0.046, 0.052, 0.114]).double()
    turns = torch.exp(2j * math.pi * 42.57747892 * 3 * torch.outer(TIMES, shifts))
    assert rel(mr.fat_signal(TIMES, 3.0), (turns * parts).sum(1)) < 1e-6
    with pytest.raises(ValueError, match="not in"):
        mr.fat_signal(TIMES, 3.0, "olive oil")


def test_what_is_refused():
    with pytest.raises(ValueError, match="with fat"):
        mr.MultiEcho(TIMES, SPATIAL, decay="each")
    with pytest.raises(ValueError, match="called R1"):
        mr.MultiEcho(TIMES, SPATIAL, scale={"R1": 2.0})
    with pytest.raises(ValueError, match="there is none"):
        mr.MultiEcho(TIMES, SPATIAL, field=False, smooth=(222.0, 32.0))
    M = mr.MultiEcho(TIMES, SPATIAL, smooth=(222.0, 32.0))
    with pytest.raises(ValueError, match="starts at zero"):
        M.initial(field=3.0)


@pytest.mark.parametrize("device", DEVICES)
def test_a_smooth_field(device):
    M = model("fat", device, scale={"field": 40.0}, smooth=(222.0, 32.0))
    x = some(M, device)
    W = mr.SmoothMaps(1, SPATIAL, 222.0, 32.0)
    block = x[1].reshape(-1)[: math.prod(W.ishape)].reshape(W.ishape)
    assert rel(M.split(x)["field"], 40 * W(block)[0].real) < 1e-5
    J, d, h = M.linearize(x), cplx(*M.ishape, seed=1, device=device), 1e-2
    assert rel(J(d), (M(x + h * d) - M(x - h * d)) / (2 * h)) < 1e-3
    v = cplx(*M.oshape, seed=2, device=device)
    a, b = (J(d).conj() * v).sum().real, (d.conj() * J.H(v)).sum().real
    assert abs(float(a - b)) < 1e-4 * float(J(d).norm() * v.norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("smooth", [None, (222.0, 32.0)])
def test_the_step_of_a_series_is_the_whole_one(smooth, device):
    from mrlang._model import _Problem
    from mrlang._runtime import series_library

    if series_library(device) is None:
        pytest.skip("the module is not built here")
    M = model("fat", device, scale={"field": 50.0, "R2": 50.0}, smooth=smooth)
    G = mr.JointCoils(M, 3)
    angle = 2.399963 * torch.arange(7 * 5).reshape(7, 5, 1)
    r = torch.linspace(-0.5, 0.5, 2 * SPATIAL[0]) * SPATIAL[0]
    k = torch.stack([r * angle.cos(), r * angle.sin()], -1).to(device)
    F = mr.DynamicNUFFT(k, G.oshape) @ G
    x = torch.cat([some(M, device), 30 * cplx(G.pages, *SPATIAL, device=device)])
    problem = _Problem(F, cplx(*F.oshape, seed=5, device=device))
    gradient, normal, J = problem.step(x)
    assert J is None  # an image at a time
    expected, whole, J = problem.step(x, whole=True)
    assert J is not None
    d = cplx(*x.shape, seed=6, device=device)
    assert rel(gradient, expected) < 5e-3 and rel(normal(d), whole(d)) < 5e-3


INVERSIONS = 0.03 + 0.4 * torch.arange(5)


def after_inversion(fat: bool, field: bool, device="cpu", **more):
    names = [*["field"] * field, "R2"]
    scale = dict.fromkeys(names, 40.0) | {"M0": 2.0}
    fat = mr.fat_signal(TIMES, 3.0).to(device) if fat else None
    how = {"fat": fat, "field": field, "scale": scale} | more
    return mr.InversionMultiEcho(INVERSIONS, TIMES, SPATIAL, **how)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("fat", [False, True])
def test_echoes_after_an_inversion(fat, field, device):
    """BART's ``nlop_ir_meco_create``: a recovery in the place of each amplitude."""
    M = after_inversion(fat, field, device)
    x = some(M, device)
    p, t = M.split(x), TIMES.to(device)[:, None, None]
    TI = INVERSIONS.to(device)[:, None, None, None]

    def recovery(a: str) -> torch.Tensor:
        return p["Mss" + a] - (p["Mss" + a] + p["M0" + a]) * torch.exp(
            -TI * p["R1s" + a]
        )

    want = recovery("") + 0j
    if fat:
        want = want + mr.fat_signal(TIMES, 3.0).to(device)[:, None, None] * recovery(
            "_fat"
        )
    want = want * torch.exp((2j * math.pi * p.get("field", 0 * t) - p["R2"]) * t)
    y, J = M._evaluate_and_linearize(x)
    want = want.expand(len(INVERSIONS), *([len(TIMES)]), *SPATIAL).flatten(0, 1)
    assert rel(M(x), want) < 1e-6 and rel(y, want) < 1e-6
    d, h = cplx(*M.ishape, seed=1, device=device), 1e-2
    assert rel(J(d), (M(x + h * d) - M(x - h * d)) / (2 * h)) < 1e-3
    v = cplx(*y.shape, seed=2, device=device)
    a, b = (J(d).conj() * v).sum().real, (d.conj() * J.H(v)).sum().real
    assert abs(float(a - b)) < 1e-4 * float(J(d).norm() * v.norm())
    T1 = M.T1(x, delay=0.01)
    assert list(T1) == ["T1", "T1_fat"][: 1 + fat]
    assert rel(T1["T1"], p["M0"].abs() / (p["Mss"].abs() * p["R1s"]) + 0.02) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spokes", [3, 40])
@pytest.mark.parametrize("fat, smooth", [(True, (222.0, 32.0)), (False, None)])
def test_a_step_from_what_the_derivative_is_made_of(fat, smooth, spokes, device):
    """Without the images and their derivative, the step that has them."""
    from mrlang._model import _Problem
    from mrlang._samples import Factors

    if not Factors.serves(device):
        pytest.skip("the module is not built here")
    M = after_inversion(fat, True, device, smooth=smooth)
    M.HELD = 0 if spokes == 3 else M.HELD  # decays made in every pass, and held
    G = mr.JointCoils(M, 3)
    images = len(INVERSIONS) * len(TIMES)
    angle = 2.399963 * torch.arange(images * spokes).reshape(images, spokes, 1)
    r = torch.linspace(-0.5, 0.5, 2 * SPATIAL[0]) * SPATIAL[0]
    k = torch.stack([r * angle.cos(), r * angle.sin()], -1).to(device)
    F = mr.DynamicNUFFT(k, G.oshape) @ G
    x = torch.cat([some(M, device), 30 * cplx(G.pages, *SPATIAL, device=device)])
    problem = _Problem(F, cplx(*F.oshape, seed=5, device=device))
    assert (problem.framed.few is None) == (spokes == 40)
    gradient, normal, J = problem.step(x)
    assert J is None and normal.s is None
    expected, whole, _ = problem.step(x, whole=True)
    d = cplx(*x.shape, seed=6, device=device)
    assert rel(gradient, expected) < 5e-3 and rel(normal(d), whole(d)) < 5e-3
    y = y0 = F(x)
    fit = mr.irgnm(
        F, y, 0.9 * x, alpha=1e-6 * float(y0.norm()) ** 2, iters=1, cg_iters=3
    )
    assert fit.isfinite().all()
