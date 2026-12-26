"""Priors in a solve whose image lies in the order that suits the products."""

import mrlang as mr
import pytest
import torch
from mrlang import _layout
from mrlang import priors as P

SHAPE = (3, 64, 48)
LOW = torch.linspace(-0.5, 0.0, 48)


def of_both(first, second):
    return P.InfimalConvolution(first, second)


PRIORS = {
    "box": lambda: P.Box(-0.4, 0.5),
    "box of its own at every place": lambda: P.Box(LOW[:, None], LOW[:, None] + 1),
    "infimal": lambda: of_both(
        P.TotalVariation((0, 1, 2), 0.02, scales=(5, 1, 1)),
        P.TotalVariation((0, 1, 2), 0.03, scales=(0.5, 1, 1)),
    ),
    "infimal of second order": lambda: of_both(
        P.TotalGeneralizedVariation((1, 2), 0.02), P.L1(0.05, 0)
    ),
}


@pytest.mark.parametrize("name", PRIORS)
def test_the_order_changes_no_image(name, monkeypatch):
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(4, *SHAPE, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps, mask=torch.rand(SHAPE[1:], generator=g) < 0.5)
    b = A.N(torch.randn(SHAPE, dtype=torch.complex64, generator=g)) / 4
    start = torch.randn(SHAPE, dtype=torch.complex64, generator=g)
    N, asked, plan = A.N, [], _layout.plan

    def solved():
        how = {"rho": 0.3, "iters": 8, "cg_iters": 4, "cg_tol": 0.0, "x0": start}
        return mr.admm(N, b, PRIORS[name](), **how)

    def always(*args, **how):
        monkeypatch.setattr(_layout._cost, "turned", lambda *_: True)
        asked.append(plan(*args, **how))
        return asked[-1]

    monkeypatch.setattr(_layout, "plan", always)
    turned = solved()
    if "every place" not in name:
        assert any(laid is not None for laid in asked)
    monkeypatch.setattr(_layout, "plan", lambda *_, **__: None)
    assert float((turned - solved()).norm() / turned.norm()) < 1e-4
