"""A soft threshold and its derivative on arrays that a trip through a processor's
cache takes in parts: whichever axes share a magnitude, and with a threshold of its own
in each place, they are the formula.  And the gradient of ``mr.fista`` with it."""

import random

import mrlang as mr
import pytest
import torch
from mrlang import _loops

P = mr.priors
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def rel(got, want):
    return float((got.cpu() - want.cpu()).norm() / want.norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(24))
def test_threshold_and_derivative_are_the_formula(device, seed):
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    shape = tuple(r.choice([1, 2, 3, 7, 16, 33]) for _ in range(r.choice([2, 3, 4])))
    shape = (*shape[:-1], r.choice([2, 3, 40, 600]))
    axes = range(len(shape))
    joint = tuple(sorted(r.sample(axes, r.randint(0, min(2, len(shape) - 1)))))
    how = {}
    if seed % 3 == 0:
        where = [1 if a in joint else n for a, n in enumerate(shape)]
        how["where"] = torch.rand(where, generator=g)
    w, v = (torch.randn(shape, dtype=torch.complex128, generator=g) for _ in range(2))
    single = [t.to(device, torch.complex64) for t in (w, v)]
    weight = 0.8 * max(1, len(joint))
    prior = P.L1(weight, joint, **how)
    shrunk = prior.prox(w.clone(), 1.0)
    got = _loops.applied(prior._on_device(single[0].device), single[0].clone(), 1.0)
    assert rel(got, shrunk) < 1e-6
    want = P.Tangent(w, weight, joint, **how).prox(v, 1.0)
    result = {"after": 1.0, "halves": False}  # from what the threshold left
    for point, more in ((single[0], {}), (got, result)):
        slope = P.Tangent(point, weight, joint, **how, **more)
        assert rel(slope.prox(single[1], 1.0), want) < 2e-5
        slope = slope._on_device(single[0].device)
        assert rel(_loops.applied(slope, single[1].clone(), 1.0), want) < 2e-5


@pytest.mark.parametrize("joint", [(), (0,)])
def test_gradient_of_fista_keeps_no_point(joint, monkeypatch):
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(4, 2, 12, 9, dtype=torch.complex64, generator=g)
    maps /= maps.abs().square().sum(0, keepdim=True).sqrt()
    N = mr.Sense(maps).N
    b = torch.randn(2, 12, 9, dtype=torch.complex64, generator=g).requires_grad_()
    points, own = [], P.Tangent.__init__

    def init(self, point, *how, **more):
        points.append(point)
        own(self, point, *how, **more)

    monkeypatch.setattr(P.Tangent, "__init__", init)
    x = mr.fista(N, b, P.L1(0.3, joint), step=0.9, iters=60)
    assert [p.data_ptr() for p in points] == [x.data_ptr()]
    (got,) = torch.autograd.grad(x.abs().square().sum(), b, retain_graph=True)
    prior = P.L1(0.3, joint)
    c = b.detach().clone().requires_grad_()  # N is 1: the threshold itself
    (want,) = torch.autograd.grad(prior.prox(c * 1, 1.0).abs().square().sum(), c)
    assert rel(got, want) < 1e-5
    loss = x.real.sum()
    with torch.no_grad():
        x.mul_(2)
    with pytest.raises(RuntimeError, match="changed in place"):
        torch.autograd.grad(loss, b)
