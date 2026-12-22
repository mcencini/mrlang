"""Gradient descent against torch.optim.Adam, and its constraints."""

import mrlang as mr
import pytest
import torch
from mrlang import _adam

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
KINDS = [torch.float32, torch.float64, torch.complex64, torch.complex128]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture(params=["module", "python"])
def loop(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(_adam, "solver_library", lambda kind: None)


def random(*shape, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def bowl(target, weight):
    def loss(x):
        d = x - target
        # Smooth: at a kink the steps would blow rounding up.
        return (weight * (d.conj() * d).real).sum() + (d.abs().square() + 1).log().sum()

    return loss


@pytest.mark.parametrize("dtype", KINDS)
def test_the_numbers_of_torch(dtype, device, loop):
    x0 = random(37, 5, dtype=dtype).to(device)
    weight = random(37, 5, seed=2).abs().to(device, x0.real.dtype) * 10
    loss = bowl(random(37, 5, dtype=dtype, seed=1).to(device), weight)
    x = x0.clone().requires_grad_()
    optimizer = torch.optim.Adam([x], lr=0.03)
    for _ in range(200):
        optimizer.zero_grad()
        loss(x).backward()
        optimizer.step()
    kept = x0.clone()
    got = mr.adam(loss, x0, iters=200, step=0.03)
    exact = 1e-12 if x0.real.dtype == torch.float64 else 5e-5
    assert float((got - x.detach()).abs().max()) < exact
    assert torch.equal(x0, kept) and not got.requires_grad


def test_several_unknowns_each_with_its_step_and_constraint(device):
    pulse, limit = random(2, 40, dtype=torch.complex64).to(device), 0.4
    grad, times = random(40).to(device), random(7, dtype=torch.float32).to(device)
    far = 3 * random(2, 40, dtype=torch.complex64, seed=4).to(device)
    seen = []

    def loss(x):
        b, g, t = x
        # Steeper along one part of the numbers than along the other.
        d = b - far
        misfit = d.real.square().sum() + 9 * d.imag.square().sum()
        return misfit + g.square().sum() + 0 * t.sum()

    b, g, t = mr.adam(
        loss,
        [pulse, grad, times],
        iters=400,
        step=[0.05, lambda i: 0.05 * 0.99**i, 0.1],
        prior=[mr.priors.Ball(limit, 0), lambda v, step: v.clamp(min=0.1), None],
        monitor=lambda i, x, value: seen.append((i, len(x), float(value))),
    )
    size = b.abs().square().sum(0).sqrt()
    assert float(size.max()) < limit * (1 + 1e-5)
    assert float((g - 0.1).abs().max()) < 1e-6 and g.dtype == torch.float64
    assert torch.equal(t, times)
    assert [s[:2] for s in seen] == [(i, 3) for i in range(400)]
    assert seen[-1][2] < seen[0][2]
    # At the minimum the downhill direction points straight out of the ball.
    down = torch.complex((far - b).real, 9 * (far - b).imag)
    along = (down.conj() * b).real.sum(0) / size
    assert float((along / down.abs().square().sum(0).sqrt()).min()) > 0.999


def test_a_monitor_sees_the_point_of_its_value_and_can_stop():
    x0, seen = random(4), []

    def loss(x):
        return x.square().sum()

    def monitor(i, x, value):
        assert float(loss(x) - value) == 0
        seen.append(x.detach().clone())
        return i == 6

    got = mr.adam(loss, x0, iters=50, step=0.1, monitor=monitor)
    assert len(seen) == 7 and torch.equal(seen[0], x0) and torch.equal(got, seen[-1])


def test_what_it_refuses():
    with pytest.raises(TypeError, match="int64"):
        mr.adam(lambda x: x.sum(), torch.ones(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="one real number"):
        mr.adam(lambda x: 2 * x, torch.ones(3))
    with pytest.raises(ValueError, match="2 values of step"):
        mr.adam(lambda x: x[0].sum(), [torch.ones(3)], step=[1, 2])


BALL0, BALL1 = mr.priors.Ball(1.5, 0), mr.priors.Ball(1.5, -1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_box_and_ball_are_projections(dtype):
    v = 2 * random(6, 9, dtype=dtype)
    for prior in (mr.priors.Box(-0.5, 1.0), mr.priors.Ball(0.7), BALL0, BALL1):
        kept = v.clone()
        p = prior.prox(v, 0.3)
        assert float(prior(p)) == 0.0
        assert torch.equal(v, kept) and float(prior(v)) == torch.inf
        assert float((prior.prox(p, 0.3) - p).abs().max()) < 1e-6
        # The angle to any point inside is not acute.
        inside = prior.prox(random(6, 9, dtype=dtype, seed=3), 0.3)
        assert float(((v - p).conj() * (inside - p)).real.sum()) < 1e-5
