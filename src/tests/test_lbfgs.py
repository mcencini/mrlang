"""``mr.lbfgs`` (runtime/lbfgs.h) against ``torch.optim.LBFGS`` and ``mr.cg``."""

import ctypes
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _native, _places
from mrlang._runtime import solver_library
from test_misfit import SHAPE, problem, random
from test_smooth import Wells, rel

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the solver module is not built")


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture(params=["whole", "halves"])
def halves(request, monkeypatch):
    monkeypatch.setattr(
        *(_native.Moving, "LARGE", 0 if request.param == "halves" else 1 << 60)
    )


def rosenbrock(x):
    return (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()


def counted(loss):
    def call(x):
        call.count += 1
        return loss(x)

    call.count = 0
    return call


@pytest.mark.parametrize("memory", [1, 3, 6, 15])
def test_no_more_values_than_the_optimizer_of_pytorch(memory, device):
    """From three starts together: the way from one of them hangs on its roundings."""
    all_ours = all_theirs = 0
    for seed in range(3):
        x0 = random(20, seed=seed, dtype=torch.float64).to(device)
        ours, theirs = counted(rosenbrock), counted(rosenbrock)
        got = mr.lbfgs(ours, x0, memory=memory, iters=5000, gtol=1e-9, ftol=0)
        x = x0.clone().requires_grad_()
        optimizer = torch.optim.LBFGS(
            *([x], 1, 5000, 9000),
            tolerance_grad=1e-7,
            history_size=memory,
            line_search_fn="strong_wolfe",
        )

        def closure(x=x, optimizer=optimizer, theirs=theirs):
            optimizer.zero_grad()
            value = theirs(x)
            value.backward()
            return value

        optimizer.step(closure)
        # The gradient ends at 1e-9 of up to 2.6e4, and the least curvature is 0.5.
        assert float(rosenbrock(got)) < 7e-10
        all_ours, all_theirs = all_ours + ours.count, all_theirs + theirs.count
    assert all_ours < 1.3 * all_theirs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_scale_of_the_unknowns_does_not_matter(dtype, device):
    x0 = torch.full((50,), -1.2, dtype=dtype, device=device)
    for scale in (1e-6, 1.0, 1e5):
        loss = counted(lambda x, s=scale: rosenbrock(x.double() / s))
        x = mr.lbfgs(loss, x0 * scale, iters=2000)
        assert float(rosenbrock(x.double() / scale)) < 1e-6 and loss.count < 700


def test_several_unknowns_of_several_kinds(device):
    pulse, far = (random(2, 40, seed=k).to(device) for k in (0, 1))
    grad, times = random(40).real.double().to(device), torch.ones(3).to(device)
    seen = []

    def loss(x):
        b, g, _ = x
        d = b - far
        misfit = d.real.square().sum() + 9 * d.imag.square().sum()
        return misfit + (g - b[0].real).square().sum() + g.pow(4).sum()

    kept = pulse.clone(), grad.clone()
    got = mr.lbfgs(
        *(loss, [pulse, grad, times]),
        gtol=1e-6,
        monitor=lambda i, x, value: seen.append((i, float(value) - float(loss(x)))),
    )
    leaves = [x.clone().requires_grad_() for x in got[:2]]
    slopes = torch.autograd.grad(loss([*leaves, times]), leaves)
    assert max(float(g.abs().max()) for g in slopes) < 3e-3
    assert got[1].dtype == torch.float64 and torch.equal(got[2], times)
    assert [i for i, _ in seen] == list(range(len(seen))) and len(seen) < 60
    assert max(abs(d) for _, d in seen) < 1e-9
    assert torch.equal(pulse, kept[0]) and torch.equal(grad, kept[1])


@pytest.mark.parametrize("memory", [1, 2, 5, 6])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_a_misfit_without_a_prior_is_solved_as_by_cg(dtype, memory, device, halves):
    A, y = problem(device, dtype)
    loss, x0 = mr.Misfit(A, y, lam=0.3), random(*SHAPE, seed=9, dtype=dtype).to(device)
    want, kept = mr.cg(A.N, A.H(y), lam=0.3, iters=300, tol=1e-8), x0.clone()
    values, calls = [], counted(loss)
    got = mr.lbfgs(loss, x0, memory=memory, iters=200)
    called = mr.lbfgs(calls, x0, memory=memory, iters=200)
    assert rel(got, want) < 1e-4 and rel(called, want) < 1e-3
    assert torch.equal(x0, kept)
    mr.lbfgs(loss, x0, iters=5, monitor=lambda i, x, v: values.append(v / loss(x)))
    assert len(values) == 6 and max(abs(float(v) - 1) for v in values) < 1e-5


def test_an_energy_beside_the_data(device, halves):
    """The same minimum as by calling back, with one product an iteration."""
    A, y = problem(device)
    prior = Wells(0.05, size=1.0)
    loss, x0 = mr.Misfit(A, y, lam=0.1, prior=prior), 0.1 * A.H(y)
    want = mr.lbfgs(lambda x: loss(x), x0, iters=200)
    values = []
    got = mr.lbfgs(loss, x0, iters=200, monitor=lambda i, x, v: values.append(float(v)))
    assert rel(got, want) < 2e-3
    assert abs(values[-1] / float(loss(got)) - 1) < 1e-5
    assert all(b <= a * (1 + 1e-6) for a, b in zip(values, values[1:], strict=False))


def test_where_it_ends(device):
    target = random(30).to(device)
    loss = counted(lambda x: (x - target).abs().square().sum())
    assert torch.equal(mr.lbfgs(loss, target), target) and loss.count == 1
    mr.lbfgs(loss, torch.zeros_like(target), iters=0)
    assert loss.count == 2
    x = mr.lbfgs(loss, 0 * target, monitor=lambda i, x, v: i == 0)
    assert not x.any() and loss.count == 3
    with pytest.raises(ZeroDivisionError):
        mr.lbfgs(lambda x: 1 / 0, target)
    with pytest.raises(TypeError, match="lbfgs works on"):
        mr.lbfgs(loss, torch.ones(3, dtype=torch.int64))
    # A loss that is not a number a step further: the point before is kept.
    x0 = torch.full((3,), 0.5, device=device)
    got = mr.lbfgs(lambda x: x.log().sum() + 1 / x.sum(), x0, iters=30)
    assert got.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_without_tolerances_the_solution_stays(device):
    """What was not measured has no curvature but rounding, and steps along that are
    long: 7e6 times the image after some."""
    n = 32
    at = torch.linspace(-1, 1, n)
    maps = torch.stack([0.5 + 0.15 * torch.cos(at * c) for c in range(1, 5)])
    maps = maps[..., None, None].expand(4, n, n, n).to(torch.complex64).contiguous()
    mask = (random(n, n, seed=4).real > 0).float().expand(n, n, n).contiguous()
    A = mr.Sense(maps.to(device), mask=mask.to(device))
    y = A(random(n, n, n, seed=5).to(device))
    b = A.H(y)
    for iters in (12, 40):
        x = mr.lbfgs(mr.Misfit(A, y), 0 * b, iters=iters, ftol=-1.0, gtol=0.0)
        assert rel(A.N(x), b) < 5e-6 and float(x.norm()) < 3 * n**1.5


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_the_kernels_of_a_card(tmp_path, monkeypatch):
    """The version for a card, compiled for the CPU."""
    lib, calls = card_on_host.library("solvers", tmp_path), []
    room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)
    fn = lib.mrlang_cuda_lbfgs
    fn.restype, fn.argtypes = ctypes.c_int64, [ctypes.c_void_p] * 3

    def lbfgs(run, _threads):
        calls.append(1)
        return fn(run, room.data_ptr(), None)

    shape = 2, 8, 6  # small: a thread of the card is one of this machine here
    A = mr.Sense(random(2, *shape), mask=random(8, 6, seed=1).real > 0)
    y = A(random(*shape, seed=2))
    x0, target = 0.1 * A.H(y), random(20, seed=3)
    fit = mr.Misfit(A, y, lam=0.3)
    more = mr.Misfit(A, y, lam=0.3, prior=Wells(0.05, size=1.0))

    def solves():
        for large in (1 << 60, 0):
            monkeypatch.setattr(_native.Moving, "LARGE", large)
            for loss in (fit, more):
                yield mr.lbfgs(loss, x0, iters=4, memory=2)
            yield from mr.lbfgs(
                lambda x: (x[0] - target).abs().square().sum() + rosenbrock(x[1]),
                [0 * target, target.real.clone()],
                iters=3,
            )

    want = list(solves())
    monkeypatch.setattr(
        *(_native, "solver_library"),
        lambda *_: types.SimpleNamespace(mrlang_cpu_lbfgs=lbfgs),
    )
    got = list(solves())
    assert len(calls) == 6
    for a, b in zip(got, want, strict=True):
        assert rel(a, b) < 2e-3


def test_a_fit_a_few_places_at_a_time(device, monkeypatch):
    """What the encoding leaves apart along the readout: each part with a history of
    its own.  ``x0`` is not changed, and a prior that may look anywhere keeps the
    volume whole."""
    made, plan = [], _places.plan

    def seen(*args, **how):
        made.append(plan(*args, **how))
        return made[-1]

    monkeypatch.setattr(_places, "plan", seen)
    maps = random(4, 18, 20, 16, seed=1).to(device) / 2
    mask = (torch.rand(1, 20, 16, generator=torch.Generator().manual_seed(2)) < 0.6).to(
        device, torch.float32
    )
    A = mr.Sense(maps, mask=mask)
    y = A(random(18, 20, 16, seed=3).to(device))
    y[:, :4] = 0  # nothing to find there
    loss, x0 = mr.Misfit(A, y, lam=0.1), random(18, 20, 16, seed=4).to(device)
    before = x0.clone()
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.lbfgs(loss, x0, iters=60, gtol=1e-6, ftol=0.0)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    got = mr.lbfgs(loss, x0, iters=60, gtol=1e-6, ftol=0.0)
    assert made[0] is None and made[1].size == 4
    assert rel(got, want) < 1e-4 and torch.equal(x0, before)
    zero = mr.lbfgs(loss, 0 * x0, iters=60, gtol=1e-6, ftol=0.0)
    assert rel(zero, want) < 1e-4
    made.clear()
    mr.lbfgs(mr.Misfit(A, y, prior=Wells(0.05, size=1.0)), x0, iters=3)
    assert not any(made)


def test_a_fit_of_a_series_a_few_images_at_a_time(monkeypatch):
    """Every image has a pattern of its own, and with it steps and a history."""
    made, plan = [], _places.plan

    def seen(*args, **how):
        made.append(plan(*args, **how))
        return made[-1]

    monkeypatch.setattr(_places, "plan", seen)
    g = torch.Generator().manual_seed(2)
    mask = (torch.rand(7, 20, 16, generator=g) < 0.6).float()
    A = mr.Sense(random(4, 20, 16, seed=1) / 2, mask=mask, image_shape=(7, 20, 16))
    loss = mr.Misfit(A, A(random(7, 20, 16, seed=3)), lam=0.1)
    x0 = random(7, 20, 16, seed=4)
    before = x0.clone()
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.lbfgs(loss, x0, iters=60, gtol=1e-6, ftol=0.0)
    monkeypatch.setenv("MRLANG_PLACES", "3")
    got = mr.lbfgs(loss, x0, iters=60, gtol=1e-6, ftol=0.0)
    assert made[0] is None and made[1].size == 3
    assert rel(got, want) < 1e-4 and torch.equal(x0, before)
