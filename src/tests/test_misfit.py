"""``mr.Misfit`` and the descent on it that stays in C++ (runtime/adam.h)."""

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _native
from mrlang._runtime import solver_library
from test_smooth import Wells, rel

P = mr.priors
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
SHAPE = (9, 32, 32)


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the solver module is not built")


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def random(*shape, seed=0, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


class Weights(mr.LinearOperator):
    """One without kernels, for double precision."""

    def __init__(self, w):
        self.w, self.ishape, self.oshape = w, tuple(w.shape), tuple(w.shape)

    def __call__(self, x):
        return self.w * x + x.roll(1, 0)

    def H(self, v):  # noqa: N802
        return self.w.conj() * v + v.roll(-1, 0)

    def N(self, x):  # noqa: N802
        return self.H(self(x))


def problem(device="cpu", dtype=torch.complex64):
    if dtype == torch.complex128:
        A = Weights(random(*SHAPE, dtype=dtype).to(device))
        return A, A(random(*SHAPE, seed=2, dtype=dtype).to(device))
    maps = random(3, *SHAPE, dtype=dtype).to(device)
    mask = (random(1, 32, 32, seed=1).real > 0).expand(SHAPE).to(device)
    A = mr.Sense(maps, mask=mask)
    y = A(random(*SHAPE, seed=2, dtype=dtype).to(device))
    return A, y + 0.1 * random(*y.shape, seed=3, dtype=dtype).to(device)


def reference(loss, x0, prior=None, iters=12, step=0.05):
    """The same objective as a function that PyTorch differentiates."""
    return mr.adam(lambda x: loss(x), x0, iters=iters, step=step, prior=prior)


PRIORS = {
    "none": None,
    "not negative": P.NonNegative(),
    "between": P.Box(-0.3, 0.2),
    "in a disc": P.Ball(0.3),
    "of images": P.Ball(0.6, 0),
    "of a plane": P.Ball(9.0, (1, 2)),
    "a function": lambda v, step: v.clamp_(max=0.2) if not v.is_complex() else v * 0.9,
}


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("name", PRIORS)
def test_the_loop_in_cpp_gives_what_pytorch_does(name, dtype, device):
    A, y = problem(device, dtype)
    loss, x0 = mr.Misfit(A, y, lam=0.3), torch.zeros(SHAPE, dtype=dtype, device=device)
    x0 += 0.1
    kept = x0.clone()
    want = reference(loss, x0, PRIORS[name])
    got = mr.adam(loss, x0, iters=12, step=0.05, prior=PRIORS[name])
    exact = 1e-12 if dtype == torch.complex128 else 2e-5
    assert rel(got, want) < exact and torch.equal(x0, kept)
    seen = []

    def monitor(i, x, value):
        seen.append(abs(float(value / loss(x)) - 1))
        return i == 12

    given = dict(iters=20, step=lambda i: 0.05, prior=PRIORS[name])
    assert rel(mr.adam(loss, x0, monitor=monitor, **given), want) < exact
    assert len(seen) == 13 and max(seen) < 1e-5


def test_the_image_in_another_order_of_its_axes(monkeypatch):
    from mrlang import _layout

    monkeypatch.setattr(_layout, "ORDERED", True)
    A, y = problem()
    A = mr.Sense(random(3, *SHAPE), mask=random(32, 32, seed=1).real > 0)
    y = A(random(*SHAPE, seed=2))
    loss, x0 = mr.Misfit(A, y), random(*SHAPE, seed=5)
    for prior in (None, PRIORS["of images"], PRIORS["between"]):
        kept = x0.clone()
        got = mr.adam(loss, x0, iters=12, step=0.05, prior=prior)
        assert rel(got, reference(loss, x0, prior)) < 2e-5
        assert torch.equal(x0, kept)


def test_an_energy_beside_the_data(device):
    A, y = problem(device)
    loss = mr.Misfit(A, y, prior=Wells(0.4))
    x0 = 0.1 * A.H(y)
    want = reference(loss, x0)
    values = []
    got = mr.adam(loss, x0, iters=12, step=0.05)
    seen = mr.adam(
        *(loss, x0), iters=12, step=0.05, monitor=lambda i, x, v: values.append(v)
    )
    assert rel(got, want) < 2e-5 and rel(seen, want) < 2e-5
    assert abs(float(values[0] / loss(x0)) - 1) < 1e-5
    with pytest.raises(TypeError, match="no gradient"):
        mr.Misfit(A, y, prior=P.TotalVariation((0, 1), 0.1))


def test_the_gradient_of_a_model_and_of_real_numbers(device):
    A, y = problem(device)
    M = mr.TorchFunction(lambda x: torch.exp(1j * x) * x, SHAPE, SHAPE)
    x = random(*SHAPE, seed=4, dtype=torch.float32).to(device)
    for F in (A, A @ M, M):
        data = y if F is not M else random(*SHAPE, seed=6).to(device)
        loss = mr.Misfit(F, data, lam=0.2)
        at = x.clone().requires_grad_()
        value = loss(at)
        (want,) = torch.autograd.grad(value, at)
        for _ in range(2):  # the second time in the arrays of the first
            found, g = loss._slope(x, True)
            assert g.dtype == x.dtype and rel(g, want) < 1e-5
            assert abs(found / float(value.detach()) - 1) < 1e-5
        got = mr.adam(loss, x, iters=8, step=0.05)
        assert rel(got, reference(loss, x, iters=8)) < 1e-4


def test_moments_in_half_precision(monkeypatch, device):
    """A size that is no whole number of runs too, and the least of both moments."""
    monkeypatch.setenv("MRLANG_HALVES", "1")
    x0, target = random(5, 131, 97), random(5, 131, 97, seed=1)
    scale = 10 ** random(5, 131, 97, seed=2).real.clamp(-3, 3)
    x0, target, scale = (v.to(device) for v in (x0, target, scale))

    def loss(x):
        d = x - target
        return (scale * (d.conj() * d).real).sum() + (x.abs().square() + 1).log().sum()

    def run(iters=150, large=0):
        monkeypatch.setattr(_native.Moving, "LARGE", large)
        return mr.adam(loss, x0, iters=iters, step=0.02)

    whole, halves = run(large=1 << 60), run()
    assert 0 < rel(halves, whole) < 3e-3
    assert abs(float(loss(halves) / loss(whole)) - 1) < 1e-3
    A, y = problem(device)
    fit = mr.Misfit(A, y)
    monkeypatch.setattr(_native.Moving, "LARGE", 1 << 60)
    want = mr.adam(fit, 0 * x0.new_ones(SHAPE), iters=40, step=0.05)
    monkeypatch.setattr(_native.Moving, "LARGE", 0)
    got = mr.adam(fit, 0 * x0.new_ones(SHAPE), iters=40, step=0.05)
    assert 0 < rel(got, want) < 3e-3
    monkeypatch.setenv("MRLANG_HALVES", "0")
    assert torch.equal(mr.adam(fit, 0 * x0.new_ones(SHAPE), iters=40, step=0.05), want)


def test_a_halved_moment_does_not_vanish_under_its_neighbours(monkeypatch):
    """One gradient 1e6 times the others of its run: they still descend, and no
    step is longer than Adam's may be."""
    monkeypatch.setenv("MRLANG_HALVES", "1")
    monkeypatch.setattr(_native.Moving, "LARGE", 0)
    x0, scale = torch.zeros(256, dtype=torch.complex64), torch.ones(256)
    scale[7] = 1e6
    far = []

    def loss(x):
        return (scale * (x - 1).abs().square()).sum()

    x = mr.adam(loss, x0, iters=60, step=0.01, monitor=lambda i, x, v: far.append(x.abs().max()))  # fmt: skip # noqa: E501
    assert max(float(b - a) for a, b in zip(far, far[1:], strict=False)) < 0.05
    assert float(loss(x)) < float(loss(x0)) and torch.isfinite(x.real).all()


@pytest.mark.parametrize("fails", ["loss", "monitor", "projection", "energy"])
def test_an_error_ends_the_run(fails):
    A, y = problem()
    calls = []

    def fail(*_):
        calls.append(1)
        if len(calls) == 3:
            raise KeyError("no more")

    def project(v, step):
        fail()
        return v

    class Energy(Wells):
        def _both(self, x):
            fail()
            return super()._both(x)

    loss = mr.Misfit(A, y, prior=Energy(0.1) if fails == "energy" else None)
    given = {
        "loss": {"loss": lambda x: fail() or x.abs().sum()},
        "monitor": {"loss": loss, "monitor": fail},
        "projection": {"loss": loss, "prior": project},
        "energy": {"loss": loss},
    }[fails]
    with pytest.raises(KeyError, match="no more"):
        mr.adam(x0=torch.zeros(SHAPE, dtype=torch.complex64), iters=9, **given)
    assert len(calls) == 3


def test_constraints_are_the_written_out_updates():
    """What a ball ties together has one scale, that of its size."""
    x0, target = [random(6, 50), random(8, dtype=torch.float64)], random(6, 50, seed=3)
    ball, box, steps, iters = P.Ball(1.1, 0), P.Box(0, 1), [0.1, 0.05], 60

    def loss(x):
        return (3 * (x[0] - target).abs() ** 2).sum() + (x[1] - 2).square().sum()

    got = mr.adam(loss, x0, iters=iters, step=steps, prior=[ball, box])
    xs = [x0[0].to(torch.complex128), x0[1].clone()]
    first, second = [0.0, 0.0], [0.0, 0.0]
    for t in range(1, iters + 1):
        gradients = [6 * (xs[0] - target), 2 * (xs[1] - 2)]
        sizes = [gradients[0].norm(dim=0, keepdim=True), gradients[1]]
        for k, prior in enumerate((ball, box)):
            first[k] = 0.9 * first[k] + 0.1 * gradients[k]
            second[k] = 0.999 * second[k] + 0.001 * sizes[k].square()
            scale = (second[k] / (1 - 0.999**t)).sqrt() + 1e-8
            moved = xs[k] - steps[k] * first[k] / (1 - 0.9**t) / scale
            xs[k] = prior.prox(moved, steps[k])
    for a, b in zip(got, xs, strict=True):
        assert rel(a, b) < 1e-5


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_the_kernels_of_a_card(tmp_path, monkeypatch):
    """The version for a card, compiled for the CPU."""
    import ctypes
    import types

    lib, calls = card_on_host.library("solvers", tmp_path), []
    room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)
    fn = lib.mrlang_cuda_descent
    fn.restype, fn.argtypes = ctypes.c_int64, [ctypes.c_void_p] * 3

    def descent(run, _threads):
        calls.append(1)
        return fn(run, room.data_ptr(), None)

    A, y = problem()
    fit, x0 = mr.Misfit(A, y, lam=0.1), 0.1 * A.H(y)
    waves = [random(6, 50), random(8, dtype=torch.float64), random(3, 70).real]
    limits = [P.Ball(1.1, 0), P.Box(0, 1), P.Ball(0.9, (0, 1))]

    def loss(x):
        first = (3 * (x[0] - 1).abs() ** 2).sum() + (x[1] - 2).square().sum()
        return first + (x[2] - 1).square().sum()

    def solves():
        for large in (1 << 60, 0):
            monkeypatch.setattr(_native.Moving, "LARGE", large)
            for prior in PRIORS.values():
                yield mr.adam(fit, x0, iters=9, step=0.05, prior=prior)
            yield mr.adam(
                *(fit, x0), iters=9, step=0.05, monitor=lambda i, x, v: float(v) < 0
            )
            yield from mr.adam(loss, waves, iters=30, step=0.1, prior=limits)

    wanted = list(solves())
    card = types.SimpleNamespace(mrlang_cpu_descent=descent)
    monkeypatch.setattr(_native, "solver_library", lambda kind, wide=False: card)
    for got, want in zip(solves(), wanted, strict=True):
        assert rel(got, want) < 1e-4
    assert len(calls) == 2 * (len(PRIORS) + 2)
