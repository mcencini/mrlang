"""The loops of runtime/smooth.h against those in Python (``_smooth.py``)."""

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _native, _smooth
from mrlang._runtime import solver_library

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SHAPE = (9, 10, 8)


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the solver module is not built")


def random(seed, device="cpu", dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(SHAPE, dtype=dtype, generator=g).to(device)


def rel(a, b):
    return float((a - b).norm() / b.norm())


class Wells:
    """``sum w log(1 + |x|^2 / s)``: not convex, and steep around zero."""

    def __init__(self, weight, size=0.05):
        self.weight, self.size, self.values, self.slopes = weight, size, 0, 0

    def __call__(self, x):
        self.values += 1
        return self.weight * (x.abs().double() ** 2 / self.size).log1p().sum()

    def _both(self, x):
        self.slopes += 1
        value = self.weight * (x.abs().double() ** 2 / self.size).log1p().sum()
        return value, 2 * self.weight * x / (self.size + x.abs() ** 2)

    def gradient(self, x):
        return self._both(x)[1]


def encoding(device="cpu"):
    maps = torch.stack([random(k, device) for k in range(3)])
    mask = random(9, device).real > 0
    return mr.Sense(maps, mask=mask)


def in_python(solve, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(_native, "library", lambda *_: None)
        return solve()


def cases(device="cpu", dtype=torch.complex64):
    """The solves, and the iterations of each."""
    A = encoding(device)
    x = random(5, device) * (random(6, device).real > 0.5)
    b = A.H(A(x)) + 0.1 * random(7, device)
    near = random(8, device, dtype)
    return {
        "an encoding": lambda g: _smooth._nmapg(A.N, b, g, None, 12, 0, None, None),
        "a start": lambda g: _smooth._nmapg(A.N, b, g, near, 12, 0, 0.1, None),
        "a tolerance": lambda g: _smooth._nmapg(A.N, b, g, None, 90, 1e-2, None, None),
        "a number": lambda g: _smooth._nmapg(2.0, near, g, None, 12, 0, None, None),
        "known curvature": lambda g: _smooth._descend(
            g, near, 9.0, (-0.25 * 8, 8.0), 50, 1e-4
        ),
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", cases())
def test_as_in_python(device, case, monkeypatch):
    solve = cases(device)[case]
    ours, theirs = Wells(0.2), Wells(0.2)
    got = solve(ours)
    want = in_python(lambda: solve(theirs), monkeypatch)
    assert rel(got, want) < 1e-4
    # The same steps, not only the same end.
    assert (ours.values, ours.slopes) == (theirs.values, theirs.slopes)


def test_in_double_precision(monkeypatch):
    for case in ("a number", "known curvature"):
        solve = cases(dtype=torch.complex128)[case]
        got, want = solve(Wells(0.2)), in_python(
            lambda s=solve: s(Wells(0.2)), monkeypatch
        )
        assert got.dtype == torch.complex128 and rel(got, want) < 1e-11


def test_both_ways_down_are_taken(monkeypatch):
    """Not good enough, a step is taken from the last image as well."""
    A, ours, theirs = encoding(), Wells(1.0, 5e-4), Wells(1.0, 5e-4)
    b = A.H(A(random(5))) + 0.1 * random(7)
    given = random(8), 12, 0, None, None
    got = _smooth._nmapg(A.N, b, ours, *given)
    want = in_python(lambda: _smooth._nmapg(A.N, b, theirs, *given), monkeypatch)
    assert (ours.values, ours.slopes) == (theirs.values, theirs.slopes)
    assert ours.slopes > 12
    assert rel(got, want) < 1e-2  # steep wells: rounding decides which one


def test_the_monitor_and_what_it_raises():
    A, seen = encoding(), []
    b = A.H(A(random(5)))
    x = mr.nmapg(
        *(A.N, b, Wells(0.2)),
        iters=5,
        tol=0,
        monitor=lambda i, x: seen.append(x.clone()),
    )
    assert len(seen) == 5 and torch.equal(seen[-1], x)

    def stop(i, x):
        raise KeyError(i)

    with pytest.raises(KeyError):
        mr.nmapg(A.N, b, Wells(0.2), monitor=stop)


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_the_kernels_of_a_card(tmp_path, monkeypatch):
    """The version for a card, compiled for the CPU."""
    import ctypes
    import types

    lib, calls = card_on_host.library("solvers", tmp_path), []
    room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)

    def of(name):
        fn = getattr(lib, f"mrlang_cuda_{name}")
        fn.restype, fn.argtypes = ctypes.c_int64, [ctypes.c_void_p] * 4

        def call(run, buffers, _threads):
            calls.append(name)
            return fn(run, buffers, room.data_ptr(), None)

        return call

    solves = cases()
    wanted = {name: solve(Wells(0.2)) for name, solve in solves.items()}
    card = types.SimpleNamespace(
        mrlang_cpu_nmapg=of("nmapg"), mrlang_cpu_downhill=of("downhill")
    )
    monkeypatch.setattr(_native, "solver_library", lambda kind, wide=False: card)
    for name, solve in solves.items():
        assert rel(solve(Wells(0.2)), wanted[name]) < 1e-4
    assert calls == ["nmapg"] * 4 + ["downhill"]


@pytest.mark.parametrize("weight", [1e-3, 1.0, 50.0])  # the last one is not convex
@pytest.mark.parametrize("normal", [0.5, lambda v: 0.5 * v])
def test_the_system_of_the_gradient(weight, normal, monkeypatch):
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), weight, sigma=0.05)
    x, w = random(20), random(21)
    bend = prior._bending(0.1 * x, x.device)(0)

    def solve():
        return _smooth._inverse(bend, normal, w, 20)

    assert rel(solve(), in_python(solve, monkeypatch)) < 1e-5


def test_the_systems_of_several_images_one_after_another():
    """As exact together as one solve of all, whatever their sizes; one is zero."""
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.05, sigma=0.05)
    sizes = (1.0, 0.1, 0.0, 1e-3)
    x, w = (torch.stack([a * random(k) for a in sizes]) for k in (24, 25))
    c, bend = 0.5, prior._bending(0.1 * x, x.device)
    u = _smooth._inverses(bend, c, w, 50, 3)
    left = w - c * u
    for k, (v, into) in enumerate(zip(u, left, strict=True)):
        bend(k)(-v, into)
    assert left.norm() < 1.5e-5 * w.norm()
    assert not u[2].any()
    alone = _smooth._inverse(bend(1), c, w[1], 50, 1e-7)
    assert rel(u[1], alone) < 1e-3


def test_a_proximal_step_from_nearby(monkeypatch):
    """The loop in C++ and that in Python, from an image that is not ``v``."""
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.05, sigma=0.05)
    v = 0.3 * random(22)
    exact = _smooth.proximal(prior, v, 2.0, 500, 1e-6)

    def step():
        with _native.starting(prior, exact + 0.01 * random(23)):
            return prior.prox(v, 2.0)

    assert rel(step(), exact) < 3e-4
    assert rel(in_python(step, monkeypatch), exact) < 3e-4
