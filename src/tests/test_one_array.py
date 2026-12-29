"""ADMM with one array for a prior's split and dual, and finite differences in
the solver's own passes (runtime/common/differences.h): the numbers of the
Python loop, which holds both, on the CPU and with the card's code compiled for
it."""

import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _loops, _native, _solvers, _splits
from mrlang._runtime import solver_library
from test_algebra import rel
from test_native_solvers import in_python

P = mr.priors


class Differences:
    """``mr.Gradient`` in PyTorch, for any shape and precision."""

    def __init__(self, shape, axes):
        self.axes = tuple(axes)
        self.ishape, self.oshape = tuple(shape), (len(self.axes), *shape)

    def __call__(self, x):
        return torch.stack([x.roll(-1, a) - x for a in self.axes])

    @property
    def H(self):
        return lambda y: sum(
            v.roll(1, a) - v for v, a in zip(y, self.axes, strict=True)
        )

    @property
    def N(self):
        return lambda x: self.H(self(x))


class Plain(P.TotalVariation):
    def transform(self, shape):
        return Differences(shape, sorted(a % len(shape) for a in self.axes))


def tv(*args, **options):
    """The prior for the C++ loop, and the same one for the Python loop."""
    return lambda: (P.TotalVariation(*args, **options), Plain(*args, **options))


def both(make):
    return lambda: (make(), make())


CASES = {
    "l1": ((9, 14), [both(lambda: P.L1(0.1))]),
    "joint l1": ((3, 9, 14), [both(lambda: P.L1(0.1, (0,)))]),
    "l2": ((9, 14), [both(lambda: P.L2(0.3))]),
    "positive": ((9, 14), [both(P.NonNegative)]),
    "tv": ((9, 14), [tv((0, 1), 0.1)]),
    "tv 1-D": ((40,), [tv((0,), 0.1)]),
    "tv 3-D": ((7, 8, 9), [tv((0, 1, 2), 0.1)]),
    "tv 4-D": ((5, 4, 3, 6), [tv((0, 1, 2, 3), 0.1)]),
    "tv, each direction": ((7, 8, 9), [tv((0, 1, 2), 0.1, isotropic=False)]),
    "tv, contrasts first": ((3, 7, 8), [tv((1, 2), 0.1, joint_axes=(0,))]),
    "tv, contrasts last": ((7, 8, 3), [tv((0, 1), 0.1, joint_axes=(2,))]),
    "tv in time": ((6, 7, 8), [tv((0,), 0.1)]),
    "tv, thin": ((1, 2, 9), [tv((0, 1, 2), 0.1)]),
    "tv, no weight": ((9, 14), [tv((0, 1), 0.0)]),
    "tv twice": ((5, 7, 8), [tv((1, 2), 0.1), tv((0, 2), 0.05)]),
    "tv, joint each": (
        (3, 7, 8),
        [tv((1, 2), 0.1, joint_axes=(0,), isotropic=False)],
    ),
    "tv, l1, positive": (
        (9, 14),
        [tv((0, 1), 0.1), both(lambda: P.L1(0.05)), both(P.NonNegative)],
    ),
    "tv, a function": (
        (9, 14),
        [tv((0, 1), 0.1), both(lambda: P.ImplicitPrior(lambda v: 0.9 * v))],
    ),
    "tv across parts": ((90, 100), [tv((0, 1), 0.1)]),
}

#: These need compiled kernels, which there are for single precision.
COMPILED = {"tv", "l1", "tv, l1, positive"}

RUNS = {
    "cold": {},
    "warm": {"warm": True, "cg_tol": 1e-3},
    "schedule": {"rho": [0.3, 0.6, 0.6, 1.5]},
    "hogwild": {"hogwild": True, "alpha": 1.0},
    "preconditioned": {"precond": True},
    "residuals": {"dynamic_rho": True, "mu": 1.1},
}


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    """The card's solvers for the CPU, by precision."""
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        return None
    made = {}
    for wide, real in ((False, "float"), (True, "double")):
        out = tmp_path_factory.mktemp(real)
        lib = card_on_host.library("solvers", out, f"-DMRLANG_REAL={real}")
        room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)
        made[wide] = types.SimpleNamespace()
        for name in ("layer", "halve", "unhalve"):
            fn = getattr(lib, f"mrlang_cuda_{name}")
            same = getattr(solver_library("cpu", wide), f"mrlang_cpu_{name}")
            fn.restype = same.restype
            fn.argtypes = [*same.argtypes[:-1], *[card_on_host.ctypes.c_void_p] * 2]

            def call(*args, fn=fn, room=room):  # the last one is the threads
                return fn(*args[:-1], room.data_ptr(), None)

            setattr(made[wide], f"mrlang_cpu_{name}", call)
    return made


def data(shape, dtype):
    torch.manual_seed(3)
    wide = torch.complex128
    b, d = torch.randn(shape, dtype=wide), torch.rand(shape, dtype=torch.float64) + 0.2
    real = torch.float64 if dtype == wide else torch.float32
    return b.to(dtype), d.to(real)


@pytest.mark.parametrize("where", ["cpu", "card"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("name", list(CASES))
def test_one_array_does_what_two_do(name, dtype, where, cards, monkeypatch):
    if solver_library("cpu", dtype == torch.complex128) is None:
        pytest.skip("the module is not built: tools/build_modules.py")
    if where == "card":
        if cards is None:
            pytest.skip("no g++ or no C++ sources")
        monkeypatch.setattr(
            _native, "solver_library", lambda kind, wide=False: cards[wide]
        )
    shape, makers = CASES[name]
    if where == "card" and name == "tv across parts":
        shape = (25, 40)  # its parts are smaller, and each entry has a thread
    b, d = data(shape, dtype)
    pairs = [make() for make in makers]
    bound = 1e-11 if dtype == torch.complex128 else 5e-6
    for run, given in RUNS.items():
        if run in ("preconditioned", "residuals") and (
            name not in COMPILED or dtype == torch.complex128
        ):
            continue
        if where == "card" and run not in ("warm", "schedule"):
            continue  # a thread for each of the card's takes long
        how = {
            "iters": 6 if where == "cpu" else 3,
            "cg_iters": 3,
            "cg_tol": 0.0,
            "rho": 0.5,
        } | given
        how["x0"] = b.flip(0) if how.pop("warm", False) else None
        if how.pop("precond", False):
            how["precond"] = mr.Diagonal((1 / (d + 1)).to(dtype))
        got = mr.admm(lambda v: d * v, b, [p for p, _ in pairs], **how)
        plain = [p for _, p in pairs]
        want = in_python(
            lambda plain=plain, how=how: mr.admm(lambda v: d * v, b, plain, **how),
            monkeypatch,
        )
        assert rel(got, want) < bound, run


def test_the_duals_come_out():
    """What a gradient needs: ``u`` for the last ``rho``, where ``w`` was."""
    b, d = data((9, 14), torch.complex128)
    priors = [P.TotalVariation((0, 1), 0.1), P.L1(0.05)]
    plain = [Plain((0, 1), 0.1), P.L1(0.05)]
    given = [0.5, 1.0], 5, {"iters": 3, "tol": 0.0, "check": 1}, None, 1.6
    balance = _solvers._Balance(0.0, 0.0, False, False, False, 3.0, 20.0)
    for hogwild in (False, True):
        rest = *given, balance, hogwild, None
        G = [p.transform(b.shape) for p in priors]
        x, u, rho = _splits.admm(lambda v: d * v, b, priors, G, *rest)
        G = [p.transform(b.shape) for p in plain]
        y, w, sigma = _solvers._admm(lambda v: d * v, b, plain, G, *rest)
        assert rel(x, y) < 1e-12
        # Python changes rho once more after the last step.
        for got, want in zip(u, w, strict=True):
            assert rel(rho * got, sigma * want) < 1e-11


def test_which_priors_take_one_array():
    b = torch.zeros(4, 6, 8, dtype=torch.complex64)

    def one(prior, balance=None):
        return _native.one_array(prior, prior.transform(b.shape), balance, b)

    assert one(P.TotalVariation((1, 2), 0.1)) and one(P.L1(0.1)) and one(P.L2(0.1))
    assert one(P.NonNegative())
    assert not one(P.Wavelet((1, 2), 0.1)) and not one(P.LocallyLowRank((1, 2), 0.1))
    assert not one(Plain((1, 2), 0.1))
    assert not one(P.TotalVariation((1, 2), 0.1), types.SimpleNamespace(wanted=True))


def test_coefficients_lie_where_the_gradient_was():
    """FISTA keeps the coefficients of a wavelet prior where its gradient is."""
    b, d = data((32, 32), torch.complex64)
    held = []
    old = _native.Pool.pointers

    def pointers(pool):
        made = old(pool)
        held.append({t.untyped_storage().data_ptr(): t for t in pool.buffers})
        return made

    with pytest.MonkeyPatch.context() as m:
        m.setattr(_native.Pool, "pointers", pointers)
        mr.fista(lambda v: d * v, b, P.Wavelet((0, 1), 0.1), step=0.5, iters=2)
    assert held and len(held[-1]) == 4  # x, z, the gradient, b


@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_a_function_has_the_memory_of_idle_arrays(solver, monkeypatch):
    shape = (512, 512)  # small arrays stay
    b, d = data(shape, torch.complex64)
    pools, spare = [], []
    make = _native.Pool.__init__

    def init(pool, *given):
        make(pool, *given)
        pools.append(pool)

    def idle(pool):
        if solver == "fista":
            return pool.at(_loops.G).untyped_storage().nbytes() == 0
        sizes = [t.numel() for t in pool.buffers if not t.untyped_storage().nbytes()]
        return sum(sizes) >= 2 * b.numel()  # of the conjugate gradients

    def shrink(v):
        spare.append(idle(pools[-1]))
        return 0.9 * v

    monkeypatch.setattr(_native.Pool, "__init__", init)
    priors = P.ImplicitPrior(shrink), P.TotalVariation((0, 1), 0.1)
    with torch.no_grad():
        if solver == "fista":
            mr.fista(lambda v: d * v, b, priors[0], step=0.5, iters=3)
        else:
            mr.admm(lambda v: d * v, b, priors, iters=3)
    assert len(spare) >= 2 and all(spare) and not idle(pools[-1])


@pytest.mark.parametrize("where", ["cpu", "card"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_the_derivative_of_a_shrinkage(dtype, where, cards, monkeypatch):
    """What a gradient is solved with, in the place of the proximal step."""
    if where == "card" and cards is None:
        pytest.skip("no g++ or no C++ sources")
    b, d = data((3, 7, 8), dtype)
    balance = _solvers._Balance(0.0, 0.0, False, False, False, 3.0, 20.0)
    iters = 6 if where == "cpu" else 2
    rest = [0.5], iters, {"iters": 3, "tol": 0.0, "check": 1}, None, 1.6, balance
    cases = [(None, ()), (None, (0,))]
    cases += [((1, 2), joint) for joint in [(0,), (0, 1), (), (1,)]]
    cases += [((0, 1, 2), (0,))]
    for axes, joint in cases:
        g = None if axes is None else mr.Gradient(b.shape, axes)
        plain = None if axes is None else Differences(b.shape, axes)
        shape = b.shape if g is None else g.oshape
        torch.manual_seed(4)
        point = torch.randn(shape, dtype=dtype)
        # Some entries fall below the threshold, and a weight of zero none.
        for weight in (0.4, 0.0):
            prior = P.Tangent(point, weight, joint)
            assert _native.one_array(prior, g, balance, b)
            with monkeypatch.context() as m:
                if where == "card":
                    m.setattr(_native, "solver_library", lambda _, w=False: cards[w])
                x, u, _ = _splits.admm(
                    lambda v: d * v, b, [prior], [g], *rest, False, None
                )
            y, w, _ = _solvers._admm(
                lambda v: d * v, b, [prior], [plain], *rest, False, None
            )
            bound = 1e-11 if dtype == torch.complex128 else 1e-5
            assert rel(x, y) < bound, (axes, joint, weight)
            assert float((u[0] - w[0]).norm()) < 2 * bound * float(b.norm())
            if g is None or dtype == torch.complex128:
                continue
            # The same from what the shrinkage made of the point, in halves, which each
            # operation reads as it lies.
            z = _solvers.soft_threshold(point.clone(), weight * 2.0, joint)
            half = P.Tangent(z, weight, joint, after=2.0)
            assert half.kept.dtype == torch.float16
            on = (z != 0).expand_as(point)
            assert rel(half.point[on], point[on]) < 5e-4 and not half.point[~on].any()
            with monkeypatch.context() as m:
                if where == "card":
                    m.setattr(_native, "solver_library", lambda _, w=False: cards[w])
                y, w, _ = _splits.admm(
                    lambda v: d * v, b, [half], [g], *rest, False, None
                )
            assert rel(y, x) < 1e-3 and rel(w[0], u[0]) < 2e-3
