"""Gauss-Newton's loop in C++ against the one in Python (``_model.py``)."""

import ctypes
import types

import card_on_host
import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as forward_ad
from mrlang import _model, _native
from mrlang._runtime import solver_library
from test_native_solvers import Dense

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


C64 = torch.complex64


def gen(seed):
    return torch.Generator().manual_seed(seed)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def fit(device="cpu", n=24):
    """Coil data of a fingerprinting scan, in five coefficients."""
    g = gen(0)
    T1 = 300 + 2700 * torch.rand(n, n, generator=g)
    T2 = 20 + 280 * torch.rand(n, n, generator=g)
    s = mr.MRF(60 * torch.rand(200, generator=g), 12.0, TI=20.0)
    basis = torch.randn(200, 5, dtype=torch.complex64, generator=g)
    basis = torch.linalg.qr(basis)[0].mT.contiguous().to(device)
    M = s.operator((n, n), "T1", "T2", basis=basis)
    maps = torch.randn(4, 1, n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(5, n, n, generator=g) > 0.5).float()
    C = mr.Coils(maps.to(device), (5, n, n))
    E = mr.Sampling(mask.to(device), C.oshape) @ mr.FFT(C.oshape, axes=(2, 3)) @ C
    true = M.initial(1.0, T1=T1.to(device), T2=T2.to(device))
    x0 = M.initial(1.0, T1=1000.0 + 0 * T1.to(device), T2=80.0 + 0 * T2.to(device))
    return E, M, E(M(true)), x0


def recovery(device="cpu", n=24):
    """The same encoding around five times of an inversion recovery, whose three
    unknowns are about one."""
    E = fit(device, n)[0]
    M = mr.LookLocker(torch.linspace(0.1, 3, 5, device=device), (n, n))
    size = torch.tensor([0.2, 1.0, 1.4], device=device)[:, None, None]
    true = size * (1 + 0.3 * torch.rand(3, n, n, generator=gen(5)).to(device))
    return E, M, E(M(true + 0j)), size.expand(3, n, n) + 0j


def near(x):
    """Tissue some way off, so that the misfit is no rounding error."""
    return x * torch.tensor([1.3, 0.8, 1.1], device=x.device)[:, None, None]


def both(solve, monkeypatch):
    calls = []
    native = _native.gauss_newton
    with monkeypatch.context() as m:
        m.setattr(
            _native, "gauss_newton", lambda *a, **k: calls.append(1) or native(*a, **k)
        )
        got = solve()
        assert calls, "the loop in Python ran"
        m.setattr(_model, "_native_solver", lambda *_: False)
        return got, solve()


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the solver module is not built")


CASES = {
    "plain": {},
    "regularised": {"lam": 0.05},
    "undamped": {"damping": 0.0, "lam": 1.0},
    "preconditioned": {"precond": True, "lam": 1e-3},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("encoded", [True, False])
def test_gauss_newton(device, name, encoded, monkeypatch):
    E, M, y, x0 = fit(device)
    how = {"iters": 8, "cg_iters": 8, **CASES[name]}
    if how.pop("precond", False):
        if not encoded:
            pytest.skip("nothing to precondition")
        how["precond"] = mr.Circulant(E)
    F, y = (E @ M, y) if encoded else (M, M(near(x0)))

    def solve():
        seen = []
        x = mr.gauss_newton(F, y, x0, callback=lambda i, v: seen.append((i, v)), **how)
        return x, seen

    (x, seen), (want, wanted) = both(solve, monkeypatch)
    assert rel(x, want) < 1e-4
    assert [i for i, _ in seen] == [i for i, _ in wanted] == list(range(8))
    for (_, a), (_, b) in zip(seen, wanted, strict=True):
        assert rel(a, b) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("lam", [0.0, 0.01])
@pytest.mark.parametrize("held", [1, 2])
def test_steps_that_are_refused(device, real, lam, held, monkeypatch):
    """Gauss-Newton overshoots on an arctangent from beyond 1.4.  With one
    derivative held for two, that of the point before is made again."""
    if held == 1:
        monkeypatch.setattr(_native, "SINGLE", 0)
    dtype = torch.float32 if real else C64

    def model(x):
        return torch.atan(x).to(C64)

    x0 = torch.linspace(1.5, 3, 18, device=device).reshape(2, 9).to(dtype)
    y = model(0.1 * x0)
    F = mr.TorchFunction(model, (2, 9), (2, 9))
    taken = []

    def solve():
        seen = [x0]
        x = mr.gauss_newton(
            *(F, y, x0), iters=12, lam=lam, callback=lambda _, v: seen.append(v)
        )
        taken.append(
            [not torch.equal(a, b) for a, b in zip(seen, seen[1:], strict=False)]
        )
        return x

    x, want = both(solve, monkeypatch)
    assert x.dtype == want.dtype == dtype
    # After 7 steps the misfit is at 1e-6 of the data and rounding decides whether
    # the next step is taken.
    first, second = (steps[:7] for steps in taken)
    assert first == second and not all(first) and any(first)
    assert rel(x, want) < 1e-3


class Arctangent(mr.NonlinearOperator):
    """Full steps of Gauss-Newton go ever further from zero beyond 1.39."""

    ishape = oshape = (2, 9)

    def __init__(self):
        self.asked = 0

    def _evaluate(self, x):
        self.asked += 1
        return torch.atan(x.real).to(C64)

    def linearize(self, x):
        return mr.Diagonal((1 / (1 + x.real**2)).to(C64))


def far(device):
    x0 = torch.linspace(1.5, 6, 18, device=device).reshape(2, 9).to(C64)
    return Arctangent(), torch.atan(0.1 * x0.real).to(C64), x0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("held", [1, 2])
@pytest.mark.parametrize("how", [{"damping": 0.0}, {"damping": 1e-3}, {"lam": 1e-3}])
def test_a_search_shortens_steps(device, held, how, monkeypatch):
    if held == 1:
        monkeypatch.setattr(_native, "SINGLE", 0)
    F, y, x0 = far(device)

    def solve(**more):
        costs, lam = [], how.get("lam", 0.0)

        def see(_, x):
            away = lam**0.5 * (x - x0)
            costs.append(torch.stack([F(x) - y, away]).norm())

        x = mr.gauss_newton(F, y, x0, iters=9, callback=see, **how, **more)
        return x, torch.stack(costs)

    (x, costs), (want, _) = both(lambda: solve(search=True), monkeypatch)
    assert rel(x, want) < 1e-3
    assert (costs[1:] <= 1.001 * costs[:-1] + 1e-3 * y.norm()).all()
    if how.get("damping") == 0:
        assert rel(x, 0.1 * x0) < 1e-3 and not rel(solve()[0], 0.1 * x0) < 10


@pytest.mark.parametrize("device", DEVICES)
def test_a_search_in_irgnm(device):
    F, y, x0 = far(device)
    how = {"iters": 14, "alpha": 1e-2, "redu": 3.0}
    x = mr.irgnm(F, y, x0, x0, search=True, **how)
    assert rel(x, 0.1 * x0) < 1e-3 and not rel(mr.irgnm(F, y, x0, x0, **how), x) < 1
    block = mr.IRGNMBlock(alpha=1e-2, redu=3.0, search=True)
    state = block.start(F, y, x0, x0)
    for _ in range(14):
        state = block(state)
    assert rel(state.x, x) < 1e-4
    # A derivative is that of a full step.
    data = y.clone().requires_grad_()
    mr.irgnm(F, data, x0, x0, search=True, **how).real.sum().backward()
    assert rel(data.grad.real, 1 + (0.1 * x0.real) ** 2) < 1e-2
    with pytest.raises(ValueError, match="search"):
        mr.irgnm(F, y, x0, search=True, inner=lambda N, b: b)
    with pytest.raises(ValueError, match="search"):
        mr.irgnm(F, y, x0, search=True, prior=lambda z, step: z)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("real", [False, True])
def test_a_search_with_a_prior(device, real):
    """Every step lowers its own cost, constraints are kept, and where full steps
    are good nothing changes."""
    P = mr.priors
    F, y, x0 = far(device)
    x0 = x0.real.contiguous() if real else x0
    l1, bound = P.L1(0.1), P.RealAbove(0.2)
    ridge = torch.tensor([0.0, 1.0], device=device)[:, None]
    how = {"iters": 14, "alpha": 1e-2, "redu": 3.0, "prior": l1}
    how |= {"cg_iters": 60, "ridge": ridge}
    x = mr.irgnm(F, y, x0, search=True, **how)
    assert x.dtype == x0.dtype
    want = 0.1 * x0.real
    assert (
        rel(x.real, want) < 1e-2 and not rel(mr.irgnm(F, y, x0, **how).real, want) < 1
    )
    bounded = how | {"prior": P.Successive(l1, bound)}
    x_in = mr.irgnm(F, y, x0, search=True, **bounded)
    assert rel(x_in.real, want.clamp(min=0.2)) < 1e-2 and x_in.real.min() >= 0.2
    assert real or not x_in.imag.any()

    del how["iters"]
    block = mr.IRGNMBlock(search=True, **how)

    def cost(x, k):
        pulled = l1(x) + 0.5 * (ridge * x.abs() ** 2).sum()
        return float(0.5 * (F(x) - y).norm() ** 2 + block.weight(k) * pulled)

    state, shorter = block.start(F, y, x0), 0
    full = mr.IRGNMBlock(**how)
    with torch.no_grad():
        for k in range(14):
            new = block(state)
            assert cost(new.x, k) <= cost(state.x, k) + 1e-5 * float(y.norm() ** 2)
            shorter += rel(full(state).x, new.x) > 1e-5
            state = new
    assert rel(state.x, x) < 1e-3 and 0 < shorter < 10

    near = 0.2 * x0
    y, asked, found = torch.atan(0.5 * x0.real).to(C64), [], []
    for search in (False, True):
        F.asked = 0
        found.append(mr.irgnm(F, y, near, iters=4, search=search, **how))
        asked.append(F.asked)
    assert rel(*found) < 1e-5 and asked[1] == asked[0] + 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [mr.gauss_newton, mr.irgnm])
def test_a_search_costs_nothing_where_full_steps_do(solver, device):
    """But the last step of ``irgnm``, which nothing else looks at."""
    F, y, x0 = far(device)
    x0 = 0.2 * x0
    y, asked, found = torch.atan(0.5 * x0.real).to(C64), [], []
    for search in (False, True):
        F.asked = 0
        found.append(solver(F, y, x0, iters=4, search=search))
        asked.append(F.asked)
    assert rel(*found) < 1e-6
    assert asked[1] - asked[0] == (solver is mr.irgnm)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [mr.gauss_newton, mr.irgnm])
def test_voxels_on_their_own_keep_small_matrices(solver, device, monkeypatch):
    """The same fit as with an encoding that does nothing, where the Jacobian is
    kept whole; also its gradients, and a few voxels at a time."""
    from mrlang import _sequences

    g, n = gen(4), 24
    T1 = (300 + 2700 * torch.rand(n, n, generator=g)).to(device)
    T2 = (20 + 280 * torch.rand(n, n, generator=g)).to(device)
    M = mr.MRF(60 * torch.rand(60, generator=g), 12.0, TI=20.0).operator(
        (n, n), "T1", "T2", bounds={"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
    )
    x0 = M.initial(1.0, T1=T1, T2=T2)
    y = M(near(x0))
    way = torch.randn(y.shape, dtype=C64, generator=g).to(device)
    how = {"iters": 6, "cg_iters": 8}
    if solver is mr.gauss_newton:
        how["lam"] = 0.01

    def solve(F):
        data = y.clone().requires_grad_()
        x = solver(F, data, x0, **how)
        x.abs().square().sum().backward()
        ahead = None
        if solver is mr.gauss_newton:
            with forward_ad.dual_level():
                ahead = solver(F, forward_ad.make_dual(y, way), x0, **how)
                ahead = forward_ad.unpack_dual(ahead).tangent
        with torch.no_grad():
            return x.detach(), data.grad, ahead, solver(F, y, x0, **how)

    want = solve(mr.Identity(M.oshape) @ M)
    for slab in (1 << 26, 1 << 17):
        monkeypatch.setattr(_sequences, "SLAB", {device: slab})
        assert (len(M._slabs(torch.device(device))) > 1) == (slab < 1 << 26)
        for a, b in zip(solve(M), want, strict=True):
            assert (a is None and b is None) or rel(a, b) < 1e-3


class Quadratic(mr.NonlinearOperator):
    """``A x + x^2`` in double precision, for which no kernels are shipped."""

    def __init__(self, n=12):
        g = gen(2)
        self.A = torch.eye(n) + 0.1 * torch.randn(n, n, dtype=C64, generator=g)
        self.A = self.A.to(torch.complex128)
        self.ishape = self.oshape = (n,)

    def _evaluate(self, x):
        return self.A @ x + x**2

    def linearize(self, x):
        J = Dense(mr.Identity(self.ishape))
        J.G = self.A + torch.diag(2 * x)
        return J


def test_double_precision(monkeypatch):
    F = Quadratic()
    true = torch.randn(12, dtype=torch.complex128, generator=gen(3))
    y, x0 = F(true), true + 0.3

    def solve():
        return mr.gauss_newton(F, y, x0, iters=8, cg_iters=30)

    x, want = both(solve, monkeypatch)
    assert x.dtype == torch.complex128
    assert rel(x, want) < 1e-10 and rel(F(x), y) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precond", [True, False])
@pytest.mark.parametrize("pulled", [True, False])
def test_irgnm(device, precond, pulled, monkeypatch):
    E, M, y, x0 = fit(device)
    how = {"iters": 7, "cg_iters": 8, "precond": mr.Circulant(E) if precond else None}
    xref = x0 if pulled else None
    x, want = both(lambda: mr.irgnm(E @ M, y, x0, xref, **how), monkeypatch)
    assert rel(x, want) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["wavelet", "low rank", "python", "real"])
def test_irgnm_with_a_prior(device, kind, monkeypatch):
    """BART's moba: shifts are drawn as by the loop in Python, a step after the
    other, and every step stops where that one stops."""
    E, M, y, x0 = recovery(device)
    P = mr.priors
    kinds = {
        "wavelet": lambda: P.Parts(
            (1, P.Wavelet((-2, -1), 0.05)), (2, P.RealAbove(1e-3))
        ),
        "low rank": lambda: P.LocallyLowRank((-2, -1), 0.05, 0, block=5),
        "python": lambda: lambda z, step: mr.soft_threshold(z, 0.1 * step),
        "real": lambda: P.L1(0.1),
    }
    if kind == "real":
        x0 = x0.real.contiguous()
    iters, how = 5, {"cg_iters": 30, "cg_tol": 1e-2, "alpha_min": 1e-3}
    how["relax"] = 2, 0.5
    how["ridge"] = torch.tensor([0.0, 1.0, 1.0], device=device)[:, None, None]

    def solve():  # a prior draws other shifts the next time
        return mr.irgnm(E @ M, y, x0, iters=iters, prior=kinds[kind](), **how)

    x, want = both(solve, monkeypatch)
    assert x.dtype == x0.dtype
    for got, w, start in zip(x, want, x0, strict=True):
        assert rel(got, w) < 2e-4 < rel(w, start)

    block = mr.IRGNMBlock(prior=kinds[kind](), **how)
    state = block.start(E @ M, y, x0)
    # With gradients on, a step with a function as its prior is arranged in Python, as
    # what that learns is not known, and rounds differently.
    with torch.no_grad():
        for _ in range(iters):
            state = block(state)
    # Data off by their last digit move the image by 1.2e-5.
    assert rel(state.x, x) < 5e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sparse", [True, False])
def test_a_search_in_a_series_with_an_encoding_per_image(device, sparse, monkeypatch):
    """The misfit without the images of all coils, against the one with them."""
    from mrlang._joint import FrameByFrame

    n, times = 16, torch.linspace(0.05, 3, 12, device=device)
    G = mr.JointCoils(mr.LookLocker(times, (n, n)), 3)
    angles = torch.arange(12 * 6).reshape(12, 6) * 1.9416
    ways = torch.stack([angles.cos(), angles.sin()], -1)[..., None, :]
    k = (torch.arange(2 * n) - n)[:, None] / 2 * ways
    F = mr.DynamicNUFFT(k.contiguous().to(device), G.oshape) @ G
    true = G.initial(1.0, device=device)
    away = torch.randn(true.shape, dtype=C64, generator=gen(6)).to(device)
    true[3:] = 100 * away[3:]
    y, x0 = F(true), true.clone()
    x0[0] = 8.0  # a rate this far off sends the first steps too far
    x0[3:] *= 0.5
    how = {"iters": 6, "cg_iters": 30, "alpha": 0.1, "alpha_min": 1e-3}
    if sparse:
        how["prior"] = mr.priors.Parts((3, mr.priors.L1(0.05)), (G.pages, None))
    else:
        how["xref"] = x0
    x = mr.irgnm(F, y, x0, search=True, **how)
    full = mr.irgnm(F, y, x0, **how)
    assert x.isfinite().all() and not rel(full, x) < 1e-2  # some step was shorter
    if sparse:
        assert (F(x) - y).norm() < 0.1 * (F(full) - y).norm()
    with monkeypatch.context() as m:
        m.setattr(FrameByFrame, "serves", staticmethod(lambda *_: False))
        assert rel(mr.irgnm(F, y, x0, search=True, **how), x) < 5e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sparse", [True, False])
def test_irgnm_of_a_series_with_an_encoding_per_image(device, sparse, monkeypatch):
    """The images of all coils are held nowhere (``_joint.FrameByFrame``)."""
    n, times = 16, torch.linspace(0.05, 3, 12, device=device)
    G = mr.JointCoils(mr.LookLocker(times, (n, n)), 3)
    angles = torch.arange(12 * 6).reshape(12, 6) * 1.9416
    ways = torch.stack([angles.cos(), angles.sin()], -1)[..., None, :]
    k = (torch.arange(2 * n) - n)[:, None] / 2 * ways
    F = mr.DynamicNUFFT(k.contiguous().to(device), G.oshape) @ G
    x0 = G.initial(1.0, device=device)
    away = torch.randn(x0.shape, dtype=C64, generator=gen(6)).to(device)
    x0[3:] = 100 * away[3:]  # without coils there is no signal
    y = F(x0 + torch.cat([0.1 * away[:3].real, 30 * away[3:].roll(1, -1)]))
    # Pulled to where it starts: towards zero the steps leave the solution, and what
    # is rounded differs by 1e-4 to 1e-1 at the end, more so with many threads.
    # After 15 inner steps data off by 1e-7 move the maps by 2e-4, after 8 by 1e-5.
    how = {"iters": 4, "cg_iters": 8, "alpha": 0.01, "alpha_min": 1e-3, "xref": x0}
    close = 1e-4 if device == "cpu" else 5e-4  # 2e-7 on a processor, 1.02e-4 on an A40
    if sparse:
        how["alpha"], how["cg_iters"], close = 1.0, 15, 2e-3
        del how["xref"]
        P = mr.priors
        how["prior"] = P.Parts((3, P.L1(0.05, joint_axes=0)), (G.pages, None))
    x, want = both(lambda: mr.irgnm(F, y, x0, **how), monkeypatch)
    for part in (slice(3), slice(3, None)):
        assert rel(x[part], want[part]) < close
        assert rel(want[part], x0[part]) > 3e-3


@pytest.mark.parametrize("solver", [mr.gauss_newton, mr.irgnm])
def test_gradients(solver, monkeypatch):
    E, M, y, x0 = fit()
    how = {"iters": 5, "cg_iters": 8} | (
        {"lam": 0.1} if solver is mr.gauss_newton else {}
    )

    def solve():
        data = y.clone().requires_grad_()
        solver(E @ M, data, x0, **how).abs().square().sum().backward()
        return data.grad

    assert rel(*both(solve, monkeypatch)) < 1e-3


@pytest.mark.parametrize("fails", ["model", "callback"])
def test_an_error_on_the_way_comes_out(fails):
    calls = []

    def model(x):
        calls.append(1)
        if fails == "model" and len(calls) > 3:
            raise KeyError("no more")
        return x * x

    def callback(i, x):
        if fails == "callback" and i == 2:
            raise KeyError("no more")

    x0 = torch.ones(5, 1)
    F = mr.SignalModel(model)
    with pytest.raises(KeyError, match="no more"):
        mr.gauss_newton(F, 2 * x0.mT.to(C64), x0, callback=callback)


def test_the_input_is_left_alone():
    E, M, y, x0 = fit(n=8)
    kept = y.clone(), x0.clone()
    mr.gauss_newton(E @ M, y, x0, iters=3, lam=0.1)
    assert torch.equal(y, kept[0]) and torch.equal(x0, kept[1])


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_the_kernels_of_a_card(tmp_path, monkeypatch):
    """The version for a card, compiled for the CPU."""
    lib = card_on_host.library("solvers", tmp_path)
    fn, same = lib.mrlang_cuda_gauss_newton, solver_library("cpu")
    fn.restype = ctypes.c_int64
    fn.argtypes = [ctypes.c_void_p] * 3
    room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)
    calls = []

    def call(run, _threads):
        calls.append(1)
        return fn(run, room.data_ptr(), None)

    card = types.SimpleNamespace(
        mrlang_cpu_gauss_newton=call, mrlang_cpu_layer=same.mrlang_cpu_layer
    )
    E, M, y, x0 = fit(n=12)
    prior = mr.priors.L1(1e-3)
    solves = [
        lambda: mr.gauss_newton(E @ M, y, x0, iters=4, cg_iters=5, lam=0.05),
        lambda: mr.gauss_newton(M, M(near(x0)), x0, iters=4, cg_iters=5),
        lambda: mr.irgnm(E @ M, y, x0, x0, iters=4, cg_iters=5),
        lambda: mr.irgnm(E @ M, y, near(x0), iters=4, cg_tol=1e-2, prior=prior),
        lambda: mr.gauss_newton(*far("cpu"), iters=5, search=True),
        lambda: mr.irgnm(*far("cpu"), iters=5, alpha=1e-2, search=True),
    ]
    wanted = [solve() for solve in solves]
    monkeypatch.setattr(_native, "solver_library", lambda kind, wide=False: card)
    for solve, want in zip(solves, wanted, strict=True):
        assert rel(solve(), want) < 1e-4
    assert len(calls) == len(solves)


@pytest.mark.parametrize("learned", ["maps", "field", "data"])
@pytest.mark.parametrize("fit", ["gauss_newton", "irgnm"])
def test_gradient_by_what_a_fit_is_made_of_with_a_misfit_left(fit, learned):
    """The model is linear in its unknowns, so that no curvature is left out, and a
    tenth of the data is nothing the model can explain."""

    def random(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.complex64)

    rng, n = torch.Generator().manual_seed(5), 8
    times = torch.arange(1.0, 6.0)
    given = {"maps": random(3, n, n), "field": random(n, n).real / 3}
    given["data"] = 2 * given["maps"][:, None] + random(3, 5, n, n) / 4
    # Of the same draws each time: some directions have next to no derivative, and
    # differences in single precision do not find it.
    along = {
        k: torch.randn(v.shape, generator=rng, dtype=v.dtype) for k, v in given.items()
    }
    seen = random(n, n, 2)

    def solved(step):
        held = {k: v + step * along[k] * (k == learned) for k, v in given.items()}
        turn = held["field"][..., None] * times

        def model(x):  # its real and imaginary part, that turns
            return torch.complex(x[..., :1], x[..., 1:]) * torch.exp(1j * turn)

        F = mr.Coils(held["maps"], (5, n, n)) @ mr.SignalModel(model)
        x = torch.zeros(n, n, 2)
        if fit == "gauss_newton":
            x = mr.gauss_newton(F, held["data"], x, lam=0.5, iters=20)
        else:
            x = mr.irgnm(F, held["data"], x, alpha=0.5, alpha_min=0.5, iters=8)
        return (x * seen.real).sum()

    step = torch.zeros((), requires_grad=True)
    (found,) = torch.autograd.grad(solved(step), step)
    want = (solved(2e-3) - solved(-2e-3)) / 4e-3
    assert float(found) == pytest.approx(float(want), rel=5e-3)


def test_opaque_step_ownership_and_terminal():
    import weakref

    native = _model.extension()
    if native is None:
        pytest.skip("needs native call module")
    seen = []

    def advance(x):
        if len(seen) > 1:
            assert seen[-2]() is None
        y = x + 2
        seen.append(weakref.ref(y))
        return y

    x = torch.tensor(1.0)
    assert native.recurrence(0, x, advance, advance) is x
    assert native.recurrence(4, x, advance, lambda z: z.square()) == 49
    assert all(ref() is None for ref in seen)
    with pytest.raises(ValueError, match="stopped"):
        native.recurrence(
            3, x, lambda _: (_ for _ in ()).throw(ValueError("stopped")), advance
        )
    assert len(seen) == 3


@pytest.mark.parametrize("recorded", [True, False])
def test_fit_series_direct_output_and_gradient(recorded):
    import weakref

    x = torch.arange(30.0).reshape(2, 3, 5).transpose(0, 1).requires_grad_()
    seed = torch.randn(5, generator=torch.Generator().manual_seed(151)).expand_as(x)
    seen = []

    def solve(y, start, xref):
        assert xref is None
        if not recorded and seen:
            assert seen[-1]() is None
        value = y.square() + 2 * start
        seen.append(weakref.ref(value))
        return value

    with torch.set_grad_enabled(recorded):
        y = _model._each_fit(solve, (3, 2), x, seed, None)
    torch.testing.assert_close(y, x.square() + 2 * seed)
    if recorded:
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], 2 * x)
    else:
        assert not y.requires_grad
        assert all(ref() is None for ref in seen)


def test_opaque_recurrence_preserves_recorded_last_step():
    from dataclasses import replace

    # A user-supplied linear solve remains a framework callback. Only
    # the final transition may retain the graph of its right hand side.
    shape = (5, 7)
    a = torch.linspace(0.7, 1.4, 35).view(shape)
    op = mr.Diagonal(a)
    x = torch.zeros(shape, dtype=torch.complex64)
    rhs = torch.randn(
        shape, dtype=x.dtype, generator=torch.Generator().manual_seed(151)
    ).requires_grad_()
    seen = []

    def step(normal, b):
        seen.append(torch.is_grad_enabled())
        return 0.125 * b

    result = mr.irgnm(op, rhs, x, iters=4, first=2, inner=step, relax=(4, 0.3))
    assert seen == [False, False, False, True]
    block = mr.IRGNMBlock(inner=step, relax=(4, 0.3))
    state = replace(block.start(_model.as_nonlinear(op), rhs, x, None), k=2)
    with torch.no_grad():
        for _ in range(3):
            state = block(state)
    ref = block(state).x
    torch.testing.assert_close(result, ref)
    for value in (result, ref):
        (g,) = torch.autograd.grad(value.real.sum(), rhs)
        torch.testing.assert_close(g, 0.125 * a.to(x.dtype))
