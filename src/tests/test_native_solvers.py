"""The C++ solver loops against their Python versions, and their gradients
against finite differences and a dense solve."""

import copy
import ctypes
import gc
import math
import weakref

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _choices, _each, _loops, _native, _solvers, _splits, _stream
from mrlang._native import Pool, Program
from mrlang._runtime import solver_library
from test_algebra import DEVICES, cplx, matrix, rel


@pytest.fixture(autouse=True)
def single_precision(request, monkeypatch):
    """What these compare to a loop in Python is held as that holds it."""
    if "halves" not in request.node.name:
        monkeypatch.setenv("MRLANG_HALVES", "0")


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the module is not built: tools/build_modules.py")


def problem(device, shape=(12, 10)):
    maps = cplx(3, *shape, seed=1).to(device)
    mask = (cplx(*shape, seed=2).real > -0.3).to(device)
    A = mr.Sense(maps, mask=mask)
    return A, A.H(A(cplx(*shape, seed=3).to(device)))


def operators(A, device):
    """Normal operators that run as a kernel, as sums, and through Python."""
    G = mr.Gradient(A.ishape)
    roll = mr.TorchOp(lambda x: torch.roll(x, 1, -1), A.ishape, A.ishape)
    return {
        "kernel": (A.N, True),
        "sum": (A.N + 0.2 * G.N + 0.1 * mr.Identity(A.ishape), True),
        "product": (0.02 * A.N @ A.N, True),
        "rolled": (roll.H @ A.N @ roll, False),
        "function": (lambda v: A.N(v) + 0.3 * v, False),
        "indexed": (
            A[:, 2:9].N,
            device == "cpu"
            and hasattr(solver_library("cpu"), "mrlang_cpu_solver_copy"),
        ),
    }


NAMES = list(operators(problem("cpu")[0], "cpu"))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("warm", [False, True])
def test_cg_does_what_the_python_loop_does(device, name, warm):
    A, b = problem(device)
    normal, native = operators(A, device)[name]
    if isinstance(normal, mr.LinearOperator):
        with _stream.reserve(b, 4):
            assert Program(normal, Pool([b.clone() for _ in range(4)])).native == native
    x0 = b.flip(0) if warm else None
    kept = b.clone(), None if x0 is None else x0.clone()
    for settings in (
        {"iters": 6, "tol": 0.0, "check": 5},
        {"iters": 60, "tol": 1e-2, "check": 1},
        {"iters": 0, "tol": 0.0, "check": 5},
    ):
        got = mr.cg(normal, b, lam=0.1, x0=x0, **settings)
        want = _solvers._cg_in_python(normal, b, 0.1, x0, **settings)
        assert rel(got, want) < 1e-5
    assert torch.equal(b, kept[0])
    assert x0 is None or torch.equal(x0, kept[1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_cg_with_vectors_in_host_memory(device, name):
    """The iterate, then the residual too: the same numbers either way."""
    A, b = problem(device)
    normal, _ = operators(A, device)[name]
    for x0 in (None, b.flip(0)):
        for tol in (0.0, 1e-2):
            args = normal, b, 0.1, x0, 20, tol, 2
            want = _loops.cg(*args)
            for apart in (1, 2):
                got = _loops.cg(*args, apart=apart)
                assert got.device.type == "cpu"
                assert torch.equal(got, want.cpu())


def test_what_a_short_card_leaves_to_the_host(monkeypatch):
    b, card = torch.empty((4, 1 << 18), dtype=torch.complex64), torch.device("cuda", 0)
    one = 8 << 20
    monkeypatch.setattr(_stream, "_device", lambda d: card)
    monkeypatch.setattr(_stream, "_own", lambda _: 0)  # what other tests left there
    for free, apart in ((8, 0), (6, 0), (5, 1), (4, 2), (1, 2)):
        monkeypatch.setattr(_stream, "free_memory", lambda _, n=free: n * one * 5 // 4)
        assert _stream.apart(b, 4, card, [1, 1]) == apart
        assert _stream.apart(b, 4, torch.device("cpu"), [1, 1]) == 0
    monkeypatch.setattr(_stream, "free_memory", lambda _: 100 * one)
    with mr.memory(budget=5 * one):
        assert _stream.apart(b, 4, card, [1, 1]) == 1
        assert _stream.apart(b, 5, card, [1]) == 1


def test_a_card_that_grids_leaves_less_to_the_host(monkeypatch):
    """Gridding holds one fine grid, whatever the rank, not two arrays of the solver."""
    n, card = 32, torch.device("cuda", 0)
    basis = torch.linalg.qr(torch.randn(8, 4))[0].T
    traj = (torch.rand(8, 500, 3) - 0.5) * n
    N = mr.Sense(torch.ones(2, n, n, n) + 0j, traj=traj, basis=basis, toeplitz=False).N
    monkeypatch.setattr(_stream, "_device", lambda d: card)
    monkeypatch.setattr(
        _choices, "machine", lambda _: next(iter(_choices.MACHINES.values()))
    )
    b = torch.empty((4, n, n, n), dtype=torch.complex64)
    one, need = 8 * b.numel(), _stream.needed(N, card)
    assert 8 * (1.25 * n) ** 3 <= need < one
    assert _stream.needed(N, torch.device("cpu")) == -1
    flat = mr.Sense(torch.ones(2, n, n) + 0j, traj=traj[..., :2], toeplitz=False)
    assert _stream.needed(flat.N, card) == -1  # planes: many at a time
    monkeypatch.setattr(_stream, "_own", lambda _: 0)
    monkeypatch.setattr(_stream, "free_memory", lambda _: 100 * one)
    with mr.memory(budget=5 * one):
        assert _stream.apart(b, 4, card, [1, 1]) == 1
        assert _stream.apart(b, 4, card, [1, 1], need) == 0


def test_a_function_that_waits_on_the_host_is_counted_until_it_is_there(monkeypatch):
    """Its parts come to the card in the first product: a solver that asked before what
    is free would have kept its vectors there, in memory that is promised."""
    from mrlang._nufft import _SetWalk

    shape, card = (4, 16, 16), torch.device("cuda", 0)
    host = torch.zeros(4, 10, 16, 16)
    walk = _SetWalk(shape, host, [None] * 4, card, state={"wanted": 2})
    b = torch.empty(shape, dtype=torch.complex64)
    takes = 2 * host[0].numel() * 4 / (b.numel() * 8)
    assert _stream.to_come(b, walk) == takes
    assert _stream.to_come(b, walk, mr.Identity(shape)) == takes
    # Two parts beyond half of the memory are for a solver that has the card alone.
    walk.state["lent"] = True
    assert _stream.to_come(b, walk) == takes
    with _stream.sharing():
        assert _stream.to_come(b, walk) == takes / 2
    walk.state["slots"] = [None]
    assert _stream.to_come(b, walk) == takes / 2
    walk.state["slots"] = [None, None]
    assert _stream.to_come(b, walk) == 0
    here = _SetWalk(shape, host, [None] * 4, torch.device("cpu"), state={})
    assert _stream.to_come(b, here) == 0


def test_who_has_the_card_alone_and_what_was_lent_goes_back(monkeypatch):
    b, card = torch.zeros(4, 8, dtype=torch.complex64), torch.device("cuda", 0)
    monkeypatch.setattr(_stream, "_device", lambda d: d)
    monkeypatch.setattr(_stream, "free_memory", lambda _: 1 << 30)
    assert _stream.alone(card) is None  # no solver
    back = []
    with _stream.reserve(b, 1, card):
        with _stream.reserve(b, 1, card):
            _stream.alone(card).lent.append(lambda: back.append(1))
            with _stream.sharing():
                assert _stream.alone(card) is None
        assert not back and _stream.alone(card) is not None
    assert back == [1]


@pytest.mark.parametrize("kind", ["cg", "gradient", "network", "library"])
def test_a_solver_knows_whether_it_takes_turns(kind, monkeypatch):
    seen = []
    run = _stream.reserve
    monkeypatch.setattr(
        _stream,
        "reserve",
        lambda *a, **k: (seen.append(_stream._SHARED.get()), run(*a, **k))[1],
    )
    N = 2.0 * mr.Identity((8, 8))
    b = torch.randn(8, 8, dtype=torch.complex64, requires_grad=kind == "gradient")
    if kind in ("cg", "gradient"):
        x = mr.cg(N, b, lam=0.1, iters=2)
        if kind == "gradient":
            x.abs().sum().backward()
    else:

        class Outside(mr.priors.L1):
            def prox(self, v, t):
                return 0.9 * v

        prior = mr.priors.L1(0.1) if kind == "library" else Outside(0.1)
        mr.fista(N, b, prior, iters=2)
        mr.admm(N, b, [prior], iters=2)
    assert seen and set(seen) == {kind in ("gradient", "network")}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("precond", [False, True])
def test_cg_from_host_memory(precond):
    A, b = problem("cuda", (256, 240))
    how = {"iters": 8, "precond": mr.Circulant(A) if precond else None}
    want = mr.cg(A.N, b, lam=0.1, **how).cpu()
    with mr.memory(budget="1MiB"):  # the vectors alone take two
        assert _stream.apart(b, 4, b.device, [1, 1]) == 2
        assert rel(mr.cg(A.N, b, lam=0.1, **how).cpu(), want) < 1e-6
    host = b.cpu().requires_grad_()
    got = mr.cg(A.N, host, lam=0.1, device="cuda", **how)
    assert got.device.type == "cpu" and rel(got.detach(), want) < 1e-6
    got.abs().square().sum().backward()
    leaf = b.clone().requires_grad_()
    mr.cg(A.N, leaf, lam=0.1, **how).abs().square().sum().backward()
    assert rel(host.grad, leaf.grad.cpu()) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype,precond",
    [(torch.complex64, False), (torch.complex64, True), (torch.complex128, False)],
)
def test_cg_can_go_on_after_it_has_converged(device, dtype, precond, monkeypatch):
    real = dtype.to_real()
    weight = torch.linspace(0.02, 1, 5000, device=device, dtype=real).view(50, 100)

    def normal(x):
        return weight * x

    M = mr.Diagonal(1 / (weight + 0.05), weight.shape) if precond else None
    for seed in range(4):
        b = cplx(50, 100, seed=seed).to(device, dtype)

        def solve(b=b):
            return mr.cg(normal, b, lam=0.1, iters=3000, precond=M)

        exact = b / (weight + 0.1)
        for x in (solve(), in_python(solve, monkeypatch)):
            assert rel(x, exact) < (1e-6 if dtype == torch.complex64 else 1e-13)


@pytest.mark.parametrize("device", DEVICES)
def test_an_error_in_a_callback_comes_out(device):
    _, b = problem(device)
    calls = []

    def fails(v):
        calls.append(1)
        if len(calls) == 3:
            raise KeyError("mine")
        return v

    with pytest.raises(KeyError, match="mine"):
        mr.cg(fails, b, iters=10)
    assert len(calls) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_the_gradient_of_a_solve_is_a_solve(device):
    A, b = problem(device)
    K = matrix(A.N, device) + 0.5 * torch.eye(b.numel(), device=device)
    c = cplx(*b.shape, seed=8).to(device)
    settings = {"iters": 80, "tol": 1e-7, "check": 1}
    b = b.requires_grad_()
    lam = torch.tensor(0.5, device=device, requires_grad=True)
    x = mr.cg(A.N, b, lam=lam, **settings)
    grads = torch.autograd.grad((c.conj() * x).sum().real, (b, lam))
    w = torch.linalg.solve(K, c.flatten()).reshape(b.shape)
    assert rel(grads[0], w) < 1e-4
    want = -(w.conj() * x.detach()).sum().real
    assert abs(grads[1] - want) < 1e-4 * abs(want)
    # Forward mode: the same map on a tangent.
    db = cplx(*b.shape, seed=9).to(device)
    with fwAD.dual_level():
        dual = fwAD.make_dual(b.detach(), db)
        out = fwAD.unpack_dual(mr.cg(A.N, dual, lam=0.5, **settings)).tangent
    assert rel(out.flatten(), torch.linalg.solve(K, db.flatten())) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_the_gradient_reaches_what_a_function_depends_on(device):
    A, b = problem(device)
    d = torch.full(b.shape, 0.7, device=device, requires_grad=True)
    c = cplx(*b.shape, seed=8).to(device)

    def loss(d):
        x = mr.cg(lambda v: A.N(v) + d * v, b, iters=80, tol=1e-7, check=1)
        return (c.conj() * x).sum().real

    (g,) = torch.autograd.grad(loss(d), d)
    K = matrix(A.N, device) + torch.diag(d.detach().flatten().to(torch.complex64))
    w, x = (torch.linalg.solve(K, v.flatten()) for v in (c, b))
    assert rel(g.flatten(), -(w.conj() * x).real) < 1e-4


@pytest.mark.parametrize("quadratic", [True, False])
def test_shifted_solution_mixed_hessian(quadratic):
    A, b = problem("cpu", (4, 3))
    K = matrix(A.N, "cpu").cdouble()
    c = cplx(*b.shape, seed=9)
    db = cplx(*b.shape, seed=18)
    lam = torch.tensor(0.5)

    def products(rhs, shift, dense):
        rhs = rhs.requires_grad_()
        shift = shift.requires_grad_()
        if dense:
            x = torch.linalg.solve(
                K + shift * torch.eye(b.numel(), dtype=K.dtype), rhs.flatten()
            ).view_as(rhs)
        else:
            x = mr.cg(A.N, rhs, lam=shift, iters=80, tol=1e-7, check=1)
        loss = (c.conj() * x).sum().real
        if quadratic:
            loss = loss + x.abs().square().sum()
        inputs = rhs, shift
        g, slope = torch.autograd.grad(loss, inputs, create_graph=True)
        along = (g.conj() * db).sum().real + 0.3 * slope
        return torch.autograd.grad(along, inputs)

    ref = products(b.cdouble(), lam.double(), True)
    got = products(b, lam, False)
    for result, want in zip(got, ref, strict=True):
        torch.testing.assert_close(result, want.to(result), atol=2e-4, rtol=2e-4)


def test_shifted_solution_scalar_and_batched_tangents():
    normal = mr.Identity((3,))
    b = cplx(2, 3, seed=7)
    lam = torch.tensor(0.5)
    with fwAD.dual_level():
        z = fwAD.make_dual(lam, torch.tensor(0.25))
        dx = fwAD.unpack_dual(mr.cg(normal, b, lam=z)).tangent
    torch.testing.assert_close(dx, -0.25 * b / 1.5**2)
    lam.requires_grad_()
    x = mr.cg(normal, b, lam=lam)
    (g,) = torch.autograd.grad(x.abs().square().sum(), lam, create_graph=True)
    (h,) = torch.autograd.grad(g, lam)
    torch.testing.assert_close(h, 6 * b.abs().square().sum() / 1.5**4)


@pytest.mark.parametrize("callback", [True, False])
def test_unshifted_or_callback_second_derivative_is_refused(callback):
    A, b = problem("cpu", (4, 3))
    lam = torch.tensor(0.5 if callback else 0.0, requires_grad=True)
    normal = (lambda v: A.N(v)) if callback else A.N
    x = mr.cg(normal, b, lam=lam, iters=60)
    (g,) = torch.autograd.grad(x.abs().square().sum(), lam, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(g, lam, retain_graph=True)
    with pytest.raises(RuntimeError, match="first derivative only"):
        g.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_scalars_stay_on_the_card():
    A, b = problem("cuda")
    lib = solver_library("cuda")
    before = lib.mrlang_cuda_solver_reads()
    mr.cg(A.N, b, lam=0.1, iters=20, check=21)
    assert lib.mrlang_cuda_solver_reads() == before
    # Every fifth step asks whether only rounding is left.
    mr.cg(A.N, b, lam=0.1, iters=20)
    assert lib.mrlang_cuda_solver_reads() <= before + 4


# --- FISTA and ADMM ---------------------------------------------------------------

P = mr.priors
PRIORS = {
    "L1": lambda w: P.L1(w),
    "joint": lambda w: P.L1(w, -1),
    "L2": lambda w: P.L2(w),
    "nonnegative": lambda w: P.NonNegative(),
    "low rank": lambda w: P.LocallyLowRank((-1,), 0.2 * w, block=8),
    "low rank, 5": lambda w: P.LocallyLowRank((-1,), 0.2 * w, block=5),
    "wavelet": lambda w: P.Wavelet((-2, -1), w),
    "denoiser": lambda w: P.ImplicitPrior(lambda v: v / (1 + v.abs())),
}
TV = {
    "TV": lambda w: P.TotalVariation((-2, -1), w),
    "TV, L1": lambda w: [P.TotalVariation((-1,), w), P.L1(w)],
}
TV["L1, TV, TV"] = lambda w: [P.L1(w), TV["TV"](w), TV["TV, L1"](w)[0]]


def in_python(solve, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(_native, "library", lambda *_: None)
        return solve()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", PRIORS)
@pytest.mark.parametrize("warm", [False, True])
def test_fista_does_what_the_python_loop_does(device, name, warm, monkeypatch):
    A, b = problem(device, (16, 32))
    x0 = b.flip(0) if warm else None
    for options in (
        {},
        {"tol": 0.3, "check": 2},
        {"hogwild": True, "continuation": 0.1, "pqr": (0.05, 0.5, 4.0)},
    ):
        seen = []

        def solve(options=options, seen=seen):
            prior = PRIORS[name](0.05)
            watch = {"monitor": lambda i, x: seen.append(x.clone())}
            return mr.fista(
                A.N, b, prior, step=0.1, iters=22, x0=x0, **options, **watch
            )

        got, want = solve(), in_python(solve, monkeypatch)
        assert rel(got, want) < 1e-5
        half = len(seen) // 2
        assert half and len(seen) == 2 * half
        assert all(rel(p, q) < 1e-5 for p, q in zip(seen, seen[half:], strict=False))


@pytest.mark.parametrize("device", DEVICES)
def test_fista_starts_its_momentum_again_as_the_python_loop_does(device, monkeypatch):
    A, b = problem(device, (16, 32))

    def solve(restart):
        how = {"pqr": (1.0, 1.0, 4.0), "restart": restart}
        given = A.N, b, mr.priors.L1(0.05), None, [(0.1, 0.005)] * 60
        return _solvers._run_fista(*given, **how)

    got = solve(4)
    assert rel(got, in_python(lambda: solve(4), monkeypatch)) < 1e-5
    assert rel(got, solve(0)) > 1e-4  # it did start again


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", [*PRIORS, *TV])
@pytest.mark.parametrize("warm", [False, True])
def test_admm_does_what_the_python_loop_does(device, name, warm, monkeypatch):
    A, b = problem(device, (16, 32))
    x0 = b.flip(0) if warm else None
    for options in (
        {},
        {"alpha": 1.0, "hogwild": True},
        {"dynamic_rho": True, "mu": 1.1},
        {"dynamic_rho": True, "dynamic_tau": True, "relative_norm": True, "mu": 1.1},
        {"rho": [0.5, 0.3, 0.2]},
        {"abstol": 1e-3, "reltol": 0.1},
    ):

        def solve(options=options):
            prior = {**PRIORS, **TV}[name](0.05)
            return mr.admm(A.N, b, prior, iters=12, x0=x0, cg_tol=1e-3, **options)

        assert rel(solve(), in_python(solve, monkeypatch)) < 2e-5


@pytest.mark.parametrize("device", DEVICES)
def test_admm_does_not_stall_on_radial_data(device):
    """An inner tolerance that a warm start already meets stops the progress."""
    n, spokes = 64, 24
    axis = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    image = ((x**2 + y**2 / 1.7 < 0.6) + 0.6 * ((x - 0.2) ** 2 + y**2 < 0.05)).cfloat()
    angle = torch.arange(spokes)[:, None] * 1.9416
    r = torch.linspace(-n / 2, n / 2, 2 * n)
    traj = torch.stack([r * torch.cos(angle), r * torch.sin(angle)], -1)
    maps = torch.stack([torch.exp(-((x - s) ** 2)) for s in (-1, 1)]).cfloat()
    A = mr.Sense(maps.to(device), traj=traj.to(device))
    b = A.H(A(image.to(device)))
    tv = mr.priors.TotalVariation((-2, -1), 2e-3)
    got = mr.admm(A.N, b, tv, rho=0.05, iters=60)
    want = mr.admm(A.N, b, tv, rho=0.05, iters=600, cg_iters=20, cg_tol=1e-7)
    assert rel(got, want) < 1e-3  # 1e-4 gave 2.5e-3


@pytest.mark.parametrize("device", DEVICES)
def test_the_largest_eigenvalue(device, monkeypatch):
    A, b = problem(device)
    want = torch.linalg.eigvalsh(matrix(A.N, device))[-1]
    assert abs(mr.max_eig(A.N, b, iters=200) - want) < 1e-3 * want
    python = in_python(lambda: mr.max_eig(A.N, b), monkeypatch)
    assert abs(mr.max_eig(A.N, b) - python) < 1e-5 * python


@pytest.mark.parametrize("device", DEVICES)
def test_which_proximal_steps_are_compiled(device):
    b = torch.zeros(16, 32, dtype=torch.complex64, device=device)
    pool = Pool([b] * 4)

    class Mine(P.L1):
        def prox(self, v, step):
            return v

    def compiled(prior, shape=b.shape):
        return _native.ProxStep(prior, shape, pool, 2, False, 3).native

    for name in ("L1", "joint", "L2", "nonnegative", "low rank", "wavelet"):
        assert compiled(PRIORS[name](0.1)), name
    assert compiled(TV["TV"](0.1), (2, 16, 32))
    for prior in (Mine(0.1), PRIORS["denoiser"](0.1), lambda v, step: v):
        assert not compiled(prior)
    assert compiled(P.LocallyLowRank((-1,), 0.1, block=5))


@pytest.mark.parametrize("device", DEVICES)
def test_an_error_in_a_proximal_step_comes_out(device):
    A, b = problem(device)

    def fails(v, *step):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        mr.fista(A.N, b, fails, step=0.1)
    with pytest.raises(KeyError, match="mine"):
        mr.admm(A.N, b, P.ImplicitPrior(fails))
    with pytest.raises(KeyError, match="mine"):
        mr.admm(A.N, b, P.L1(0.1), monitor=fails)


# --- gradients of the solutions ---------------------------------------------------


class Dense:
    """A transform for double precision, which has no kernels."""

    def __init__(self, G):
        self.G = matrix(G, "cpu").to(torch.complex128)
        self.oshape, self.ishape = G.oshape, G.ishape

    def __call__(self, x):
        return (self.G @ x.flatten()).reshape(self.oshape)

    def H(self, v):  # noqa: N802
        return (self.G.mH @ v.flatten()).reshape(self.ishape)

    def N(self, x):  # noqa: N802
        return self.H(self(x))


class DoubleTV(P.TotalVariation):
    def transform(self, shape):
        return Dense(super().transform(shape))


def network(v):
    parts = torch.view_as_real(v)
    mixed = torch.stack(
        [parts[..., 0] + 0.3 * parts[..., 1].roll(1, -1), parts[..., 1]]
    )
    return 0.5 * v + 0.2 * torch.complex(*torch.tanh(mixed))  # not a prox


DIFFERENTIATED = {
    **{k: v for k, v in PRIORS.items() if k not in ("wavelet", "denoiser")},
    "low rank": lambda w: P.LocallyLowRank((-1,), 0.2 * w, block=8, randshift=False),
    "low rank, 5": lambda w: P.LocallyLowRank((-1,), 0.2 * w, block=5, randshift=False),
    "low rank, window": lambda w: P.LocallyLowRank((-1,), 0.2 * w, block=6, window=2, randshift=False),  # fmt: skip # noqa: E501
    "function": lambda w: lambda v, step: v / (1 + w * step),
    "network": lambda w: P.ImplicitPrior(lambda v: network(v) / (1 + w)),
    "TV": lambda w: P.TotalVariation((-2, -1), w),
}


def fista(normal, b, prior):
    # The differences are taken of a converged solution; its gradient needs
    # less, and on a card a thousand launches more are felt.
    iters = 1200 if b.dtype == torch.complex128 else 400
    return mr.fista(normal, b, prior, step=0.08, iters=iters)


def admm(normal, b, prior):
    how = {"rho": 2.0, "iters": 100, "cg_iters": 12, "cg_tol": 1e-6}
    if b.dtype == torch.complex128:
        how = {"rho": 2.0, "iters": 300, "cg_iters": 50, "cg_tol": 1e-9}
    return mr.admm(normal, b, prior, **how)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "solver,name",
    [(fista, k) for k in DIFFERENTIATED if k != "TV"]
    + [(admm, k) for k in DIFFERENTIATED if k != "function"],
)
def test_gradients_of_a_solution(device, solver, name):
    """Against central differences of the Python loops in double precision."""
    shape, w0, e = (8, 16), 0.3, 1e-6
    A, b = problem("cpu", shape)
    K = matrix(A.N, "cpu").to(torch.complex128)
    c, db = cplx(*shape, seed=8), cplx(*shape, seed=9)
    make = DIFFERENTIATED[name]
    double = (lambda w: DoubleTV((-2, -1), w)) if name == "TV" else make

    def solve(b, w):
        return solver(lambda v: (K @ v.flatten()).reshape(shape), b, double(w))

    with torch.no_grad():
        B, D = b.to(K.dtype), db.to(K.dtype)
        along_b = (solve(B + e * D, w0) - solve(B - e * D, w0)) / (2 * e)
        along_w = (solve(B, w0 + e) - solve(B, w0 - e)) / (2 * e)

    maps = cplx(3, *shape, seed=1).to(device)
    A = mr.Sense(maps, mask=(cplx(*shape, seed=2).real > -0.3).to(device))
    at_b, w = b.to(device).requires_grad_(), torch.tensor(w0, requires_grad=True)
    x = solver(A.N, at_b, make(w))
    grads = torch.autograd.grad((c.to(device).conj() * x).sum().real, (at_b, w), allow_unused=True)  # fmt: skip # noqa: E501
    want = (c.conj() * along_b).sum().real
    assert abs((grads[0].cpu().conj() * db).sum().real - want) < 1e-3 * abs(want)
    want = (c.conj() * along_w).sum().real
    if name != "nonnegative":
        assert abs(grads[1] - want) < 1e-3 * abs(want)
    with fwAD.dual_level():
        dual = fwAD.make_dual(b.to(device), db.to(device))
        out = fwAD.unpack_dual(solver(A.N, dual, make(w0))).tangent
        assert rel(out.cpu(), along_b) < 1e-3
        if name != "nonnegative":
            dual = fwAD.make_dual(torch.tensor(w0), torch.tensor(1.0))
            out = fwAD.unpack_dual(solver(A.N, b.to(device), make(dual))).tangent
            assert rel(out.cpu(), along_w) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_a_solve_leaves_no_arrays_behind(device):
    """No reference cycle holds them until Python's collector runs."""
    A, b = problem(device, (16, 32))

    def run():
        mr.cg(A.N, b, iters=2)
        mr.fista(A.N, b, P.Wavelet((-2, -1), 0.1), iters=2)
        mr.fista(A.N, b, lambda v, step: v, step=0.1, iters=2)
        mr.admm(A.N, b, P.TotalVariation((-2, -1), 0.1), iters=2)
        x = b.clone().requires_grad_()
        mr.fista(A.N, x, P.L1(0.1), iters=2).abs().sum().backward()

    gc.collect()
    gc.disable()
    try:
        run()
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        held = [o for o in gc.garbage if isinstance(o, _native.Pool)]
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()
    assert not held


# --- steps as modules -------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["L1", "low rank", "wavelet", "TV", "TV, L1"])
def test_blocks_repeat_the_solvers(device, name):
    A, b = problem(device, (16, 32))
    make = {**PRIORS, **TV}[name]

    def run(block, k=9):
        state = block.start(A.N, b)
        for _ in range(k):
            state = block(state, A.N)
        return block.output(state)

    options = {"rho": 0.7, "cg_iters": 4}
    want = mr.admm(A.N, b, make(0.05), iters=9, cg_drop=0, **options)
    assert rel(run(mr.ADMMBlock(make(0.05), **options)), want) < 1e-5
    learned = mr.ADMMBlock(make(0.05), **options)
    learned.rho.requires_grad_()
    assert rel(run(learned).detach(), want) < 1e-5
    if "TV" not in name:
        prior = make(0.05)._steady()
        want = mr.fista(A.N, b, prior, step=0.1, iters=9)
        assert rel(run(mr.FISTABlock(prior, step=0.1)), want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["ist", "fista", "admm"])
def test_an_unrolled_network_learns_all_its_parameters(device, kind):
    A, b = problem(device)
    net = torch.nn.Conv2d(2, 2, 3, padding=1, device=device)

    def denoise(v):
        parts = torch.view_as_real(v).permute(2, 0, 1)[None]
        out = parts + 0.1 * net(parts)
        return torch.view_as_complex(out[0].permute(1, 2, 0).contiguous())

    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, v):
            return denoise(v)

    weight = torch.nn.Parameter(torch.tensor(0.05, device=device))
    if kind == "admm":
        priors = [P.ImplicitPrior(Denoiser()), P.TotalVariation((-2, -1), weight)]
        block = mr.ADMMBlock(priors, rho=0.5)
        block.rho.requires_grad_()
        block.alpha.requires_grad_()
        assert len(list(block.parameters())) == 5
    else:
        make = mr.ISTBlock if kind == "ist" else mr.FISTABlock
        block = make(P.ImplicitPrior(Denoiser()), step=0.1)
        block.step.requires_grad_()
        assert len(list(block.parameters())) == 3

    def loss():
        state = block.start(A.N, b)
        for _ in range(3):
            state = block(state, A.N)
        return block.output(state).abs().square().sum()

    loss().backward()
    for p in block.parameters():
        g, kept, e = p.grad, p.detach().clone(), 3e-3
        d = g / g.abs().max()
        with torch.no_grad():
            p.copy_(kept + e * d)
            up = loss()
            p.copy_(kept - e * d)
            down = loss()
            p.copy_(kept)
        slope = float((up - down) / (2 * e))
        assert abs(slope - float((g * d).sum())) < 2e-2 * abs(slope)


def test_a_block_can_be_copied():
    block = mr.ADMMBlock(P.L1(torch.nn.Parameter(torch.tensor(0.1))))
    other = copy.deepcopy(block)
    assert len(list(other.parameters())) == len(list(block.parameters())) == 3


def test_the_plan_says_where_a_solver_calls_python():
    A, b = problem("cpu", (16, 32))
    text = mr.solver_plan(A.N, [P.L1(0.1), PRIORS["denoiser"](0.1)], b)
    assert "calls Python" in text
    lines = text.splitlines()
    assert [line.endswith("in C++") for line in lines[1:]] == [True, True, False]
    text = mr.solver_plan(A.N, P.TotalVariation((-2, -1), 0.1), b)
    assert "stays in C++" in text
    text = mr.solver_plan(lambda v: v, None, b)
    assert "calls Python" in text and "function" in text


# --- what an operator is made of -------------------------------------------------


def ingredients(device):
    """A tensor, the operator made from it, and the operator's input shape."""
    shape = (12, 10)
    maps, basis = cplx(3, *shape, seed=1), cplx(2, 4, seed=6)
    mask = (cplx(*shape, seed=2).real > -0.3).float()
    g = torch.Generator().manual_seed(1)
    traj = (torch.rand(60, 2, generator=g) - 0.5) * torch.tensor([9.0, 11.0])
    density = torch.rand(60, generator=g)
    maps, basis, mask, traj, density = (
        t.to(device) for t in (maps, basis, mask, traj, density)
    )
    fine = {"tolerance": 1e-6} if device == "cpu" else {"tolerance": 1e-5}
    C = mr.Coils
    return {
        "maps": (maps, lambda m: mr.Sense(m, mask=mask), shape),
        "mask": (mask, lambda m: mr.Sense(maps, mask=m), shape),
        "basis": (basis, lambda B: mr.Sense(maps, basis=B), (2, *shape)),
        "kernel": (
            cplx(3, 3, seed=4).to(device),
            lambda k: mr.Convolve(k, shape, (-2, -1)),
            shape,
        ),
        "sum": (maps, lambda m: 2.0 * C(m, shape) - C(maps, shape), shape),
        "stack": (maps, lambda m: mr.stack([C(m, shape), C(maps, shape)]), shape),
        "trajectory": (traj, lambda k: mr.Sense(maps, traj=k, **fine), shape),
        "density": (
            density,
            lambda w: mr.Sense(maps, traj=traj, weights=w, **fine),
            shape,
        ),
        "maps, radial": (maps, lambda m: mr.Sense(m, traj=traj, **fine), shape),
        "basis, radial": (
            basis,
            lambda B: mr.Sense(maps, traj=traj.view(4, 15, 2), basis=B, **fine),
            (2, *shape),
        ),
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(ingredients("cpu")))
@pytest.mark.parametrize("part", ["A", "A.H", "A.N", "2 A.N + 1"])
def test_gradients_of_what_an_operator_is_made_of(device, name, part):
    t, make, shape = ingredients(device)[name]
    x = cplx(*shape, seed=3).to(device)

    def f(t):
        A = make(t)
        if part == "A.H":
            return A.H(cplx(*A.oshape, seed=5).to(device))
        op = {"A": A, "A.N": A.N}.get(part) or 2.0 * A.N + mr.Identity(A.ishape)
        return op(x)

    d = cplx(*t.shape, seed=9).to(device)
    d = d if t.is_complex() else d.real
    d, e = d / d.abs().max(), 1e-2
    with torch.no_grad():
        plain, along = f(t), (f(t + e * d) - f(t - e * d)) / (2 * e)
    leaf = t.clone().requires_grad_()
    y = f(leaf)
    assert rel(y.detach(), plain) < 1e-4  # gridding against its Toeplitz form
    c = cplx(*y.shape, seed=7).to(device)
    (g,) = torch.autograd.grad((c.conj() * y).sum().real, leaf)
    want = (c.conj() * along).sum().real
    assert abs((g.conj() * d).sum().real - want) < 1e-2 * abs(want)
    with fwAD.dual_level():
        out = fwAD.unpack_dual(f(fwAD.make_dual(t, d))).tangent
        assert rel(out, along) < 5e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", ["cg", "fista", "admm", "block"])
@pytest.mark.parametrize("name", ["maps", "trajectory"])
def test_solvers_reach_the_coil_maps_and_the_trajectory(device, solver, name):
    t, make, shape = ingredients(device)[name]
    y = make(t)(cplx(*shape, seed=3).to(device))
    c = cplx(*shape, seed=7).to(device)

    def loss(t):
        A = make(t)
        b = A.H(y)
        if solver == "cg":
            x = mr.cg(A.N, b, lam=0.5, iters=60, tol=1e-6, check=1)
        elif solver == "fista":
            x = mr.fista(A.N, b, P.L2(0.5), step=0.05, iters=400)
        elif solver == "admm":
            how = {"rho": 2.0, "iters": 300, "cg_iters": 30, "cg_tol": 1e-6}
            x = mr.admm(A.N, b, P.TotalVariation((-2, -1), 0.05), **how)
        else:
            block = mr.ADMMBlock(P.L2(0.5), cg_iters=30, cg_tol=1e-6)
            state = block.start(A.N, b)
            for _ in range(3):
                state = block(state, A.N)
            x = block.output(state)
        return (c.conj() * x).sum().real

    leaf = t.clone().requires_grad_()
    (g,) = torch.autograd.grad(loss(leaf), leaf)
    d = cplx(*t.shape, seed=9).to(device)
    d = d if t.is_complex() else d.real
    d, e = d / d.abs().max(), 1e-2
    with torch.no_grad():
        want = (loss(t + e * d) - loss(t - e * d)) / (2 * e)
    assert abs((g.conj() * d).sum().real - want) < 2e-2 * abs(want)


@pytest.mark.parametrize("direct", [True, False])
def test_a_kernel_started_from_python_writes_into_the_loops_array(direct):
    """The 3-D convolution in panels is called from the loop on the CPU, with
    the plain kernel behind it.  A card's line kernels have no address a loop
    could call: such a step of the host has no array of its own and no copy."""
    from mrlang import _apply, _runtime

    if _runtime.cpu_lines() is None:
        pytest.skip("no line kernels for this processor")
    g = torch.Generator().manual_seed(5)
    shape = (16, 16, 16)
    traj = torch.rand(400, 3, generator=g) * 16 - 8
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps, traj=traj, toeplitz=True)
    b = A.H(torch.randn(A.oshape, dtype=torch.complex64, generator=g))
    seen, run = [], _apply._run

    def watched(op, x, out=None):
        y = run(op, x, out)
        seen.append(out is not None and y.data_ptr() == out.data_ptr())
        return y

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_apply, "_run", watched)
        if not direct:  # nor are they the passes of a processor
            patch.setenv("MRLANG_COMPOSED", "0")
            patch.setattr(
                _native.Program,
                "_kernel",
                lambda self, s, x, y: self._through(s.op, x, y, "as on a card"),
            )
        mr.cg(A.N, b, lam=0.1, iters=5, tol=0.0)
        seen.clear()  # a first solve may time its kernels, from Python
        x = mr.cg(A.N, b, lam=0.1, iters=5, tol=0.0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_native, "library", lambda *_: None)
        want = mr.cg(A.N, b, lam=0.1, iters=5, tol=0.0)
    assert rel(x, want) < 1e-4
    assert bool(seen) != direct and all(seen)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("warm", [False, True])
def test_admm_without_the_step_nobody_reads(device, native, warm, monkeypatch):
    """Without gradients the priors are not applied after the last solve,
    unless the residuals need it, and the image is the same."""
    A, b = problem(device)
    if not native:
        monkeypatch.setattr(_native, "library", lambda *_: None)
    calls, seen = [], []

    def shrink(v, step):
        calls.append(step)
        return mr.soft_threshold(v, 0.1 * step)

    denoiser = mr.priors.ImplicitPrior(lambda v: shrink(v, 1.0))
    priors = [denoiser, mr.priors.TotalVariation((-2, -1), 0.05)]
    how = {"iters": 5, "x0": b if warm else None, "rho": 0.5}
    how["monitor"] = lambda i, x: seen.append(i)
    want = mr.admm(A.N, b, priors, **how)
    # One more finds out whether the prior has something to differentiate.
    assert len(calls) == 6 + warm and seen == list(range(5))
    calls.clear(), seen.clear()
    with torch.no_grad():
        got = mr.admm(A.N, b, priors, **how)
        assert len(calls) == 4 + warm and seen == list(range(5))
        assert torch.equal(got, want)
        calls.clear()
        mr.admm(A.N, b, priors, reltol=1e-12, **how)
        assert len(calls) == 5 + warm


SPLITS = {
    "l1": lambda: [mr.priors.L1(0.05)],
    "denoiser": lambda: [mr.priors.ImplicitPrior(lambda v: 0.9 * v)],
    "in place": lambda: [mr.priors.ImplicitPrior(lambda v: v.mul_(0.9))],
    "two": lambda: [mr.priors.L2(0.1), mr.priors.TotalVariation((-2, -1), 0.05)],
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(SPLITS))
@pytest.mark.parametrize("warm", [False, True])
def test_admm_with_arrays_in_host_memory(device, name, warm):
    """One array after another, in the planned order: the same numbers."""
    A, b = problem(device)
    priors, x0 = SPLITS[name](), b.flip(0) if warm else None
    G = [p.transform(b.shape) for p in priors]
    balance = _solvers._Balance(0.0, 0.0, False, False, False, 3.0, 20.0)
    order, _ = _native.movable(priors, G, balance, x0, None, b)
    assert len(order) == (3 if name == "l1" else 4)
    seen = []

    def run(apart):
        inner, seen_by = {"iters": 4, "tol": 0.0}, lambda i, x: seen.append(x.cpu())
        rhos = [0.5, 1.0, 2.0]
        args = A.N, b, priors, G, rhos, 5, inner, x0, 1.6, balance, False, seen_by
        with torch.no_grad(), _stream.reserve(b, 8):
            x, u, _ = _splits.admm(*args, apart=apart)
        return [x.cpu(), *(v.cpu() for v in u)]

    want = run(0)
    count = len(seen)
    for apart in range(1, len(order) + 1):
        for got, wanted in zip(run(apart), want, strict=True):
            assert torch.equal(got, wanted)
        assert torch.equal(seen[-1], seen[count - 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name", list(SPLITS))
def test_admm_from_host_memory(name):
    A, b = problem("cuda", (256, 240))
    host = b.cpu()
    how = {"iters": 6, "rho": 0.5}
    want = mr.admm(A.N, b, SPLITS[name](), **how).cpu()
    with mr.memory(budget="1MiB"), torch.no_grad():
        assert rel(mr.admm(A.N, b, SPLITS[name](), **how).cpu(), want) < 1e-6
        got = mr.admm(A.N, host, SPLITS[name](), device="cuda", **how)
        assert got.device.type == "cpu" and rel(got, want) < 1e-6
    # Where a prior is given its argument, and the memory lent to it meanwhile.
    places, taken = [], []

    def look(v):
        places.append(v.device.type)
        taken.append(torch.cuda.memory_allocated())
        return 0.9 * v

    with torch.no_grad():
        mr.admm(A.N, b, mr.priors.ImplicitPrior(look), **how)
        assert set(places) == {"cuda"}
        whole = max(taken)
        with mr.memory(budget="1MiB"):
            for from_host in (False, True):
                places.clear(), taken.clear()
                prior = mr.priors.ImplicitPrior(look, from_host=from_host)
                x = mr.admm(A.N, b, prior, **how).cpu()  # or it would count
                assert rel(x, mr.admm(A.N, b, prior, **how).cpu()) < 1e-6
                assert set(places) == {"cpu" if from_host else "cuda"}
                image = b.numel() * b.element_size()
                # The rest was lent to it in the first run already.
                # A few numbers on the card are counted with them.
                assert whole - max(taken) >= (3 + from_host) * image - 4096
    if name == "in place":  # autograd takes no such step
        return
    grads = []
    for leaf in (host.clone().requires_grad_(), b.clone().requires_grad_()):
        x = mr.admm(A.N, leaf, SPLITS[name](), device="cuda", **how)
        assert x.device == leaf.device
        x.abs().square().sum().backward()
        grads.append(leaf.grad.cpu())
    assert rel(*grads) < 1e-5


def test_a_solve_ends_where_rounding_begins():
    """A singular system: going on after that, the iterates grew without bound."""
    g = torch.Generator().manual_seed(0)
    mask = (torch.rand(8, 1, generator=g) < 0.5).float()
    A = mr.Sense(torch.randn(1, 8, 8, dtype=torch.complex64, generator=g), mask=mask)
    b = A.N(torch.randn(8, 8, dtype=torch.complex64, generator=g))
    tv = mr.priors.TotalVariation((-2, -1), 0.01)
    with torch.no_grad():
        want = mr.cg(A.N, b, iters=30)
        assert rel(mr.cg(A.N, b, iters=1000), want) < 1e-4
        few, many = (
            mr.admm(A.N, b, tv, rho=0.5, iters=30, cg_iters=n, cg_tol=0.0)
            for n in (10, 100)
        )
        assert rel(many, few) < 1e-2


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("way", ["cold", "warm", "preconditioned", "python"])
def test_steps_after_the_solution_leave_it(way, wide):
    """Cartesian data of one coil are solved in one step.  What rounding leaves of the
    residual lies in part where nothing was measured, and steps along that are long."""
    g = torch.Generator().manual_seed(3)
    mask = (torch.rand(24, 1, generator=g) < 0.6).expand(3, 24, 20)
    dtype = torch.complex128 if wide else torch.complex64
    b = torch.fft.fft2(torch.randn(3, 24, 20, dtype=dtype, generator=g)) * mask
    want = torch.fft.ifft2(b)

    def normal(x):
        return torch.fft.ifft2(torch.fft.fft2(x) * mask)

    how = {"cold": {}, "warm": {"x0": 0.9 * want}, "python": {}}
    how["preconditioned"] = {"precond": mr.Identity(want.shape)}
    for n in range(1, 12):
        if way == "python":
            x = _solvers._cg_in_python(normal, want, 0.0, None, n, 0.0, 5)
        else:
            x = mr.cg(normal, want, iters=n, tol=0.0, **how[way])
        assert rel(x, want) < (1e-12 if wide else 2e-6)


@pytest.mark.parametrize("way", ["cpp", "python"])
@pytest.mark.parametrize("device", DEVICES)
def test_planes_without_data_stay_empty(device, way, monkeypatch):
    """Of planes solved a few at a time some hold the rounding of the others only.
    That is no system to be solved to a residual of its own."""
    monkeypatch.setenv("MRLANG_PLACES", "4")
    if way == "python":
        monkeypatch.setattr(_each, "solve", lambda *_: None)
    n = 48
    at = torch.linspace(-1, 1, n)
    image = (at[:, None, None] ** 2 + at[:, None] ** 2 + at**2 < 0.7).to(
        torch.complex64
    )
    maps = torch.stack([0.5 + 0.15 * torch.cos(at * c) for c in range(1, 5)])
    maps = maps[..., None, None].expand(4, n, n, n).to(torch.complex64).contiguous()
    g = torch.Generator().manual_seed(1)
    mask = (torch.rand(n, n, generator=g) < 0.5).float().expand(n, n, n).contiguous()
    A = mr.Sense(maps.to(device), mask=mask.to(device))
    b = A.H(A(image.to(device)))
    for iters in (12, 30):
        off = float(rel(A.N(mr.cg(A.N, b, iters=iters, tol=0.0)), b))
        assert off < 1e-5


@pytest.mark.parametrize("name", ["TV", "TGV", "wavelet", "low rank"])
def test_a_rho_that_fits(name):
    """No unit counts, and one that is thirty times too small or too large is later."""
    make = {
        "TV": lambda w: mr.priors.TotalVariation((-2, -1), w),
        "TGV": lambda w: mr.priors.TotalGeneralizedVariation((-2, -1), w),
        "wavelet": lambda w: mr.priors.Wavelet((-2, -1), w, randshift=False),
        "low rank": lambda w: mr.priors.LocallyLowRank((-2, -1), w, (), block=4),
    }[name]
    g = torch.Generator().manual_seed(4)
    y, x = torch.meshgrid(torch.arange(24.0), torch.arange(20.0), indexing="ij")
    near = [(y - 24 * i) ** 2 + (x - 20 * j) ** 2 for i in (0, 1) for j in (0, 1)]
    maps = torch.stack([torch.exp(-d / 400) for d in near]).to(torch.complex64)
    A = mr.Sense(maps, mask=(torch.rand(24, 1, generator=g) < 0.5).float())
    x = torch.zeros(24, 20, dtype=torch.complex64)
    x[6:18, 5:15] = 1 + 0.5j
    b = A.H(A(x))

    def away(scale=1.0, **how):
        got = mr.admm(A.N, scale * b, make(0.05 * scale), iters=15, **how) / scale
        return rel(got, want)

    with torch.no_grad():
        want = mr.admm(A.N, b, make(0.05), iters=600)
        found = _solvers._fitting_rho(A.N, b, [make(0.05)], b.device)
        assert away(1e4) == pytest.approx(away(), rel=0.2)
        others = [away(rho=found * f) for f in (1 / 30, 30.0)]
    assert away() < min(others) and away() < max(others) / 5
    nothing = [mr.priors.NonNegative()]
    assert _solvers._fitting_rho(A.N, b, nothing, b.device) == 0.5


@pytest.mark.parametrize("way", ["whole", "places", "stack", "python", "gradient"])
def test_admm_starts_from_the_image_that_gave_rho(way, monkeypatch):
    """The one that a start and a ``rho`` of one's own give, on every path."""
    P, S = mr.priors, (-2, -1)
    g = torch.Generator().manual_seed(4)
    maps = torch.randn(4, 24, 20, dtype=torch.complex64, generator=g) + 2
    A = mr.Sense(maps, mask=(torch.rand(24, 1, generator=g) < 0.6).float())
    lead = (3,) if way == "stack" else ()
    x = torch.randn(*lead, 24, 20, dtype=torch.complex64, generator=g)
    x[..., 6:18, 5:15] += 4
    b = A.H(A(x))
    prior = P.L1(0.05) if way == "places" else P.TotalVariation(S, 0.05)
    if way == "places":
        monkeypatch.setenv("MRLANG_PLACES", "4")
    if way == "python":
        monkeypatch.setattr(_native, "library", lambda *_: None)
    kept = b.clone()
    rho = _solvers._fitting_rho(A.N, b, [prior], b.device)
    b.requires_grad_(way == "gradient")
    got = mr.admm(A.N, b, prior, iters=4)
    start = mr.cg(A.N, kept, iters=5)
    want = mr.admm(A.N, b, prior, iters=4, rho=rho, x0=start)
    # The images of a stack share the steps that find it.
    assert rel(got, want) < (1e-3 if lead else 1e-5) and torch.equal(b, kept)
    assert rel(mr.admm(A.N, b, prior, iters=4, rho=rho), want) > 2e-3
    assert not mr.admm(A.N, b, prior, iters=0).any()


def test_each_prior_has_a_rho_that_fits_it():
    """Weights thirty times apart: the same solution, sooner, and the same gradients."""
    P, S = mr.priors, (-2, -1)
    g = torch.Generator().manual_seed(4)
    maps = torch.randn(4, 24, 20, dtype=torch.complex64, generator=g) + 2
    A = mr.Sense(maps, mask=(torch.rand(24, 1, generator=g) < 0.6).float())
    x = torch.zeros(24, 20, dtype=torch.complex64)
    x[6:18, 5:15] = 1 + 0.5j
    # Without noise, rounding decides which differences are zero, and so the gradient.
    x += 0.1 * torch.randn(24, 20, dtype=torch.complex64, generator=g)
    b = A.H(A(x)) / 4

    def solve(w1, w2, **how):
        wavelet = P.Wavelet(S, w1, randshift=False, edges="periodic")
        return mr.admm(A.N, b, [wavelet, P.TotalVariation(S, w2)], **how)

    with torch.no_grad():
        priors = [P.L1(0.03), P.TotalVariation(S, 1e-3), P.TotalVariation(S, 0.03)]
        rho, fitted, _ = _solvers._fit(A.N, b, priors, b.device)
        first = _solvers._fitting_rho(A.N, b, priors[:1], b.device)
        assert fitted[0] is priors[0] and rho == pytest.approx(first)
        assert float(fitted[1](x)) == pytest.approx(float(priors[1](x)), rel=1e-5)
        assert fitted[2].scales == pytest.approx((1.0, 1.0))
        one = _solvers._fitting_rho(A.N, b, priors[:2], b.device)
        want = solve(0.03, 1e-3, iters=1500, rho=one / 3)
        far = [rel(solve(0.03, 1e-3, iters=20, **h), want) for h in ({}, {"rho": one})]
    assert far[0] < far[1] / 2
    grads = []
    for how in ({}, {"rho": one}):
        weights = [torch.tensor(w, requires_grad=True) for w in (0.03, 1e-3)]
        solve(*weights, iters=800, **how).abs().square().sum().backward()
        grads.append([float(w.grad) for w in weights])
    assert grads[0] == pytest.approx(grads[1], rel=1e-3)


def test_the_size_of_an_image_that_one_step_does_not_find():
    """Eigenvalues far apart, as with a basis off the grid: rho follows the image."""
    x = torch.ones(16, 16, dtype=torch.complex64)
    d = torch.full((16, 16), 0.01)
    d[:4] = 1.0
    x[4:] = 40.0
    rho = _solvers._fitting_rho(lambda v: d * v, d * x, [mr.priors.L1(0.1)], x.device)
    assert rho == pytest.approx(0.1 / _solvers.THRESHOLD / 40, rel=0.05)


def test_several_priors_where_one_is_taken():
    b, pair = torch.ones(4, 4, dtype=torch.complex64), [mr.priors.L1(0.1)] * 2
    calls = [mr.ISTBlock, mr.FISTABlock, lambda p: mr.fista(lambda v: v, b, p)]
    for call in (*calls, lambda p: mr.IRGNMBlock(prior=p)):
        with pytest.raises(TypeError, match=r"mr\.priors\.Average"):
            call(pair)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("circulant", [False, True])
def test_linear_solves_end_once_the_residual_has_fallen(device, circulant):
    """Closer to the solution than exact solves with the same products."""
    A, b = problem(device)
    calls = []

    def normal(x):
        calls.append(1)
        return A.N(x)

    def run(iters, **how):
        calls.clear()
        with torch.no_grad():
            x = mr.admm(normal, b, prior, rho=0.3, iters=iters, precond=M, **how)
        return x, len(calls)

    prior = mr.priors.TotalVariation((-2, -1), 0.02)
    M = mr.Circulant(A) if circulant else None
    want, _ = run(200, cg_iters=30, cg_tol=1e-7)
    exact, many = run(15, cg_iters=10, cg_tol=1e-7)
    got, few = run(30)
    assert few < many and rel(got, want) < rel(exact, want)
    # The rule of the loop in PyTorch, and none where settings are given.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_native, "library", lambda *_: None)
        there, _ = run(30)
    # Data moved by its rounding moves this one by up to 1.1e-4, on an ARM processor the
    # two loops lie 3.3e-4 apart; the solution is 9e-4 away.
    assert rel(there, got) < 5e-4
    assert torch.equal(run(5, cg_iters=4)[0], run(5, cg_iters=4, cg_drop=0)[0])
    with pytest.raises(ValueError, match="cg_drop"):
        run(5, cg_drop=1.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(SPLITS))
@pytest.mark.parametrize("dynamic", [False, True])
def test_admm_starts_a_linear_solve_from_the_last_one(device, name, dynamic):
    """One product with the normal operator less for each, but for the first
    and every tenth, whatever becomes of rho: the numbers of the Python loop."""
    A, b = problem(device)
    calls = []

    def normal(x):
        calls.append(1)
        return A.N(x)

    how = {"iters": 23, "cg_iters": 3, "cg_tol": 0.0, "rho": 0.5}
    if dynamic:
        how |= {"dynamic_rho": True, "mu": 1.2}
    else:
        how["rho"] = [0.3 * 1.1**i for i in range(23)]
    with torch.no_grad():
        got = mr.admm(normal, b, SPLITS[name](), **how)
        assert len(calls) <= 23 * 3 + 2  # fewer once nothing but rounding is left
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_native, "library", lambda *_: None)
            want = mr.admm(normal, b, SPLITS[name](), **how)
    assert rel(got, want) < 2e-5


@pytest.mark.parametrize("lam", [0.0, 0.3])
@pytest.mark.parametrize("sized", [True, False])
def test_cg_with_the_sum_in_the_operators_last_store(lam, sized, monkeypatch):
    """The loop's side of ``Ends``: a normal operator that adds lam p and
    returns <p, q> gives the same iterates, and one that refuses (``sized``
    false) leaves both to the loop."""

    from mrlang import _native, _runtime

    g = torch.Generator().manual_seed(2)
    d = 1 + torch.rand(6, 50, generator=g)
    b = torch.randn(6, 50, dtype=torch.complex64, generator=g)
    asked = []

    def normal(p):
        q, ends = d * p, _runtime._ENDS_ASKED
        asked.append(ends is not None)
        _runtime.LINE_CALLS["fused"] += 1
        if ends is not None and sized:
            assert ends.p == p.data_ptr() and ends.size == p.numel()
            q = q + ends.lam * p
            sums = (ctypes.c_double * ends.count).from_address(ends.parts)
            sums[0] += torch.vdot(p.flatten(), q.flatten()).real.item()
            ends.done = 1
        return q

    class Asking(_native.Program):
        def __init__(self, *args):
            super().__init__(*args)
            self.ends = _native.Ends()

    want = _loops.cg(normal, b, lam, b / 2, 7, 0.0, 1)
    assert not any(asked)
    monkeypatch.setattr(_native, "Program", Asking)
    asked.clear()
    got = _loops.cg(normal, b, lam, b / 2, 7, 0.0, 1)
    assert asked == [False] + 7 * [True]  # the first is the start's residual
    assert (got - want).norm() < 1e-5 * want.norm()


@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_a_prior_made_of_others_is_a_list_of_steps(solver):
    """Maps under wavelets and a bound, coils under nothing: what BART's moba
    solves in every Newton step, without Python in the loop."""
    from mrlang import _native

    g = torch.Generator().manual_seed(6)
    shape = (5, 24, 20)

    class Called(mr.priors.Parts):  # a subclass is called back
        pass

    def prior(host: bool):
        P = mr.priors
        wavelet = P.Wavelet((-2, -1), 0.2, joint_axes=0, randshift=False)
        bounds = P.Parts((1, P.RealAbove(0.1)), (1, P.NonNegative()), (1, None))
        lines = P.Wavelet((-1,), 0.1, joint_axes=(), randshift=False)
        kind = Called if host else P.Parts
        return kind((3, P.Successive(wavelet, bounds)), (1, lines), (1, None))

    b = torch.randn(shape, dtype=torch.complex64, generator=g)
    N = mr.Diagonal(torch.rand(shape, generator=g) + 0.5)

    def solve(p):
        if solver == "fista":
            return mr.fista(N, b, p, iters=9, step=0.5, x0=0.1 * b)
        return mr.admm(N, b, [p], iters=9, cg_iters=3, x0=0.1 * b)

    with torch.no_grad():
        want, got = solve(prior(True)), solve(prior(False))
    assert (got - want).norm() < 2e-6 * want.norm()
    assert float(got[0].real.min()) >= 0.1 or solver == "admm"
    assert "stays in C++" in _native.describe(N, [prior(False)], b)
    assert "calls Python" in _native.describe(N, [prior(True)], b)
    called = mr.priors.Parts((3, mr.priors.ImplicitPrior(abs)), (2, None))
    assert "calls Python" in _native.describe(N, [called], b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("axes", [(-2, -1), (-1,), (0,), (0, 2), (0, 1, 2)])
@pytest.mark.parametrize("inner", ["wavelet", "l1", "both"])
def test_a_step_on_normalized_parts_stays_in_cpp(device, held, axes, inner):
    """Of norms of what comes in and of norms that a joint fit holds."""
    P = mr.priors
    b = cplx(5, 40, 72, seed=4).to(device)
    b *= torch.logspace(-2, 2, 5, device=device)[:, None, None]
    if axes == (-2, -1) and not held:
        b[1] = 0  # a part without a norm
    N = mr.Diagonal(cplx(5, 40, 72, seed=5).real.abs().to(device) + 0.5)
    waves, l1 = P.Wavelet((-2, -1), 0.02, seed=3), P.L1(0.01)
    prior = P.Normalized(
        {"wavelet": waves, "l1": l1, "both": P.Successive(waves, l1)}[inner], axes
    )
    if held:
        prior = prior._near(b)
        assert prior._held is not None
    assert "stays in C++" in _native.describe(N, [prior], b)

    class InPython(P.Prior):
        prox = staticmethod(prior.prox)

    waves._generator.manual_seed(3)
    got = mr.fista(N, b, prior, iters=7, step=0.5)
    waves._generator.manual_seed(3)
    want = mr.fista(N, b, InPython(), iters=7, step=0.5)
    off, size, given = (v.flatten(1).norm(dim=1) for v in (got - want, want, b))
    # C++ adds the norms up in double precision, Python in single.  Of the fourth part a
    # thousandth is left over the threshold, with the rounding of what came in.
    assert float((off / torch.maximum(size, 0.01 * given).clamp(1e-9)).max()) < 2e-6
    assert float((want - b).norm()) > 1e-2 * float(b.norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", ["fista", "admm"])
@pytest.mark.parametrize("which", ["box", "ball", "ball of channels", "of parts"])
def test_bounds_stay_in_cpp(device, solver, which):
    P = mr.priors
    b = cplx(5, 40, 72, seed=4).to(device)
    b[0, :3] = 0
    N = mr.Diagonal(cplx(5, 40, 72, seed=5).real.abs().to(device) + 0.5)
    prior = {
        "box": lambda: P.Box(-0.3, torch.tensor(0.5)),
        "ball": lambda: P.Ball(0.7),
        "ball of channels": lambda: P.Ball(1.5, joint_axes=0),
        "of parts": lambda: P.Parts((2, P.Ball(0.4, 0)), (3, P.Box(0.0, 0.2))),
    }[which]()

    class InPython(P.Prior):
        prox = staticmethod(prior.prox)

    assert "stays in C++" in _native.describe(N, [prior], b)
    how = {"step": 0.5} if solver == "fista" else {"rho": 0.3}
    got = getattr(mr, solver)(N, b, prior, iters=7, **how)
    want = getattr(mr, solver)(N, b, InPython(), iters=7, **how)
    assert rel(got, want) < 1e-6 and rel(got, b) > 0.1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", ["apart", "nested", "one image", "a function"])
def test_different_operators_side_by_side(device, which):
    """Each reads and writes its part of the image, in C++; a function of one's own
    among them is given its part, too."""
    size = 24, 20
    maps = cplx(3, *size, seed=1).to(device)
    masks = [(cplx(*size, seed=9 + t).real > -0.3).to(device) for t in range(4)]
    A = [mr.Sense(maps, mask=m) for m in masks]
    D = mr.Diagonal(cplx(*size, seed=5).to(device))
    E, D = [a.N for a in A], D.N
    twice = mr.TorchOp(lambda v: 2 * v, size, size, adjoint=lambda v: 2 * v)
    series = mr.block_diag([E[0], 0.5 * E[1], D, mr.Identity(size), E[2] + 0.1 * D])
    whole = mr.Identity(series.ishape)
    N = {
        "apart": lambda: series,
        "nested": lambda: mr.block_diag([series, 2.0 * series + 0.5 * whole]),
        "one image": lambda: mr.stack(A).N,
        "a function": lambda: mr.block_diag([E[2], 0.5 * twice, E[3]]),
    }[which]()
    b = cplx(*N.ishape, seed=6).to(device)
    called = "calls Python" in _native.describe(N, [], b)
    assert called == (which == "a function")
    got = mr.cg(N, b, lam=0.3, iters=12, tol=0.0)
    r = b.clone()
    x, p = torch.zeros_like(b), r
    for _ in range(12):
        q = N(p) + 0.3 * p
        a = r.abs().square().sum() / (p.conj() * q).sum()
        x, new = x + a * p, r - a * q
        p = new + new.abs().square().sum() / r.abs().square().sum() * p
        r = new
    assert rel(got, x) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("start", ["everywhere", "a corner"])
def test_the_largest_eigenvalue_of_a_singular_operator(device, start, monkeypatch):
    """Samples that were not measured are no part of it: a projection has the
    eigenvalue 1, whatever the start holds beside its range."""
    mask = (cplx(16, 16, seed=1).real > 0.2).to(device)
    A = mr.Sampling(mask.float(), (16, 16)) @ mr.FFT((16, 16), axes=(0, 1))
    like = torch.zeros(16, 16, dtype=torch.complex64, device=device)
    if start == "a corner":
        like[2, 3] = 1
    for iters in (2, 12, 60):
        assert abs(mr.max_eig(A.N, like, iters=iters) - 1) < 1e-4
        python = in_python(lambda n=iters: mr.max_eig(A.N, like, n), monkeypatch)
        assert abs(python - 1) < 1e-4


@pytest.mark.parametrize("solver", ["fista", "admm"])
@pytest.mark.parametrize("made", ["parts", "successive", "normalized", "box", "own"])
def test_gradients_of_weights_inside_priors(solver, made):
    """Of a prior in a prior, of a bound, and of a function in one."""
    P = mr.priors
    b, c = torch.randn(
        2, 3, 8, 8, dtype=torch.complex64, generator=torch.Generator().manual_seed(0)
    )
    D = torch.rand(3, 8, 8, generator=torch.Generator().manual_seed(1)) + 0.5
    N = mr.Diagonal(D).N

    def prior(w):
        waves = P.Wavelet((-2, -1), w, randshift=False)
        shrinks = P.ImplicitPrior(lambda v: v / (1 + w))
        return {
            "parts": lambda: P.Parts((1, None), (2, waves)),
            "successive": lambda: P.Successive(waves, P.L1(0.1)),
            "normalized": lambda: P.Normalized(P.L1(w)),
            "box": lambda: P.Box(-w, w),
            "own": lambda: P.Parts((2, shrinks), (1, None)),
        }[made]()

    def loss(w):
        # FISTA's momentum in the differences as well, as the gradient has it.
        how = {"cg_iters": 20} if solver == "admm" else {"pqr": (1, 1, 4)}
        x = getattr(mr, solver)(N, b, prior(w), iters=100, **how)
        return (c.conj() * x).sum().real

    w = torch.tensor(0.05 if made == "normalized" else 0.2, requires_grad=True)
    loss(w).backward()
    with torch.no_grad():
        want = (loss(w + 1e-3) - loss(w - 1e-3)) / 2e-3
    # Entries that pass a threshold in between make the difference rough.
    assert abs(float(w.grad - want)) < 8e-2 * abs(float(want)) + 5e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("check", [0, 2])
@pytest.mark.parametrize(
    "prior",
    [
        P.L1(0.13),
        P.L2(0.24),
        P.NonNegative(),
        P.RealAbove(0.1),
        P.Box(-0.2, 0.6),
        P.L1(0.13, -1),
    ],
)
def test_optimized_prox_keeps_unprojected_momentum(device, check, prior, monkeypatch):
    """LEAP's second output uses the pre-proximal iterate. A residual check
    separates the product from the update. A joint prior stays separate too."""
    b = cplx(5, 7, 9, seed=3).to(device)
    weights = torch.linspace(0.1, 1.0, b.numel(), device=device).reshape(b.shape)
    normal = mr.Diagonal(weights, b.shape)
    steps = [(0.23 + 0.01 * i, 0.16 - 0.005 * i) for i in range(8)]

    def solve():
        return _loops.fista(
            normal,
            b,
            prior,
            None,
            steps,
            1e-10 if check else 0.0,
            check,
            "optimized",
            None,
        )[0]

    monkeypatch.delenv("MRLANG_STEP_INSIDE", raising=False)
    default = solve()
    monkeypatch.setenv("MRLANG_STEP_INSIDE", "1")
    got = solve()
    want = _solvers._pogm(
        lambda x: weights * x, b, prior.prox, torch.zeros_like(b), steps, None, 1, None
    )
    torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(default, want, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_optimized_momentum_takes_fewer_steps_to_the_same_image(device):
    """Kim and Fessler's, against FISTA's; and it bears a step that is 8 % too long."""
    shape = (24, 20)
    g = torch.Generator().manual_seed(0)
    values = torch.logspace(-3, 0, math.prod(shape))[torch.randperm(480, generator=g)]
    d = values.reshape(shape).to(device)
    b = d * cplx(*shape, seed=1).to(device)
    prior = P.L1(1e-3)

    def solve(iters, step=0.95, pqr="optimized"):
        return mr.fista(lambda v: d * v, b, prior, step=step, iters=iters, pqr=pqr)

    end = solve(6000, pqr=(1, 1, 4))
    assert rel(solve(400), end) < 1e-4
    assert rel(solve(400, 1.08), end) < 1e-4
    for iters in (20, 40, 80):
        assert rel(solve(iters), end) < 0.9 * rel(solve(iters, pqr=(1, 1, 4)), end)
    with torch.no_grad():  # nobody can tell what a function depends on
        found = mr.fista(lambda v: d * v, b, prior, iters=400)
    assert rel(found, end) < 1e-4
    with pytest.raises(ValueError, match="optimized"):
        solve(2, pqr="fastest")


@pytest.mark.parametrize("pqr", [None, "optimized"])
@pytest.mark.parametrize("tol", [0.0, 1e-9])
def test_fista_from_zero_starts_without_a_product(pqr, tol, monkeypatch):
    """The normal operator of zeros is zero, and nobody computes it."""
    A, b = problem("cpu")
    calls = []

    def normal(x):
        calls.append(1)
        return A.N(x)

    prior, how = mr.priors.L1(0.05), {"step": 0.2, "iters": 4, "tol": tol}
    if pqr:
        how["pqr"] = pqr
    with torch.no_grad():
        got = mr.fista(normal, b, prior, **how)
        assert len(calls) == 3
        mr.fista(normal, b, prior, x0=b, **how)
        assert len(calls) == 7
        monkeypatch.setattr(_native, "library", lambda *_: None)
        assert rel(got, mr.fista(A.N, b, prior, **how)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["l1", "wavelet", "low rank", "average"])
def test_solves_with_a_gradient_leave_nothing_behind(kind, device, monkeypatch):
    """The operator keeps the plans of small solves, but not those that hold the arrays
    of a solve: a card lost 14 images with every one of them."""
    from mrlang import _items, _places

    monkeypatch.setenv("MRLANG_PLACES", "4")
    made = {}

    def count(kind):
        start, refs = kind.__init__, made.setdefault(kind, [])

        def counted(self, *args, **more):
            start(self, *args, **more)
            refs.append(weakref.ref(self))

        monkeypatch.setattr(kind, "__init__", counted)

    # The derivative of a prior holds the image that it is taken at.
    slope = mr.priors.Tangent if kind == "l1" else mr.priors.Slope
    count(_items.Items if device == "cpu" else _places.Places)
    count(slope)
    g = torch.Generator().manual_seed(5)
    shape, axes = (32, 32, 32), (-3, -2, -1)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g).to(device)
    mask = (torch.rand(32, 32, 1, generator=g) < 0.5).float().to(device)
    A = mr.Sense(maps, mask=mask)
    b = A.N(torch.randn(shape, dtype=torch.complex64, generator=g).to(device))
    prior = {
        "l1": lambda w: mr.priors.L1(w),
        "wavelet": lambda w: mr.priors.Wavelet(axes, w, randshift=False),
        "low rank": lambda w: mr.priors.LocallyLowRank(
            (-3,), w, block=4, randshift=False
        ),
        "average": lambda w: mr.priors.Average(
            mr.priors.Wavelet(axes, w, randshift=False), mr.priors.L1(0.01)
        ),
    }[kind]
    held = []
    for _ in range(4):
        w = torch.tensor(0.05, requires_grad=True)
        x = mr.admm(A.N, b.clone().requires_grad_(), prior(w), rho=0.5, iters=3)
        x.abs().square().sum().backward()
        del x, w
        gc.collect()
        if device == "cuda":
            torch.cuda.synchronize()
            held.append(torch.cuda.memory_allocated())
    for which, refs in made.items():
        assert refs, f"no {which.__name__} was made"
        assert not [p for p in refs if p() is not None], which.__name__
    assert not held or held[-1] - held[0] < b.numel() * b.element_size()


@pytest.mark.parametrize("frames", [0, 12])
def test_the_step_is_found_once_for_an_operator(frames, monkeypatch):
    """Another right-hand side, weight or prior asks for no more products."""
    shape = (frames, 40, 40) if frames else (40, 40)
    maps = torch.randn(4, 40, 40, dtype=torch.complex64)
    A = mr.Sense(maps, mask=(torch.rand(shape) > 0.4).float(), image_shape=shape)
    b = A.H(A(torch.randn(shape, dtype=torch.complex64)))
    found = []
    lanczos = _native.lanczos
    monkeypatch.setattr(_native, "lanczos", lambda *a: found.append(1) or lanczos(*a))
    P = mr.priors
    for solve in (
        lambda N, w: mr.fista(N, w * b, P.Wavelet((-2, -1), w), iters=6),
        lambda N, w: mr.pridu(N, w * b, P.TotalVariation((-2, -1), w), iters=6),
        lambda N, w: mr.Unrolled(mr.PRIDUBlock(P.TotalVariation((-2, -1), w)), 6)(
            N, w * b
        ),
    ):
        first, begun = solve(A.N, 0.02), len(found)
        again = solve(A.N, 0.02)
        solve(A.N, 0.01)
        assert len(found) == begun
        assert torch.equal(first, again)
    other = mr.Sense(2 * maps, mask=torch.ones(shape), image_shape=shape)
    begun = len(found)
    mr.fista(other.N, b, P.Wavelet((-2, -1), 0.01), iters=6)
    assert len(found) > begun or frames


def test_weights_that_were_written_into_have_another_step():
    maps = torch.randn(4, 24, 24, dtype=torch.complex64)
    A = mr.Sense(maps, mask=torch.ones(24, 24))
    x = torch.randn(24, 24, dtype=torch.complex64)
    prior = mr.priors.Wavelet((-2, -1), 1e-4)
    mr.fista(A.N, A.H(A(x)), prior, iters=3)
    maps *= 3
    # From the old step this would diverge.
    got = mr.fista(A.N, A.H(A(x)), prior, iters=60)
    assert (got - x).norm() < 0.1 * x.norm()
