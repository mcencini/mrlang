"""Proximal steps, bounds and series of operators in the solvers' version for a card,
compiled for the CPU, against the CPU's own."""

import types

import card_on_host
import mrlang as mr
import numpy as np
import pytest
import torch
from mrlang import _infimal, _mix_solve, _native, _tape
from mrlang._runtime import solver_library
from test_algebra import cplx, rel
from test_infimal import pairs

P = mr.priors

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return card_on_host.library("solvers", tmp_path_factory.mktemp("solvers"))


@pytest.fixture
def card(library, monkeypatch):
    """``card(run)``: what ``run()`` returns with the solvers of a card."""
    places, calls = ((library, "cuda"), (solver_library("cpu"), "cpu")), []
    room = torch.empty(library.mrlang_cuda_solver_scalars(), dtype=torch.float64)

    def on_card(name):
        fn, same = (getattr(k, f"mrlang_{d}_{name}") for k, d in places)
        fn.restype = same.restype
        fn.argtypes = [*same.argtypes[:-1], *[card_on_host.ctypes.c_void_p] * 2]

        def call(*args):  # the last is the number of threads
            calls.append(name)
            return fn(*args[:-1], room.data_ptr(), None)

        return call

    there = types.SimpleNamespace(**vars(solver_library("cpu")))
    there.mrlang_cpu_layer = on_card("layer")
    there.mrlang_cpu_each = on_card("each")
    for name in ("descent", "halve", "unhalve"):
        setattr(there, f"mrlang_cpu_{name}", on_card(name))
    there.mrlang_cpu_least_squares = on_card("least_squares")
    there.mrlang_cpu_least_squares_cg = on_card("least_squares_cg")
    there.mrlang_cpu_small = on_card("small")
    there.mrlang_cpu_small_room = on_card("small_room")
    there.mrlang_cpu_lanczos = solver_library("cpu").mrlang_cpu_lanczos

    def run(solve, needed=True):
        with monkeypatch.context() as patch, torch.no_grad():
            patch.setattr(_native, "solver_library", lambda kind, wide=False: there)
            out = solve()
        assert calls or not needed
        return out

    run.there = there
    return run


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("axes", [(-2, -1), (-1,), (-2,), (0,), (0, 2), (0, 1, 2)])
def test_normalized(card, held, axes):
    b = cplx(3, 4, 70, seed=4)  # small: a block's threads wait for each other
    b *= torch.logspace(-2, 2, 3)[:, None, None]
    if axes == (-2, -1) and not held:
        b[1] = 0  # a part without a norm
    N = mr.Diagonal(cplx(3, 4, 70, seed=5).real.abs() + 0.5)
    prior = P.Normalized(P.L1(0.01), axes)
    prior = prior._near(b) if held else prior

    def solve():
        return mr.fista(N, b, prior, iters=3, step=0.5)

    got, want = card(solve), solve()
    each = (got - want).flatten(1).norm(dim=1) / want.flatten(1).norm(dim=1)
    assert float(each.nan_to_num().max()) < 2e-6 and rel(want, b) > 1e-2


def test_the_norm_of_a_volume_in_pieces(card):
    """More entries than one block adds up."""
    b = cplx(2, 150, 160, seed=4)
    N, prior = mr.Identity(b.shape), P.Normalized(P.L1(1e-3), (-2, -1))

    def solve():
        return mr.fista(N, b, prior, iters=1, step=0.5)

    assert rel(card(solve), solve()) < 2e-6


@pytest.mark.parametrize("solver", ["fista", "admm"])
@pytest.mark.parametrize("which", ["box", "ball", "ball of channels", "of parts"])
def test_bounds(card, solver, which):
    b = cplx(5, 6, 72, seed=4)
    b[0, :3] = 0
    N = mr.Diagonal(cplx(5, 6, 72, seed=5).real.abs() + 0.5)
    prior = {
        "box": lambda: P.Box(-0.3, torch.tensor(0.5)),
        "ball": lambda: P.Ball(0.7),
        "ball of channels": lambda: P.Ball(1.5, joint_axes=0),
        "of parts": lambda: P.Parts((2, P.Ball(0.4, 0)), (3, P.Box(0.0, 0.2))),
    }[which]()
    how = {"step": 0.5} if solver == "fista" else {"rho": 0.3}

    def solve():
        return getattr(mr, solver)(N, b, prior, iters=4, **how)

    got, want = card(solve), solve()
    assert rel(got, want) < 1e-6 and rel(want, b) > 0.1


@pytest.mark.parametrize("prior", ["TotalVariation", "TotalGeneralizedVariation"])
def test_sums_with_a_second_result(card, monkeypatch, prior):
    """An image and its extrapolation from the last one, made in one pass."""
    size = 9, 14, 12
    maps, mask = cplx(3, *size, seed=1), cplx(*size, seed=2).real > 0
    b = mr.Sense(maps, mask=mask).N(cplx(*size, seed=3))

    def solve():  # with a plan of its own
        N = mr.Sense(maps, mask=mask).N
        return mr.pridu(N, b, getattr(P, prior)((-3, -2, -1), 0.05), step=0.9, iters=7)

    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    assert rel(card(solve), want) < 2e-6 and rel(want, b) > 0.1


@pytest.mark.parametrize("prior", ["TotalVariation", "TotalGeneralizedVariation"])
@pytest.mark.parametrize("held", ["whole", "in halves"])
@pytest.mark.parametrize(
    "size", [(35, 17, 70), (2, 33, 9, 64), (3, 1, 5), (3, 70, 130)]
)
def test_a_turn_in_one_sweep(card, library, monkeypatch, size, held, prior):
    """Blocks whose neighbours are other blocks, along every axis and around the end."""
    b, start = cplx(*size, seed=4), cplx(*size, seed=6)
    weights = cplx(*size, seed=5).real.abs() + 0.5
    axes = (-2, -1) if size[-1] == 130 else (-3, -2, -1)  # of slices
    how = {}
    if prior == "TotalVariation" and len(size) == 3:
        how["where"] = torch.rand(size, generator=torch.Generator().manual_seed(4))

    def solve():  # with a plan of its own
        near = getattr(P, prior)(axes, 0.05, **how)
        return mr.pridu(mr.Diagonal(weights), b, near, step=0.5, iters=5, x0=start)

    monkeypatch.setattr(_tape, "_HALVED", 0 if held == "in halves" else 1 << 40)
    monkeypatch.setenv("MRLANG_HOST_PROCESSORS", "0")  # which any size fills
    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    widest = card_on_host.ctypes.c_int.in_dll(library, "card_widest")
    widest.value = 0
    assert rel(card(solve), want) < 2e-6 and rel(want, b) > 0.05
    if len(axes) == 3:
        assert widest.value == 512  # threads of a block, which other passes do not have
        monkeypatch.setenv("MRLANG_HOST_PROCESSORS", "84")
        widest.value = 0
        assert (
            rel(card(solve), want) < 2e-6 and widest.value == 256
        )  # too few for a card


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("size", [(35, 17, 70), (3, 40, 130)])
def test_admm_between_its_solves_in_one_sweep(
    card, library, monkeypatch, size, started
):
    b = cplx(*size, seed=4)
    weights = cplx(*size, seed=5).real.abs() + 0.5
    axes = (-2, -1) if size[-1] == 130 else (-3, -2, -1)
    how = {"x0": cplx(*size, seed=6)} if started else {}

    def solve():
        near = P.TotalVariation(axes, 0.05)
        N = mr.Diagonal(weights)
        return mr.admm(N, b, near, rho=0.3, iters=5, cg_iters=2, **how)

    monkeypatch.setenv("MRLANG_HALVES", "0")  # whose rounding would hide the rest
    monkeypatch.setenv("MRLANG_HOST_PROCESSORS", "0")
    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    widest = card_on_host.ctypes.c_int.in_dll(library, "card_widest")
    widest.value = 0
    assert rel(card(solve), want) < 2e-6 and rel(want, b) > 0.05
    if len(axes) == 3:
        assert widest.value == 512


@pytest.mark.parametrize("prior", ["TotalVariation", "TotalGeneralizedVariation"])
def test_a_gradients_turn_in_one_sweep(card, library, monkeypatch, prior):
    size, turns = (35, 17, 70), []
    b, y = cplx(*size, seed=4), cplx(*size, seed=6)
    weights = cplx(*size, seed=5).real.abs() + 0.5
    widest = card_on_host.ctypes.c_int.in_dll(library, "card_widest")

    def solve():
        near = getattr(P, prior)((-3, -2, -1), 0.05)
        given = b.clone().requires_grad_()
        with torch.enable_grad():
            x = mr.pridu(mr.Diagonal(weights), given, near, step=0.5, iters=5)
            widest.value = 0
            (x.conj() * y).real.sum().backward()
        turns.append(widest.value)
        return given.grad

    monkeypatch.setattr(_tape, "_HALVED", 0)
    monkeypatch.setenv("MRLANG_HOST_PROCESSORS", "0")
    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    assert rel(card(solve), want) < 1e-4 and rel(want, y) > 0.05
    assert turns == [0, 512]


def smooth(prior, size):
    axes = tuple(range(-len(size), 0))
    if prior == "each direction":
        return P.TotalVariation(axes, 0.05, isotropic=False)
    if prior == "by place":
        where = torch.rand(size, generator=torch.Generator().manual_seed(4))
        return P.TotalVariation(axes, 0.05, where=where)
    return getattr(P, prior)(axes, 0.05)


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("size", [(12, 10), (6, 9, 8)])
@pytest.mark.parametrize(
    "prior",
    ["TotalVariation", "TotalGeneralizedVariation", "each direction", "by place"],
)
def test_the_gradient_of_a_primal_dual_solve(card, monkeypatch, prior, size, stored):
    """Whose derivatives of shrinkages are taken in the pass that makes what they are
    applied to, at a point in halves (``stored``) or not."""
    maps, mask = cplx(3, *size, seed=1), cplx(*size, seed=2).real > 0
    b = mr.Sense(maps, mask=mask).N(cplx(*size, seed=3))
    monkeypatch.setattr(_tape, "_HALVED", 0 if stored else 1 << 40)

    def solve():
        N, at = mr.Sense(maps, mask=mask).N, b.clone().requires_grad_()
        with torch.enable_grad():
            x = mr.pridu(N, at, smooth(prior, size), step=0.9, iters=9)
            return torch.autograd.grad(x.abs().square().sum(), at)[0]

    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    # Halves alone move the gradient by 2e-5 either way.  Where a number lies between
    # two of them, its last bit in single precision says which it becomes.
    limit = 5e-5 if stored else 5e-6
    assert rel(card(solve), want) < limit and rel(want, 2 * b) > 0.1


@pytest.mark.parametrize("axes", [(0, 1, 2), (1, 2), (0, 2)])
@pytest.mark.parametrize("prior", ["TotalVariation", "TotalGeneralizedVariation"])
def test_threads_that_take_several_voxels(card, monkeypatch, prior, axes):
    """More voxels than a launch has threads: each finds its next one's neighbours by a
    fixed step along every axis."""
    size = (47, 45, 43)
    assert np.prod(size) > 256 * 256
    maps = cplx(1, *size, seed=1)
    maps = maps / maps.abs()
    N = mr.Sense(maps, mask=cplx(*size, seed=2).real > 0).N
    b = N(cplx(*size, seed=3))

    def solve():
        return mr.pridu(N, b, getattr(P, prior)(axes, 0.05), step=0.9, iters=4)

    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    assert rel(card(solve), want) < 5e-6 and rel(want, b) > 0.1


def test_two_sums_before_a_linear_solve(card, monkeypatch):
    """One pass where there were two: the solve behind them moves up in the list."""
    size, axes = (6, 9, 8), (-3, -2, -1)
    maps, mask = cplx(3, *size, seed=1), cplx(*size, seed=2).real > 0
    b = mr.Sense(maps, mask=mask).N(cplx(*size, seed=3))

    def solve():
        N, at = mr.Sense(maps, mask=mask).N, b.clone().requires_grad_()
        prior = P.Average(P.LocallySparse(axes, 0.03, block=(2, 3, 2)), P.L1(0.05))
        with torch.enable_grad():
            block = mr.ADMMBlock(prior, rho=0.5, cg_iters=30, cg_tol=1e-7)
            x = mr.Unrolled(block, 5)(N, at)
            return torch.autograd.grad(x.abs().square().sum(), at)[0]

    want = solve()
    monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    assert rel(card(solve), want) < 5e-6 and rel(want, 2 * b) > 0.1


def test_a_series_of_different_operators(card):
    size = 24, 20
    maps = cplx(3, *size, seed=1)
    E = [mr.Sense(maps, mask=cplx(*size, seed=t).real > -0.3).N for t in (9, 10, 11)]
    D = mr.Diagonal(cplx(*size, seed=5)).N
    N = mr.block_diag([E[0], 0.5 * E[1], D, mr.Identity(size), E[2] + 0.1 * D])
    b = cplx(*N.ishape, seed=6)

    def solve():
        return mr.cg(N, b, lam=0.3, iters=5, tol=0.0)

    assert rel(card(solve), solve()) < 2e-6


@pytest.mark.parametrize("shape", [(9,), (1, 7, 8), (2, 3, 1, 4)])
@pytest.mark.parametrize("kind", ["N", "share", "rest"])
def test_what_lies_between_the_transforms_of_an_infimal_convolution(
    library, monkeypatch, shape, kind
):
    b = cplx(*shape, seed=0)
    there = types.SimpleNamespace(mrlang_cpu_symbol=library.mrlang_cuda_symbol)
    for pair in pairs(shape):
        op = getattr(pair, kind)
        with monkeypatch.context() as patch:
            patch.setattr(_infimal, "solver_library", lambda kind: there)
            got = mr.cg(op, b, iters=3, tol=0.0, lam=1.0)
        want = mr.cg(op._apply_native, b, iters=3, tol=0.0, lam=1.0)
        assert rel(got, want) < 2e-6, op


@pytest.fixture(scope="module")
def wavelet(tmp_path_factory):
    return card_on_host.library("wavelet", tmp_path_factory.mktemp("wavelet"))


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize(
    "shape, axes, family, edges, joint, levels, randshift",
    [
        ((32, 34), (0, 1), "dau2", "mirror", (), None, True),
        ((2, 32, 32), (1, 2), "haar", "periodic", (0,), None, True),
        ((32, 36), (0, 1), "db4", "mirror", (), 2, False),
        ((32, 32), (0, 1), "cdf44", "periodic", (), 2, False),
        ((20, 32), (0, 1), "cdf44", "mirror", (), 2, True),
        ((16, 16, 16), (0, 1, 2), "db2", "mirror", (), 2, True),
        ((18, 72), (0, 1), "dau2", "mirror", (), None, False),
    ],
)
def test_a_wavelet_slope_keeps_its_point(
    card,
    wavelet,
    monkeypatch,
    ahead,
    shape,
    axes,
    family,
    edges,
    joint,
    levels,
    randshift,
):
    """Repeatedly apply the same linearized step, with its point kept."""
    g = torch.Generator().manual_seed(740178)
    b, point = (
        torch.randn(shape, dtype=torch.complex64, generator=g) for _ in range(2)
    )
    kept = point.clone()
    N = mr.Identity(shape)

    def solve():
        prior = P.Wavelet(
            axes,
            0.6,
            joint,
            family=family,
            edges=edges,
            levels=levels,
            seed=3,
            randshift=randshift,
        )
        return mr.fista(N, b, P.Slope(prior, point, ahead), step=0.4, iters=3)

    want = solve()
    assert torch.equal(point, kept)
    native = _native.ProxStep._wavelet
    calls = []

    def step(self, *args):
        native(self, *args)
        if self.native:
            self.c.function = card_on_host.ctypes.cast(
                wavelet.mrlang_cuda_wavelet, card_on_host.ctypes.c_void_p
            )
            self.c.levels = card_on_host.ctypes.cast(
                wavelet.mrlang_cuda_wavelet_levels, card_on_host.ctypes.c_void_p
            )
            calls.append(1)

    monkeypatch.setattr(_native.ProxStep, "_wavelet", step)
    got = card(solve)
    assert calls
    assert torch.equal(point, kept), (rel(point, kept), rel(got, want))
    assert rel(got, want) < 2e-6


@pytest.fixture
def least(library, card, monkeypatch):
    """``card`` for ``mr.least_squares``, with a card's way through Python."""
    steps = library.mrlang_cuda_solves

    def run(solve, needed=True):
        with monkeypatch.context() as patch:
            patch.setattr(_mix_solve, "_on_card", lambda device: True)
            patch.setattr(card.there, "mrlang_cpu_solves", steps, raising=False)
            return card(solve, needed)

    return run


@pytest.mark.parametrize("method", ["lsqr", "lsmr"])
@pytest.mark.parametrize("damp", [0.0, 0.35])
@pytest.mark.parametrize("size", [(9, 4), (4, 9), (3, 40)])
def test_bidiagonalization(least, method, damp, size):
    """Fewer samples than unknowns, or more: sums of different numbers of parts."""
    (m, n), many = size, 170 if size[0] == 3 else 1
    a = cplx(m, n, many, seed=1)
    A, b = mr.Mix(a, (n, many)), cplx(m, many, seed=2)

    def solve(**how):
        how = {"iters": 60, "check": 1, "damp": damp, "tol": 1e-5} | how
        return mr.least_squares(A, b, method=method, **how)

    got, want = least(solve), solve()
    assert got.converged and want.converged
    assert abs(got.iterations - want.iterations) <= 1
    assert got.normal_residual <= 1e-5 * got.initial_normal_residual
    each = a.movedim(-1, 0).cdouble()
    more = torch.cat([each, damp * torch.eye(n).expand(many, n, n)], 1)
    right = torch.cat([b.mT.cdouble(), torch.zeros(many, n)], 1)[..., None]
    ref = torch.linalg.pinv(more, rtol=1e-10) @ right
    assert rel(got.x, ref[..., 0].mT) < 1e-4
    few = least(lambda: solve(iters=3)), solve(iters=3)
    assert rel(few[0].x, few[1].x) < 2e-6 and few[0].iterations == 3


def test_a_card_waits_only_to_look(least, library):
    """The rotations stay on the card."""
    A, b = mr.Mix(cplx(9, 6, seed=1), (6,)), cplx(9, seed=2)
    reads = library.mrlang_cuda_solver_reads
    reads.restype = card_on_host.ctypes.c_int64

    def waits(iters):
        before = reads()
        how = {"iters": iters, "check": 100, "tol": 1e-7}
        least(lambda: mr.lsmr(A, b, **how))
        return reads() - before

    assert waits(2) == waits(5)


@pytest.mark.parametrize("solve", [mr.lsqr, mr.lsmr])
@pytest.mark.parametrize("scale", [1.0, 1e-25, 1e12])
def test_bidiagonalization_ends(least, solve, scale):
    """Data of any size, a system that one step solves, and data that give nothing."""
    A, b = mr.Diagonal(torch.tensor([0.0, 2.0])), scale * torch.tensor([0, 1j])
    out = least(lambda: solve(A, b))
    assert out.converged and rel(out.x / scale, torch.tensor([0, 0.5j])) < 1e-6
    out = least(lambda: solve(A, b.flip(0)))
    assert out.converged and out.iterations == 0 and not out.x.any()


@pytest.mark.parametrize("method", ["auto", "direct", "cg", "lsqr", "lsmr"])
def test_undersampled_sense(least, method):
    """The solvers of one problem, the direct one in batches."""
    grid = 24, 20
    maps = cplx(6, *grid, seed=1) + 1
    mask = torch.zeros(grid)
    mask[1::3] = 1
    A = mr.Sense(maps, mask=mask)
    b = A(cplx(*grid, seed=2)) + 0.05 * A(cplx(*grid, seed=3))

    def solve():
        how = {"damp": 0.4, "tol": 1e-5, "iters": 200, "allow_normal": method == "auto"}
        return mr.least_squares(A, b, method=method, **how)

    got = least(solve)
    want = mr.cg(A.N, A.H(b), lam=0.16, iters=400, tol=1e-7)
    assert got.converged and rel(got.x, want) < 2e-4
    assert got.method == ("direct" if method == "auto" else method)
    assert (got.iterations > 0) == (got.method != "direct")


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize(
    "rows, cols, places, shared",
    [(5, 2, 7, 3), (9, 6, 30, 1), (12, 9, 6, 1), (12, 10, 2, 40), (4, 1, 600, 1)],
)
def test_small_systems(least, single, rows, cols, places, shared):
    """Unknowns that a thread keeps or that need room, and matrices of many vectors."""
    w = cplx(rows, cols, 1, places, seed=1).expand(rows, cols, shared, places)
    A, b = mr.Mix(w, (cols, shared, places)), cplx(rows, shared, places, seed=2)

    def solve(**how):
        how = {"lam": 0.7, "tol": 1e-5, "project": "rhs", "single": single} | how
        return _mix_solve.shifted(A, b, **how)

    want = solve()
    for tile in (None, 1, 4, 1000):
        assert rel(least(lambda t=tile: solve(tile=t)), want) < 1e-6


@pytest.mark.parametrize("cols", [3, 10])
@pytest.mark.parametrize("project", ["rhs", "solution"])
def test_small_systems_with_a_weak_shift(least, cols, project):
    """Two equal columns at half of the places."""
    w = cplx(12, cols, 9, seed=1)
    w[:, 1, ::2] = w[:, 0, ::2]
    A = mr.Mix(w, (cols, 9))
    b = cplx(*(A.oshape if project == "rhs" else A.ishape), seed=2)
    m = w.movedim(-1, 0).cdouble()
    inverse = torch.linalg.pinv(m, rtol=1e-12)
    ref = (inverse if project == "rhs" else inverse.mH) @ b.mT[..., None].cdouble()
    for tile in (None, 2):
        got = least(
            lambda t=tile: _mix_solve.shifted(A, b, lam=1e-9, project=project, tile=t)
        )
        assert rel(got, ref[..., 0].mT) < 1e-5


def test_small_systems_refuse(least):
    """What is wrong is counted on the card and said here."""
    A, b = mr.Mix(cplx(5, 2, 300, seed=1), (2, 300)), cplx(2, 300, seed=2)
    for change, said in ((float("nan"), "right side"), (1.0, "residual")):
        bad = b.clone()
        bad[1, 270] *= change
        with pytest.raises(FloatingPointError, match=said):
            least(lambda b=bad: _mix_solve.shifted(A, b, lam=0.5, tol=1e-12))


def test_the_timed_choice(least):
    """Every method converges there, and the choice is among them."""
    maps = cplx(4, 16, 12, seed=1) + 1
    mask = (cplx(16, 12, seed=2).real > -0.3).float()
    A = mr.Sense(maps, mask=mask)
    b = A(cplx(16, 12, seed=3))
    plan = least(
        lambda: mr.tune_least_squares(A, b, damp=0.5, allow_normal=True, rounds=3)
    )
    timed = {t.method for t in plan.trials if t.rejection is None}
    assert timed == {"cg", "lsqr", "lsmr"} and plan.method in timed


@pytest.mark.parametrize("held", ["whole", "in halves", "tied"])
def test_adam(card, monkeypatch, held):
    """Every number by itself, with moments in halves, and those of a ball together."""
    monkeypatch.setattr(_native, "halved_history", lambda x: held == "in halves")
    x, y = cplx(2, 700, seed=1), cplx(2, 700, seed=2)
    prior = P.Ball(0.9, joint_axes=0) if held == "tied" else None

    def solve():
        def loss(x):
            return (x - y).abs().square().sum()

        with torch.enable_grad():
            return mr.adam(loss, x, iters=20, step=0.05, prior=prior)

    want = solve()
    # Halves: in the last bit of a single, which says what a number is rounded to.
    limit = 5e-5 if held == "in halves" else 1e-6
    assert rel(card(solve), want) < limit and rel(x, want) > 0.1


def test_halves(card):
    """Runs of an array in half precision, the last of them short, and back."""
    x = cplx(1000, seed=1) * torch.logspace(-6, 6, 1000)
    x[256:512] = 0
    want = _native.halve(x)
    got = card(lambda: _native.halve(x))
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    back = _native.unhalve(want, x.shape)
    assert torch.equal(card(lambda: _native.unhalve(want, x.shape)), back)
    assert rel(back, x) < 1e-3


def test_bound_moves(library, tmp_path, monkeypatch):
    """Card steps have one extra argument, the caller's stream."""
    import ctypes

    from mrlang import _runtime

    sampled = card_on_host.library("sampled", tmp_path)
    shape = (3, 5, 7)
    read = mr.Sampled(torch.tensor([[3], [3], [-1], [1]]), shape, ndim=2)
    cut = mr.Extract((0, 1, 2), (3, 3, 5), shape)
    moves = [
        read,
        cut,
        mr.Roll(shape, 2, 1),
        mr.Roll(shape, -1, 2, mode="constant"),
        mr.Roll(shape, -5, 1, mode="constant"),
        mr.Permute(shape, (1, 2, 0)),
    ]
    examples = []
    for move in moves:
        for op in (move, move.H):
            x = cplx(*op.ishape, seed=15126)
            examples.append((op, x, op._apply_native(x)))

    # Only the program's target changes. Every actual tensor stays on the host.
    here = mr.Sampled._here
    monkeypatch.setattr(
        mr.Sampled, "_here", lambda op, device: here(op, torch.device("cpu"))
    )
    monkeypatch.setattr(_runtime, "sampled_library", lambda kind: sampled)
    monkeypatch.setattr(_native, "solver_library", lambda *args: library)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device: types.SimpleNamespace(cuda_stream=151),
    )
    for op, x, expected in examples:
        program = _native.Program(mr.Identity(x.shape), _native.Pool([x]))
        program.steps.clear()
        program.device = torch.device("cuda")
        program._one(types.SimpleNamespace(op=op), 0, 1)
        (step,) = program.steps
        assert step.kind == _native.KERNEL and step.count == 6 and step.args[5] == 151
        call = ctypes.CFUNCTYPE(ctypes.c_int64, *([ctypes.c_void_p] * 6))(step.fn)
        out = torch.full(op.oshape, torch.nan, dtype=x.dtype)
        assert (
            call(
                x.data_ptr(),
                x.data_ptr(),
                out.data_ptr(),
                out.data_ptr(),
                *step.args[4:6],
            )
            == 0
        )
        torch.testing.assert_close(out, expected)
