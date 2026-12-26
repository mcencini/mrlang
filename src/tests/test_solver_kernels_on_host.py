"""Proximal steps, bounds and series of operators in the solvers' version for a card,
compiled for the CPU, against the CPU's own."""

import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _infimal, _native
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

    solvers = {f"mrlang_cpu_{n}": on_card(n) for n in ("cg", "fista", "admm")}

    def run(solve):
        with monkeypatch.context() as patch, torch.no_grad():
            there = types.SimpleNamespace(**solvers)
            patch.setattr(_native, "solver_library", lambda kind, wide=False: there)
            out = solve()
        assert calls
        return out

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
