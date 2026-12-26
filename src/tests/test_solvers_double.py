"""The C++ solvers in double precision, and the card's version of them in both
precisions, compiled for the CPU, against the Python loops."""

import functools
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _native
from mrlang._runtime import solver_library
from test_algebra import DEVICES, rel
from test_native_solvers import PRIORS, Dense, DoubleTV, in_python, problem

KINDS = [torch.complex64, torch.complex128]


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu", True) is None:
        pytest.skip("the module is not built: tools/build_modules.py")


def doubled(device, shape=(16, 32)):
    """A normal operator as a function, as there are no double kernels here."""
    A, b = problem("cpu", shape)
    N = Dense(A).N
    if device == "cpu":
        return N, b.to(torch.complex128)
    return lambda v: N(v.cpu()).to(device), b.to(device, torch.complex128)


def check_all(normal, b, priors, monkeypatch, bound, iters, brief=False):
    def python(solve):
        return in_python(solve, monkeypatch)

    def largest():
        return torch.tensor(mr.max_eig(normal, b, 5))

    assert rel(largest(), python(largest)) < bound
    for x0 in (b.flip(0),) if brief else (None, b.flip(0)):
        for tol in (1e-3,) if brief else (0.0, 1e-3):
            how = {"lam": 0.1, "x0": x0, "iters": iters, "tol": tol}
            got = mr.cg(normal, b, **how)
            assert got.dtype == b.dtype
            assert rel(got, python(lambda how=how: mr.cg(normal, b, **how))) < bound
        for name, make in priors.items():

            def fista(make=make, x0=x0):
                return mr.fista(normal, b, make(0.05), step=0.1, iters=iters, x0=x0)

            def admm(make=make, x0=x0, **options):
                how = {
                    "iters": iters,
                    "cg_iters": 2,
                    "cg_tol": 0.0,
                    "x0": x0,
                    **options,
                }
                return mr.admm(normal, b, make(0.05), **how)

            solves = [admm, functools.partial(admm, dynamic_rho=True, mu=1.1)]
            if name != "TV":
                solves.append(fista)
            for solve in solves[1:] if brief else solves:
                assert rel(solve(), python(solve)) < bound, name


@pytest.mark.parametrize("device", DEVICES)
def test_double_precision_does_what_the_python_loops_do(device, monkeypatch):
    normal, b = doubled(device)
    priors = {k: v for k, v in PRIORS.items() if k not in ("low rank", "wavelet")}
    priors["low rank"] = lambda w: mr.priors.LocallyLowRank(
        (-1,), 0.2 * w, block=8, randshift=False
    )
    if device == "cpu":
        priors["TV"] = lambda w: DoubleTV((-2, -1), w)
    check_all(normal, b, priors, monkeypatch, 1e-11, 8)


def test_the_plan_of_a_double_solve():
    normal, b = doubled("cpu")
    text = mr.solver_plan(normal, [mr.priors.L1(0.1), mr.priors.Wavelet((-1,), 0.1)], b)
    assert text.count(": in C++") == 1  # the L1 norm
    assert "single precision" in text


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
@pytest.mark.parametrize("dtype", KINDS)
def test_the_kernels_of_a_card(dtype, tmp_path, monkeypatch):
    real = "double" if dtype == torch.complex128 else "float"
    lib = card_on_host.library("solvers", tmp_path, f"-DMRLANG_REAL={real}")
    kept = solver_library("cpu", dtype == torch.complex128)
    room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)
    calls = []

    def on_card(name):
        fn = getattr(lib, f"mrlang_cuda_{name}")
        same = getattr(kept, f"mrlang_cpu_{name}")
        fn.restype = same.restype
        fn.argtypes = [*same.argtypes[:-1], *[card_on_host.ctypes.c_void_p] * 2]

        def call(*args):  # the last is the number of threads
            calls.append(name)
            return fn(*args[:-1], room.data_ptr(), None)

        return call

    names = ("cg", "lanczos", "fista", "admm")
    card = types.SimpleNamespace(**{f"mrlang_cpu_{n}": on_card(n) for n in names})
    monkeypatch.setattr(_native, "solver_library", lambda kind, wide=False: card)
    if dtype == torch.complex128:
        normal, b = doubled("cpu")
        tv = lambda w: DoubleTV((-2, -1), w)  # noqa: E731
    else:
        A, b = problem("cpu", (16, 32))
        normal = A.N
        tv = lambda w: mr.priors.TotalVariation((-2, -1), w)  # noqa: E731
    priors = {k: PRIORS[k] for k in ("joint",)} | {"TV": tv}
    bound = 1e-11 if dtype == torch.complex128 else 2e-5
    check_all(normal, b, priors, monkeypatch, bound, 3, brief=True)
    assert set(calls) == set(names)
