"""FISTA's gradient step in the last store of the encoding's kernel (``Descent``,
runtime/cuda/lines/lines.cuh), run on the CPU."""

import ctypes
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _layout, _native, _runtime
from mrlang._apply import _memref
from mrlang._coils import CoilKernels, Made
from mrlang._linop import FFT, resolved
from test_columns_on_host import KEEP, _matrix, _rel, cplx, lines
from test_frontend import _host_line_kernel
from test_series_on_host import hermitian, series, with_matrix

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
VOLUME, SLICES = (6, 10, 24), (5, 12, 40)


def volume(rank, maps=None, shape=VOLUME):
    """Lines of a volume, with a basis or without."""
    if rank == 1:
        C = mr.Coils(cplx(3, *shape), shape)
        F = FFT(C.oshape, axes=(1, 2), centred=False)
        return C.H @ F.H @ _layout._Lines(0.2 + lines(shape), C.oshape) @ F @ C
    C = maps or mr.Coils(cplx(3, 1, *shape), (rank, *shape))
    F = FFT(C.oshape, axes=(2, 3), centred=False)
    mix = _layout._LineMix(_matrix(shape, rank, True)[..., None], C.oshape)
    return C.H @ F.H @ mix @ F @ C


def slices(rank):
    if rank == 1:
        return series(cplx(3, 1, *SLICES[1:]), 0.2 + lines(SLICES), SLICES)
    packed, _ = hermitian(rank, *SLICES[:2], 1)
    return with_matrix(cplx(3, 1, 1, *SLICES[1:]), packed, (rank, *SLICES))


# What it is: the operator, and the settings under which its kernel can.
CASES = {
    "lines, a basis": (lambda: volume(3), {}),
    "lines, maps made inside": (
        lambda: volume(3, Made(CoilKernels(cplx(3, 4, 5, 6), (3, *VOLUME), 2.0))),
        {},
    ),
    "lines, coils together": (lambda: volume(1), {"MRLANG_STRIPS": "1"}),
    "lines, places in front": (lambda: volume(1, shape=(16, 16, 45)), {}),
    "slices": (lambda: slices(1), {}),
    "slices, a basis": (lambda: slices(3), {}),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A case's operator, library, entry and weights, compiled once."""
    made = {}

    def of(name):
        if name not in made:
            folder, A = tmp_path_factory.mktemp("descent"), CASES[name][0]()
            fn = _host_line_kernel(A, folder)
            if fn is None:
                pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
            (unit,) = folder.glob("*.cu")
            lib = card_on_host.lines(folder, unit, define=["MRLANG_PIECE=8"])
            given = [a for v in fn[1] for a in _memref(resolved(v))]
            made[name] = A, lib, fn[0].__name__, given, fn
        return made[name]

    return of


@pytest.fixture(params=CASES)
def case(request, built, monkeypatch):
    for key, value in CASES[request.param][1].items():
        monkeypatch.setenv(key, value)
    A, lib, name, given, _ = built(request.param)
    lib.card_is(2)  # processors enough for planes in the cache
    return A, lib, name, given


def test_the_step_is_written_over_the_image(case, monkeypatch):
    A, lib, name, given = case
    product = getattr(lib, name)
    x, b = cplx(*A.ishape, seed=1), cplx(*A.ishape, seed=2)
    y = torch.zeros_like(x)
    assert product(*_memref(x), *given, *_memref(y)) == 0
    want, kept = x - 0.3 * (y - b), x.clone()

    def asked(z, **more):
        how = {"p": z.data_ptr(), "size": z.numel(), "b": b.data_ptr()}
        how |= {"of_p": 1.0, "of_answer": -0.3, "of_b": 0.3}
        ends = _native.Ends(**(how | more))
        lib.mrlang_lines_ends(ctypes.byref(ends))
        out = torch.full_like(x, 7)
        assert product(*_memref(z), *given, *_memref(out)) == 0
        lib.mrlang_lines_forget()
        return ends.done, out

    done, out = asked(x)
    assert done == 1 and _rel(x, want) < 1e-6
    assert torch.equal(out, torch.full_like(x, 7))  # the answer goes nowhere
    # Of another image or size, or added to an array: the product alone.
    for more in ({"p": b.data_ptr()}, {"size": 3}):
        x.copy_(kept)
        done, out = asked(x, **more)
        assert done == 0 and torch.equal(x, kept) and _rel(out, y) < 1e-6
    monkeypatch.setenv("MRLANG_STEP_INSIDE", "0")
    done, out = asked(x)
    assert done == 0 and torch.equal(x, kept) and _rel(out, y) < 1e-6
    monkeypatch.delenv("MRLANG_STEP_INSIDE")
    lib.mrlang_lines_tune(KEEP, 1)
    try:
        done, out = asked(x)
    finally:
        lib.mrlang_lines_tune(KEEP, 0)
    assert done == 0 and torch.equal(x, kept) and _rel(out, y + 7) < 1e-6


def test_coils_in_two_groups_leave_it_to_the_solver(built, monkeypatch, tmp_path):
    """The second group would read an image that is written over already."""
    A = volume(3)
    if _host_line_kernel(A, tmp_path) is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    (unit,) = tmp_path.glob("*.cu")
    lib = card_on_host.lines(tmp_path, unit, define=["MRLANG_PIECE=12"])
    name, weights = _host_line_kernel(A, tmp_path)
    given = [a for v in weights for a in _memref(resolved(v))]
    x, y = cplx(*A.ishape, seed=1), torch.zeros(A.ishape, dtype=torch.complex64)
    kept = x.clone()
    ends = _native.Ends(p=x.data_ptr(), size=x.numel(), b=y.data_ptr())
    lib.mrlang_lines_ends(ctypes.byref(ends))
    assert getattr(lib, name.__name__)(*_memref(x), *given, *_memref(y)) == 0
    assert ends.done == 0 and torch.equal(x, kept) and y.norm() > 0


@pytest.fixture(scope="module")
def solvers(tmp_path_factory):
    return card_on_host.library("solvers", tmp_path_factory.mktemp("solvers"))


@pytest.mark.parametrize("tol", [0.0, 1e-9], ids=["", "looks at the residual"])
def test_a_whole_solve(case, solvers, tol, monkeypatch):
    """With the step in the kernel, and with the pass behind it: the same images."""
    if _runtime.solver_library("cpu") is None:
        pytest.skip("the solvers are not built")
    A, lib, name, given = case
    monkeypatch.setattr(_runtime, "symbol", lambda *_: name)
    monkeypatch.setattr(_runtime, "line_libraries", lambda: [lib])
    kernel = _runtime._line_kernel("", None, [lib])
    fn = solvers.mrlang_cuda_fista
    fn.restype = ctypes.c_int64
    fn.argtypes = [ctypes.c_void_p] * 3
    room = torch.empty(solvers.mrlang_cuda_solver_scalars(), dtype=torch.float64)

    def run(f, _threads):
        return fn(f, room.data_ptr(), None)

    card = types.SimpleNamespace(mrlang_cpu_fista=run)
    monkeypatch.setattr(_native, "solver_library", lambda *_: card)
    b, x0 = cplx(*A.ishape, seed=2), cplx(*A.ishape, seed=3)
    y = torch.zeros_like(b)
    assert getattr(lib, name)(*_memref(b), *given, *_memref(y)) == 0
    pools, step = [], float(0.5 * b.norm() / y.norm())

    def solve():
        def program(_normal, pool):
            pool.buffers[2].fill_(7)
            pools.append(pool)
            words = [*_memref(b), *given, *_memref(b)]
            words = [w if isinstance(w, int) else w.value or 0 for w in words]
            slot = len(words) - len(_memref(b))
            packed = (ctypes.c_int64 * len(words))(*words)
            made = _native.Step(
                *(ctypes.addressof(kernel.lines), packed, (0.0,), 0, _native.LINES),
                *(len(words), slot, _native.INPUT, _native.OUTPUT, 0),
            )
            steps = (_native.Step * 1)(made)
            struct = _native._Program(
                *(steps, pool.pointers(), _native._HOST(lambda *_: 1), None, 1),
                ctypes.pointer(_native.Ends()),
            )
            return types.SimpleNamespace(struct=lambda: struct, keep=packed)

        monkeypatch.setattr(_native, "_program", program)
        steps, pqr = [(step, 0.01 * step)] * 3, (1.0, 1.0, 4.0)
        prior = mr.priors.L1(1.0)
        x = _native.fista(None, b, prior, x0, steps, tol, 2, pqr, None)[0]
        return x.clone(), pools[-1].buffers[2]

    # The other time nobody passes on what the solver asks for.
    silent = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda ends: None)
    way, asks = kernel.lines.ways[0], kernel.lines.ways[0].ends
    way.ends = ctypes.cast(silent, ctypes.c_void_p).value
    want, answers = solve()
    assert bool(answers.eq(7).all()) is False
    way.ends = asks
    got, answers = solve()
    assert bool(answers.eq(7).all()) is (tol == 0)  # no answer was written
    assert _rel(got, want) < 1e-6 and _rel(got, x0) > 1e-2
