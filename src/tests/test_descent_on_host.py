"""What the solvers leave to the last store of the encoding's kernel, run on the CPU:
FISTA's gradient step (``Descent``, runtime/cuda/lines/lines.cuh) and conjugate
gradients' sum, with total variation's term where there is one (``Last``)."""

import ctypes
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _layout, _loops, _native, _runtime, _solvers, _splits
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


PLANES = {"MRLANG_PLANES": "1"}  # small as they are
TOGETHER = PLANES | {"MRLANG_STRIPS": "1"}

# What it is: the operator, and the settings under which its kernel can.
CASES = {
    "lines, a basis": (lambda: volume(3), {}),
    "lines, maps made inside": (
        lambda: volume(3, Made(CoilKernels(cplx(3, 4, 5, 6), (3, *VOLUME), 2.0))),
        {},
    ),
    "lines, coils together": (lambda: volume(1), TOGETHER),
    "lines, places in front": (lambda: volume(1, shape=(16, 16, 45)), PLANES),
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
        how = {"p": z.data_ptr(), "entries": z.numel(), "b": b.data_ptr()}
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
    # With a proximal step of an entry behind it (runtime/common/pointwise.h).
    size = want.abs()
    real, imag = want.real, want.imag
    steps = [
        ({"then": 1, "by": 0.8}, want * (1 - 0.8 / size.clamp(min=0.8))),
        ({"then": 2, "by": 0.25}, 0.25 * want),
        ({"then": 3}, torch.complex(real.clamp(min=0), imag.clamp(min=0))),
        ({"then": 4, "by": 0.1}, torch.complex(real.clamp(min=0.1), 0 * imag)),
        (
            {"then": 5, "by": -0.5, "high": 0.7},
            torch.complex(real.clamp(-0.5, 0.7), imag.clamp(-0.5, 0.7)),
        ),
    ]
    for more, stepped in steps:
        x.copy_(kept)
        done, out = asked(x, **more)
        assert done == 1 and _rel(x, stepped) < 1e-6
        assert torch.equal(out, torch.full_like(x, 7))
    # Of another image or size, or added to an array: the product alone.
    for more in ({"p": b.data_ptr()}, {"entries": 3}):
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


def differences(shape):
    """Along the last three axes, with weights of their own, as the solver and as
    PyTorch have them."""
    grid = _native.Grid(rank=3)
    strides = torch.empty(shape, device="meta").stride()
    for k, times in enumerate((0.5, 2.0, 0.7)):
        axis = len(shape) - 3 + k
        grid.size[k], grid.stride[k] = shape[axis], strides[axis]
        grid.times[k], grid.scale[k] = times, times**0.5

    def curved(x):
        out = torch.zeros_like(x)
        for k in range(3):
            d = k - 3
            out += grid.times[k] * (2 * x - x.roll(1, d) - x.roll(-1, d))
        return out

    return grid, curved


def summed(product, given, A, forget, ask, other=False):
    """The kernel's answer with what is asked besides, and the sum: against its own
    without.  ``other``: with an array that is not the kernel's image."""
    x, y = cplx(*A.ishape, seed=1), torch.zeros(A.ishape, dtype=torch.complex64)
    assert product(*_memref(x), *given, *_memref(y)) == 0
    grid, curved = differences(A.ishape)
    p = cplx(*A.ishape, seed=3) if other else x
    for rho in (0.0, 0.4):
        parts, out = torch.zeros(7, dtype=torch.float64), torch.zeros_like(y)
        ends = _native.Ends(p.data_ptr(), parts.data_ptr(), 0.25, p.numel(), 7, 0)
        if rho:
            ends.rho, ends.grid = rho, ctypes.addressof(grid)
        ask(ctypes.byref(ends))
        assert product(*_memref(x), *given, *_memref(out)) == 0
        forget()
        want = y + 0.25 * p + rho * curved(p)
        assert ends.done == ends.knows == 1
        assert _rel(out, want) < 1e-6
        there = torch.vdot(p.flatten(), want.flatten()).real
        assert abs(float(parts.sum() - there)) < 1e-5 * abs(float(there))


@pytest.mark.parametrize("other", [False, True])
def test_the_sum_and_the_differences_are_in_the_last_store(case, other):
    A, lib, name, given = case
    how = lib.mrlang_lines_forget, lib.mrlang_lines_ends
    summed(getattr(lib, name), given, A, *how, other)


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
    ends = _native.Ends(p=x.data_ptr(), entries=x.numel(), b=y.data_ptr())
    lib.mrlang_lines_ends(ctypes.byref(ends))
    assert getattr(lib, name.__name__)(*_memref(x), *given, *_memref(y)) == 0
    assert ends.done == 0 and torch.equal(x, kept) and y.norm() > 0


@pytest.fixture(scope="module")
def solvers(tmp_path_factory):
    return card_on_host.library("solvers", tmp_path_factory.mktemp("solvers"))


class Solver:
    """The solvers' loops as a card runs them, with a case's kernel for the operator."""

    def __init__(self, case, solvers, monkeypatch):
        A, lib, name, given = case
        self.b, self.x0 = cplx(*A.ishape, seed=2), cplx(*A.ishape, seed=3)
        y = torch.zeros_like(self.b)
        assert getattr(lib, name)(*_memref(self.b), *given, *_memref(y)) == 0
        self.step, self.given = float(0.5 * self.b.norm() / y.norm()), given
        monkeypatch.setattr(_runtime, "symbol", lambda *_: name)
        monkeypatch.setattr(_runtime, "line_libraries", lambda: [lib])
        self.kernel = _runtime._line_kernel("", None, [lib])
        count = solvers.mrlang_cuda_solver_scalars()
        self.room = torch.empty(count, dtype=torch.float64)
        fn = solvers.mrlang_cuda_layer
        fn.restype, fn.argtypes = ctypes.c_int64, [ctypes.c_void_p] * 3
        card = types.SimpleNamespace(mrlang_cpu_layer=self.on_card(fn))
        monkeypatch.setattr(_native, "solver_library", lambda *_: card)
        monkeypatch.setattr(_native, "_program", self.program)
        self.asks = self.kernel.lines.ways[0].ends
        tell = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        self.silent, self.steps, asks = tell(lambda ends: None), [], tell(self.asks)

        def heard(ends):  # and which proximal step it is asked for
            self.steps.append(_native.Ends.from_address(ends).then)
            asks(ends)

        self.listens = tell(heard)

    def on_card(self, fn):
        return lambda f, _threads: fn(f, self.room.data_ptr(), None)

    def program(self, _normal, pool):
        self.pool, self.ends, b = pool, _native.Ends(), self.b
        words = [*_memref(b), *self.given, *_memref(b)]
        words = [w if isinstance(w, int) else w.value or 0 for w in words]
        packed = (ctypes.c_int64 * len(words))(*words)
        slot = len(words) - len(_memref(b))
        step = _native.Step(
            *(ctypes.addressof(self.kernel.lines), packed, (0.0,), 0, _native.LINES),
            *(len(words), slot, _native.INPUT, _native.OUTPUT, 0),
        )
        steps, host = (_native.Step * 1)(step), _native._HOST(lambda *_: 1)

        def struct():
            ends = ctypes.pointer(self.ends)
            return _native._Program(steps, pool.pointers(), host, None, 1, ends)

        return types.SimpleNamespace(struct=struct, keep=packed, native=True)

    def tells(self, yes: bool) -> None:
        """Whether the kernel hears what the solver asks for."""
        way = self.kernel.lines.ways[0]
        told = self.listens if yes else self.silent
        way.ends = ctypes.cast(told, ctypes.c_void_p).value


@pytest.fixture
def solver(case, solvers, monkeypatch):
    if _runtime.solver_library("cpu") is None:
        pytest.skip("the solvers are not built")
    return Solver(case, solvers, monkeypatch)


PRIORS = {
    "size": lambda: mr.priors.L1(1.0),
    "energy": lambda: mr.priors.L2(2.0),
    "signs": lambda: mr.priors.NonNegative(),
    "real": lambda: mr.priors.RealAbove(0.1),
    "box": lambda: mr.priors.Box(-0.3, 0.4),
}


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("tol", [0.0, 1e-9], ids=["", "looks at the residual"])
def test_a_whole_solve(solver, tol, prior):
    """With the steps in the kernel, and with the pass behind it: the same images."""

    def solve():
        steps, pqr = [(solver.step, 0.01 * solver.step)] * 3, (1.0, 1.0, 4.0)
        given = solver.b, PRIORS[prior](), solver.x0
        x, _ = _loops.fista(None, *given, steps, tol, 2, pqr, None)
        return x.clone(), solver.pool.buffers[_loops.G]

    room = torch.Tensor.new_empty
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "new_empty", lambda *a: room(*a).fill_(7))
        solver.tells(False)
        want, answers = solve()
        assert not answers.eq(7).all()
        solver.tells(True)
        got, answers = solve()
    assert bool(answers.eq(7).all()) is (tol == 0)  # no answer was written
    kinds = [1 + list(PRIORS).index(prior)] * 3
    assert solver.steps == kinds if tol == 0 else set(solver.steps) <= {*kinds}
    assert _rel(got, want) < 1e-6 and _rel(got, solver.x0) > 1e-2


def test_total_variation(solver):
    """Its term of the linear system and the solver's sum in the kernel."""
    prior = mr.priors.TotalVariation((-3, -2, -1), 0.05)
    G = prior.transform(tuple(solver.b.shape))

    def solve():
        inner = {"tol": 0.0, "iters": 3}
        balance = _solvers._Balance(0.0, 0.0, False, False, False, 3.0, 20.0)
        given = solver.b, [prior], [G], [0.4 / solver.step], 2, inner, None
        return _splits.admm(None, *given, 1.0, balance, False, None, image_only=True)[0]

    solver.tells(False)
    want = solve()
    assert solver.ends.done == 0
    solver.tells(True)
    got = solve()
    assert solver.ends.done == solver.ends.knows == 1
    assert _rel(got, want) < 2e-6 and got.norm() > 0
