"""Rearrangements inside complete CPU solves, including the transposed moves."""

import ctypes
import itertools

import mrlang as mr
import pytest
import torch
from mrlang import _call, _native


def built(dtype):
    lib = _native.solver_library("cpu", dtype == torch.complex128)
    if lib is None:
        pytest.skip("needs CPU solver module")
    assert hasattr(lib, "mrlang_cpu_solver_copy")


def forbid_callbacks(monkeypatch):
    def fail(*args):
        pytest.fail("the solve called Python to move an image")

    for cls in (mr.Permute, mr.Extract, mr.Roll):
        monkeypatch.setattr(cls, "_apply_native", fail)


@pytest.mark.parametrize("method", ["cg", "admm"])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("shift", [-11, 3])
def test_sampled_window(method, axis, shift, monkeypatch):
    built(torch.complex64)
    shape = (5, 7, 9)
    p = mr.Permute(shape, (-1, 0, 1))
    e = mr.Extract((1, 2, 1), (7, 2, 5), p.oshape)
    a = e @ mr.Roll(p.oshape, shift, axis) @ p
    rng = torch.Generator().manual_seed(15122)
    y = torch.randn(*shape, 2, dtype=torch.complex64, generator=rng)[..., 1]
    expected = y.permute(-1, 0, 1).roll(shift, axis).clone()
    expected[1:8, 2:4, 1:6] *= 0.5
    expected = expected.roll(-shift, axis).permute(1, 2, 0)
    normal = mr.Identity(shape) + a.H @ a
    assert "stays in C++" in mr.solver_plan(normal, None, y)
    forbid_callbacks(monkeypatch)
    if method == "cg":
        x = mr.cg(normal, y, iters=12, check=1, tol=1e-6)
    else:
        x = mr.admm(normal, y, mr.priors.L1(0.0), iters=16, rho=0.25, cg_iters=4)
    torch.testing.assert_close(x, expected, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("mode", ["wrap", "constant"])
@pytest.mark.parametrize("shift", [-2, 1])
def test_cg_mixed_layout(dtype, mode, shift, monkeypatch):
    built(dtype)
    shape = (3, 5, 7)
    p = mr.Permute(shape, (1, 2, 0))
    r = mr.Roll(p.oshape, shift, 1, mode)
    part = p.H @ r @ p
    normal = mr.Identity(shape) + 0.2 * (part + part.H)
    rng = torch.Generator().manual_seed(15123)
    b = torch.randn(shape, dtype=dtype, generator=rng)
    start = b.flip(-1)
    assert "stays in C++" in mr.solver_plan(normal, None, b)
    # Independent row matrices, one per line of the last image axis.
    m = torch.eye(7, dtype=torch.complex128).roll(shift, 0)
    if mode == "constant":
        if shift > 0:
            m[:shift] = 0
        else:
            m[shift:] = 0
    k = torch.eye(7) + 0.2 * (m + m.mH)
    expected = torch.linalg.solve(k, b.cdouble().flatten(0, 1).T).T.reshape(shape)
    forbid_callbacks(monkeypatch)
    x = mr.cg(normal, b, x0=start, iters=20, check=1, tol=1e-7)
    torch.testing.assert_close(x, expected.to(dtype), rtol=2e-6, atol=1e-6)


def test_fallback(monkeypatch):
    shape = (2, 3, 4, 5, 6)
    b = torch.ones(shape, dtype=torch.complex64)
    for op in (mr.Roll(shape, 1, mode="reflect"), mr.Permute(shape, (4, 3, 2, 1, 0))):
        assert not _native.Program(op, _native.Pool([b])).native
    monkeypatch.setattr(_native, "solver_library", lambda *a: None)
    assert not _native.Program(mr.Roll(shape, 1), _native.Pool([b])).native


def test_stale_copy_modules(monkeypatch):
    if _call.extension() is None:
        pytest.skip("needs native call module")
    shape = (2, 3, 5)
    b = torch.ones(shape, dtype=torch.complex64)
    monkeypatch.setattr(_native, "solver_library", lambda *a: object())
    for delta, name in [(1, "copy"), (-5, "clear")]:
        with pytest.raises(
            RuntimeError, match=f"rebuild solver modules for solver_{name}"
        ):
            _native.Program(mr.Roll(shape, delta, -1, "constant"), _native.Pool([b]))
    monkeypatch.setattr(_call, "extension", lambda: object())
    with pytest.raises(RuntimeError, match="rebuild the call extension"):
        _native._copy_of(mr.Roll(shape, 1))


def test_collapsed_axes_and_offsets(monkeypatch):
    built(torch.complex64)
    shape = (2, 1, 3, 5, 2, 4)
    turn = mr.Permute(shape, (3, 4, 5, 0, 1, 2))
    shifted = turn.H @ mr.Roll(turn.oshape, 1, 0) @ turn
    normal = mr.Identity(shape) + 0.1 * (shifted + shifted.H)
    stacked = mr.block_diag([mr.Identity(shape), normal])
    rng = torch.Generator().manual_seed(15125)
    b = torch.randn(stacked.ishape, dtype=torch.complex64, generator=rng)
    assert "stays in C++" in mr.solver_plan(stacked, None, b)
    forbid_callbacks(monkeypatch)
    x = mr.cg(stacked, b, iters=12, check=1, tol=1e-6)
    torch.testing.assert_close(x[:2], b[:2])
    residual = x[2:] + 0.1 * (x[2:].roll(1, 3) + x[2:].roll(-1, 3))
    torch.testing.assert_close(residual, b[2:])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_move_descriptors(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA execution requires a device")
    lib = _native.solver_library(device, dtype == torch.complex128)
    if lib is None or _call.extension() is None:
        pytest.skip("needs call and solver modules")
    rng = torch.Generator().manual_seed(15197)

    def verify(op):
        q = _native._copy_of(op)
        assert q is not None
        x = torch.randn(op.ishape, dtype=dtype, generator=rng).to(device)
        if not q.shape[0]:
            # Multiplication by zero would propagate a dropped sample's NaN.
            x.fill_(float("nan"))
        expected = op._apply_native(x)
        assert q.threads == torch.get_num_threads()
        assert q.clear in (0, expected.numel())
        storage = x.new_full((expected.numel() + 2,), complex(53, 17))
        y = storage[1:-1].view(op.oshape)
        name = "copy" if q.shape[0] else "clear"
        address = getattr(lib, f"mrlang_{device}_solver_{name}")
        args = [x.data_ptr(), 0, y.data_ptr(), 0, ctypes.addressof(q)]
        if device == "cuda":
            args.append(torch.cuda.current_stream().cuda_stream)
        call = ctypes.CFUNCTYPE(ctypes.c_int64, *([ctypes.c_void_p] * len(args)))
        assert call(ctypes.cast(address, ctypes.c_void_p).value)(*args) == 0
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        assert storage[0] == storage[-1] == complex(53, 17)

    for shape in [(1,), (2, 1, 5), (3, 5, 2, 7), (2, 1, 3, 4, 1, 5)]:
        for i in range(len(shape)):
            n = shape[i]
            for delta in (-n, n, 0, 1 - n, n - 1):
                op = mr.Roll(shape, delta, i, "constant")
                verify(op)
                verify(op.H)
            op = mr.Roll(shape, -3 * n - 1, i)
            verify(op)
            verify(op.H)
        for _ in range(6):
            width = tuple(
                int(torch.randint(1, n + 1, (), generator=rng)) for n in shape
            )
            start = tuple(
                int(torch.randint(n + 1 - w, (), generator=rng))
                for n, w in zip(shape, width, strict=True)
            )
            op = mr.Extract(start, width, shape)
            verify(op)
            verify(op.H)
    for order in itertools.permutations(range(4)):
        op = mr.Permute((2, 5, 3, 7), order)
        verify(op)
        verify(op.H)


def test_descriptor_bounds():
    if _call.extension() is None:
        pytest.skip("needs native call module")
    plan = _call.extension().solver_copy
    full = (2, 3, 7)
    high = (1 << 63) - 1
    for shape in [(0,), (-3,), (high,), (1 << 32, 1 << 32)]:
        assert plan("wrap", shape, shape, (0, 1), False, 1) is None
    for spec in [
        ("permute", full, full, (0, 1), False),
        ("permute", full, full, (0, 2, 1), False),
        ("permute", full, (2, 2, 7), (0, 0, 2), False),
        ("permute", full, full, (0, -1, 2), False),
        ("permute", full, full, (0, 1, 3), False),
        ("extract", full, (1, 1, 1), (high, 0, 0), False),
        ("extract", full, (1, 1, 1), (-1, 0, 0), False),
        ("extract", (1, 1, 1), full, (2, 0, 0), True),
        ("extract", full, (1, 1), (0, 0), False),
        ("wrap", full, full, (3, 1), False),
        ("wrap", full, (7, 3, 2), (0, 1), False),
        ("constant", full, full, (0, -1 - high), True),
        ("reflect", full, full, (0, 1), False),
    ]:
        assert plan(*spec, 1) is None
    for threads in [0, -1, 1 << 31]:
        assert plan("wrap", full, full, (0, 1), False, threads) is None
    raw = plan("wrap", full, full, (1, -1 - high), True, 1)
    assert tuple(_native._Copy.from_buffer_copy(raw).shift) == (0, 0, (1 << 63) % 3, 0)
    inverse = mr.Roll(full, -(1 << 63), 1).H
    assert tuple(_native._copy_of(inverse).shift) == (0, 0, (1 << 63) % 3, 0)
    assert _native._copy_of(mr.Permute((2, 3, 5, 7, 9), (4, 3, 2, 1, 0))) is None


def test_clear_inside_solver(monkeypatch):
    built(torch.complex64)
    shape = (3, 5, 7)
    op = mr.Roll(shape, -5, 1, "constant")
    normal = mr.Identity(shape) + op.H @ op
    x = torch.randn(shape, dtype=torch.complex64)
    assert "stays in C++" in mr.solver_plan(normal, None, x)
    forbid_callbacks(monkeypatch)
    torch.testing.assert_close(mr.cg(normal, x, iters=2), x)
