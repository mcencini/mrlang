"""Rearrangements inside complete CPU solves, including the transposed moves."""

import pytest
import torch

import mrlang as mr
from mrlang import _native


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
    monkeypatch.setattr(_native, "solver_library", lambda *a: object())
    assert not _native.Program(mr.Roll(shape, 1), _native.Pool([b])).native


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
