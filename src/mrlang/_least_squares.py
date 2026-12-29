"""Opt-in matrix-free least squares for fixed MRI encodings on CPU."""

from __future__ import annotations

import ctypes
import math
from typing import NamedTuple

import torch

from . import _native, _shifted, _stream
from ._autograd import live, tracked
from ._linop import FFT, LinearOperator, _Adjoint, as_given
from ._nufft import NUFFT
from ._runtime import solver_library


class LeastSquaresResult(NamedTuple):
    x: torch.Tensor
    method: str
    reason: str
    iterations: int
    converged: bool
    residual: float
    normal_residual: float
    initial_normal_residual: float
    forward_calls: int
    adjoint_calls: int
    state_bytes: int


class _DataSolution(torch.autograd.Function):
    """Derivative of the unique damped minimizer for a fixed encoding."""

    @staticmethod
    def forward(ctx, b, x, a, options, *weights):
        ctx.a, ctx.options = a, options
        ctx.save_for_backward(*weights)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        # Unpack before the solve to check saved weight versions.
        weights = ctx.saved_tensors
        # A (Aᴴ A + d² I)⁻¹ = (A Aᴴ + d² I)⁻¹ A.
        grad = least_squares(ctx.a.H, g, **ctx.options).x
        return (grad, None, None, None, *(None for _ in weights))

    @staticmethod
    def jvp(ctx, db, *_):
        return least_squares(ctx.a, db, **ctx.options).x


def _validate(a, b, implicit):
    if not isinstance(a, LinearOperator) or not isinstance(b, torch.Tensor):
        raise TypeError("expected an encoding and a data tensor")
    if (
        b.device.type != "cpu"
        or b.dtype != torch.complex64
        or b.layout != torch.strided
        or b.shape != a.oshape
        or not b.numel()
        or not math.prod(a.ishape)
    ):
        raise ValueError("need complex64 CPU data of the encoding output shape")
    if not isinstance(implicit, bool):
        raise TypeError("implicit must be a bool")
    if torch._C._are_functorch_transforms_active():
        raise ValueError("least squares does not support torch.func transforms")
    if live(a) or (tracked(b) and not implicit):
        raise ValueError("least squares currently requires fixed operators and data")
    weights = []
    for factor in a._factors():
        op = factor.op if type(factor) is _Adjoint else factor
        if type(op) is FFT:
            continue
        if type(op) is NUFFT and tracked(op.traj):
            raise ValueError("need fixed trajectories")
        if implicit and type(op) is NUFFT:
            raise ValueError(
                "implicit least squares needs a Cartesian or local encoding"
            )
        _shifted._structure(op)
        if implicit:
            weights.append(as_given(op))
    return weights


def least_squares(
    a,
    b,
    *,
    method,
    damp=0.0,
    tol=1e-5,
    iters=100,
    check=5,
    max_state_bytes=None,
    implicit=False,
):
    """Minimize ||A x - b||² + damp² ||x||² from zero, on complex64 CPU data.

    Pass method="lsqr", "lsmr" or "auto". Auto prefers LSMR for the normal
    residual stopping test, or LSQR to save one image under max_state_bytes.
    This cap counts solver vectors including x, excluding b and operator work.
    For weighted least squares supply W @ A and W(b) with W the square root
    weight. The returned residual is ||A x - b||. Convergence requires
    ||A.H(A x - b) + damp² x|| <= tol ||A.H b||. Inspect result.converged
    before using a truncated solve. With implicit=True and positive damping,
    differentiate the converged solution in the data for fixed Cartesian
    or local operators. Each solve must converge, including in backward.
    The method and state limit apply to each derivative solve too.
    """
    weights = _validate(a, b, implicit)
    if method not in ("auto", "lsqr", "lsmr"):
        raise ValueError("expected auto, lsqr or lsmr")
    if type(damp) not in (int, float) or not (
        damp == 0
        or math.sqrt(torch.finfo(torch.float32).tiny)
        <= damp
        <= math.sqrt(torch.finfo(torch.float32).max)
    ):
        raise ValueError("need nonnegative damping with representable square")
    if implicit and not damp:
        raise ValueError("implicit derivatives require positive damping")
    if type(tol) not in (int, float) or not 0 < tol < 1:
        raise ValueError("need a tolerance between zero and one")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or not 0 < x < 2**63 - 1
        for x in (iters, check)
    ):
        raise ValueError("need positive iteration and check counts")
    if max_state_bytes is not None and (
        not isinstance(max_state_bytes, int)
        or isinstance(max_state_bytes, bool)
        or max_state_bytes < 0
    ):
        raise ValueError("need a nonnegative integer state budget")
    n, m = math.prod(a.ishape), b.numel()
    image = n * b.element_size()
    size = 4 * image + 2 * m * b.element_size()
    reason = "explicit method"
    if method == "auto":
        if max_state_bytes is not None and size + image > max_state_bytes:
            method, reason = "lsqr", "LSQR saves one image under the state budget"
        else:
            method, reason = "lsmr", "LSMR targets the normal residual"
    size += image * (method == "lsmr")
    if max_state_bytes is not None and size > max_state_bytes:
        raise MemoryError(f"{method} needs {size} bytes of solver state")
    x, steps, stats = _run(a, b, method, size, n, m, iters, check, damp, tol)
    residual, normal, initial, fc, hc = stats
    if implicit:
        if normal > tol * initial:
            raise RuntimeError("implicit least-squares solve did not converge")
        if tracked(b):
            options = dict(
                method=method,
                damp=damp,
                tol=tol,
                iters=iters,
                check=check,
                max_state_bytes=max_state_bytes,
                implicit=True,
            )
            x = _DataSolution.apply(b, x, a, options, *weights)
    return LeastSquaresResult(
        x,
        method,
        reason,
        steps,
        normal <= tol * initial,
        residual,
        normal,
        initial,
        int(fc),
        int(hc),
        size,
    )


def _run(a, b, method, size, n, m, iters, check, damp, tol):
    """Release the program pool before a forward derivative starts."""
    lib = solver_library("cpu")
    fn = getattr(lib, "mrlang_cpu_least_squares", None)
    if fn is None:
        raise RuntimeError("rebuild the CPU solver library for least squares")
    ptr, i64, f64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    fn.argtypes = [ptr, ptr, i64, i64, i64, i64, f64, f64, i32, ptr, i32]
    fn.restype = i64
    with torch.no_grad(), _stream.reserve(b, size / (m * b.element_size())):
        b = b.detach().resolve_conj().resolve_neg().contiguous()
        x = b.new_zeros(a.ishape)
        hb = torch.zeros_like(x) if method == "lsmr" else b.new_empty(0)
        pool = _native.Pool(
            [
                x,
                b,
                torch.empty_like(x),
                hb,
                torch.empty_like(b),
                torch.empty_like(b),
                torch.empty_like(x),
                torch.empty_like(x),
            ]
        )
        forward, adjoint = _native.Program(a, pool), _native.Program(a.H, pool)
        f, h = forward.struct(), adjoint.struct()
        stats = (f64 * 5)()
        steps = pool.finish(
            fn(
                ctypes.byref(f),
                ctypes.byref(h),
                n,
                m,
                iters,
                check,
                damp,
                tol,
                method == "lsmr",
                stats,
                torch.get_num_threads(),
            )
        )
        return x, steps, stats


def lsqr(a, b, **options):
    """Matrix-free LSQR. See least_squares for damping and stopping."""
    return least_squares(a, b, method="lsqr", **options)


def lsmr(a, b, **options):
    """Matrix-free LSMR. See least_squares for damping and stopping."""
    return least_squares(a, b, method="lsmr", **options)
