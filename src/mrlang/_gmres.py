"""Explicit restarted GMRES for fixed complex CPU operators."""

import ctypes
import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import torch

from . import _field_split, _least_squares, _mix_solve, _native, _stream
from ._autograd import live, tracked
from ._linop import (
    FFT,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Sampling,
    _Adjoint,
    _once,
    as_given,
)
from ._runtime import solver_library


class GMRESResult(NamedTuple):
    x: torch.Tensor
    status: str
    converged: bool
    breakdown: bool
    iterations: int
    restart: int
    restarts: int
    residual: float
    initial_residual: float
    forward_calls: int
    state_bytes: int


def _orthogonalize(q, v):
    """Two passes of classical Gram-Schmidt. Basis vectors are rows."""
    # Conjugate the short result instead of materializing a conjugate basis.
    h = (q @ v.conj()).conj()
    v.sub_(h @ q)
    correction = (q @ v.conj()).conj()
    v.sub_(correction @ q)
    return h + correction


def _project(h, steps, beta):
    # SVD handles rank loss in the small Hessenberg least-squares problem.
    rhs = h.new_zeros(steps + 1)
    rhs[0] = beta
    return torch.linalg.lstsq(h[: steps + 1, :steps], rhs, driver="gelsd").solution


def _cycle(a, x, r, beta, q, h, count):
    q[0].copy_(r / beta)
    h.zero_()
    for j in range(count):
        v = a(q[j].cfloat().view_as(x)).flatten().cdouble()
        scale = float(v.norm())
        if not math.isfinite(scale):
            raise FloatingPointError("GMRES encountered a nonfinite product")
        h[: j + 1, j] = _orthogonalize(q[: j + 1], v)
        tail = float(v.norm())
        h[j + 1, j] = tail
        breakdown = tail <= 32 * torch.finfo(torch.float64).eps * scale
        if breakdown or j + 1 == count:
            break
        q[j + 1].copy_(v / tail)
    steps = j + 1
    y = _project(h, steps, beta)
    x.copy_((x.flatten().cdouble() + y @ q[:steps]).view_as(x))
    return steps, breakdown


def _python(a, b, restart, width, iters, tol, state):
    x = torch.zeros_like(b, memory_format=torch.contiguous_format)
    r = b.flatten().cdouble()
    initial = residual = float(r.norm())
    if not math.isfinite(initial):
        raise ValueError("GMRES requires finite data")
    iterations = cycles = 0
    breakdown = False
    if initial:
        q = r.new_empty((width, b.numel()))
        h = r.new_empty((width + 1, width))
        while iterations < iters:
            steps, breakdown = _cycle(
                a, x, r, residual, q, h, min(width, iters - iterations)
            )
            iterations += steps
            cycles += 1
            r = b.flatten().cdouble() - a(x).flatten().cdouble()
            residual = float(r.norm())
            if not math.isfinite(residual):
                raise FloatingPointError("GMRES encountered a nonfinite residual")
            if residual <= tol * initial or breakdown:
                break
    return _result(
        x, restart, tol, state, iterations, cycles, breakdown, residual, initial
    )


def _result(x, restart, tol, state, iterations, cycles, breakdown, residual, initial):
    converged = residual <= tol * initial
    status = "breakdown" if breakdown else "iteration_limit"
    return GMRESResult(
        x,
        "converged" if converged else status,
        converged,
        breakdown,
        iterations,
        restart,
        max(0, cycles - 1),
        residual,
        initial,
        iterations + cycles,
        state,
    )


class _Stats(ctypes.Structure):
    _fields_ = [
        ("initial", ctypes.c_double),
        ("residual", ctypes.c_double),
        ("cycles", ctypes.c_int64),
        ("breakdown", ctypes.c_int64),
    ]


_PROJECT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int64, ctypes.c_double)


def _run(a, b, restart, width, iters, tol, state):
    fn = getattr(solver_library("cpu"), "mrlang_cpu_gmres", None)
    if fn is None or not b.count_nonzero():
        # Older CPU modules can still execute the operator. A zero load
        # requires neither an operator plan nor an Arnoldi basis.
        return _python(a, b, restart, width, iters, tol, state)
    ptr, i64, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
    fn.argtypes = [ptr, i64, i64, i64, f64, ptr, ptr, ptr, _PROJECT, ptr, ctypes.c_int]
    fn.restype = i64

    b = b.detach().resolve_conj().resolve_neg().contiguous()
    x = torch.zeros_like(b)
    pool = _native.Pool([x, b, torch.empty_like(x), torch.empty_like(x)])
    forward = _native.Program(a, pool)
    program = forward.struct()
    basis = b.new_empty((width + 1, b.numel()), dtype=torch.complex128)
    h = basis.new_empty((width + 1, width))
    coeff = basis.new_empty(width)

    @_PROJECT
    def project(steps, beta):
        return pool.guard(lambda: coeff[:steps].copy_(_project(h, steps, beta)))

    stats = _Stats()
    code = fn(
        ctypes.byref(program),
        b.numel(),
        width,
        iters,
        tol,
        basis.data_ptr(),
        h.data_ptr(),
        coeff.data_ptr(),
        project,
        ctypes.byref(stats),
        torch.get_num_threads(),
    )
    if code == -2:
        raise ValueError("GMRES requires finite data")
    if code == -3:
        raise FloatingPointError("GMRES encountered a nonfinite product")
    if code == -4:
        raise FloatingPointError("GMRES encountered a nonfinite residual")
    iterations = pool.finish(code)
    return _result(
        x,
        restart,
        tol,
        state,
        iterations,
        stats.cycles,
        bool(stats.breakdown),
        stats.residual,
        stats.initial,
    )


def _implicit_plan(a):
    """Factor tests suffice for these compositions, in either orientation."""
    for factor in a._factors():
        op = factor.op if isinstance(factor, _Adjoint) else factor
        if type(op) is FFT:
            continue
        if op.ishape != op.oshape or not isinstance(op, Mix | Multiply):
            raise ValueError("implicit GMRES needs square FFT, diagonal or Mix factors")
        w = as_given(op)
        if isinstance(op, Mix):
            # One panel must fit. Cover the gather, widened input, small
            # matrix copies, singular values and tile coordinates.
            k = w.shape[0]
            panel = 64 * (k * k + k + w.ndim)
            compact, _ = _mix_solve.matrix_layout(w)
            yield compact.movedim((0, 1), (-2, -1)).unsqueeze(-3), panel
        else:
            yield _once(w), 0


def _check_factors(plan, state):
    eps = torch.finfo(torch.float32).eps
    for w, panel in plan:
        if not panel:
            if not torch.isfinite(w).all() or (w == 0).any():
                raise ValueError("implicit GMRES needs finite nonzero diagonals")
            continue
        for ix in _field_split._tiles(w.shape[:-2], min(1024, state // panel)):
            block = w[ix].cdouble()
            if not torch.isfinite(block).all():
                raise ValueError("implicit GMRES needs finite Mix weights")
            sigma = torch.linalg.svdvals(block)
            if not (sigma[:, -1] > w.size(-1) * eps * sigma[:, 0]).all():
                raise ValueError(
                    "implicit GMRES needs numerically full-rank Mix blocks"
                )
            del block, sigma


class _System(NamedTuple):
    bindings: list[tuple[LinearOperator, tuple]]
    fixed: LinearOperator
    apply: Callable
    solve: Callable
    active: tuple[int, ...]


class _ParameterSolution(torch.autograd.Function):
    """Implicit derivative of either A x = b or its adjoint equation."""

    @staticmethod
    def forward(ctx, system, reverse, primal, rhs, *weights):
        ctx.system, ctx.reverse = system, reverse
        if primal is None:
            for op, saved in system.bindings:
                _least_squares._check_bindings(op, saved)
            op = system.fixed.H if reverse else system.fixed
            x = system.solve(op, rhs.detach()).x
        else:
            x = primal.view_as(primal)
        # Keep the returned solution attached, including when taking a
        # derivative of the adjoint solution inside a higher derivative.
        ctx.save_for_forward(x, *weights)
        ctx.save_for_backward(x, *weights)
        return x

    @staticmethod
    def _partial(ctx, x, weights):
        # x is held constant only for this partial. Each occurrence of a
        # shared parameter is an input and autograd sums its contributions.
        active = ctx.system.active

        def residual(*values):
            inputs = list(weights)
            for i, value in zip(active, values, strict=True):
                inputs[i] = value
            return -ctx.system.apply(x, inputs, ctx.reverse)

        return torch.func.vjp(residual, *(weights[i] for i in active))[1]

    @staticmethod
    def backward(ctx, g):
        x, *weights = ctx.saved_tensors
        dual = _ParameterSolution.apply(ctx.system, not ctx.reverse, None, g, *weights)
        pull = _ParameterSolution._partial(ctx, x, weights)
        gradients = [None] * len(weights)
        for i, gradient in zip(ctx.system.active, pull(dual), strict=True):
            gradients[i] = gradient
        return None, None, None, dual, *gradients

    @staticmethod
    def jvp(ctx, _system, _reverse, _primal, db, *dw):
        x, *weights = ctx.saved_tensors
        pull = _ParameterSolution._partial(ctx, x, weights)
        # A forward-AD level is already active. Transpose the linear
        # weight pullback to obtain -dA x (or -dA.H x on a reverse solve).
        _, push = torch.func.vjp(pull, torch.zeros_like(x))
        (correction,) = push(tuple(dw[i] for i in ctx.system.active))
        return _ParameterSolution.apply(
            ctx.system, ctx.reverse, None, db + correction, *weights
        )


def _trainable(a):
    # Recover occurrences before numerical simplification. Rebind the
    # native operator from the very sources used in its residual partials.
    from . import _encoding_solve

    for factor in _encoding_solve._factors(a):
        op = factor.op if type(factor) is _Adjoint else factor
        if op.ishape != op.oshape or type(op) not in (FFT, Mix, Diagonal, Sampling):
            raise ValueError(
                "trainable GMRES needs square FFT, diagonal or Mix factors"
            )
        if type(op) is Sampling and live(op):
            raise ValueError("use Diagonal for continuous trainable gains")
    return _encoding_solve._encoding(a)


def gmres(
    a,
    b,
    *,
    restart: int,
    iters: int,
    tol: float = 1e-5,
    max_state_bytes=None,
    implicit: bool = False,
):
    """Solve a(x) = b from zero by explicit unpreconditioned restarted GMRES.

    Supply a square CPU operator and complex64 data. By default both
    must be fixed. No Hermitian or definiteness assumption.
    This checks the equation only, without selecting a gauge or minimizing
    the solution norm. Changing operators are unsupported.

    With implicit=True differentiate the unique converged solution in b
    and full-precision Diagonal gains or dense Mix weights. Products may
    contain unitary FFTs, finite nonzero diagonals and numerically
    full-rank square Mix blocks. Each primal, tangent and
    adjoint solve must converge with the same settings. This does not
    differentiate a finite iteration trace. The default rejects derivatives.

    Choose 1 <= restart <= 128 and a total Arnoldi step cap iters.
    Check ||a(x) - b|| <= tol ||b|| at each cycle end, the final step
    and breakdown. Inspect .converged before using .x. The breakdown flag
    also records successful termination on an invariant subspace.

    The basis and small least-squares problem use complex128, the
    operator and returned iterate complex64. max_state_bytes bounds the
    modeled solver arrays, excluding inputs, operator and library scratch.
    The operator shares the enclosing memory budget with solver state.
    The CPU loop binds one forward program per solve. Older CPU libraries
    without native GMRES retain the PyTorch loop with the same checks.
    """
    _least_squares._settings(0, tol, iters, 1, max_state_bytes, False, False)
    if (
        not isinstance(restart, int)
        or isinstance(restart, bool)
        or not 1 <= restart <= 128
    ):
        raise ValueError("GMRES restart must be an integer in [1, 128]")
    trainable = implicit is True and isinstance(a, LinearOperator) and live(a)
    if trainable:
        bindings, a, apply, weights = _trainable(a)
        _least_squares._validate(a, b, implicit)
    else:
        weights = _least_squares._validate(a, b, implicit)
    if a.ishape != a.oshape:
        raise ValueError("GMRES requires a square operator on the same space")
    width = min(restart, iters, b.numel())
    # Row basis, wide work vectors and four small projected arrays.
    state = 16 * ((width + 12) * b.numel() + 4 * (width + 1) ** 2)
    plan = tuple(_implicit_plan(a)) if implicit else ()
    # Rank checks finish before Arnoldi starts. Both solve directions
    # have the same shape. Never keep a basis for a derivative.
    state = max(state, max((size for _, size in plan), default=0))
    if (
        max_state_bytes is not None and state > max_state_bytes
    ) or state > _stream.budget(b.device):
        raise MemoryError(f"GMRES needs {state} bytes of solver state")
    with (
        torch.no_grad(),
        _stream.memory(device="cpu"),
        _stream.reserve(b.new_empty(1), state // b.element_size()),
    ):
        _check_factors(plan, state)
        result = _run(a, b.detach(), restart, width, iters, tol, state)
    if not implicit:
        return result
    if not result.converged:
        raise RuntimeError(
            f"implicit GMRES did not converge ({result.status}, "
            f"residual {result.residual:g})"
        )
    if trainable or tracked(b):
        solve = partial(
            gmres,
            restart=restart,
            iters=iters,
            tol=tol,
            max_state_bytes=max_state_bytes,
            implicit=True,
        )
        if trainable:
            active = tuple(i for i, w in enumerate(weights) if tracked(w))
            system = _System(bindings, a, apply, solve, active)
            x = _ParameterSolution.apply(system, False, result.x, b, *weights)
        else:
            x = _least_squares._DataSolution.apply(b, result.x, a, solve, *weights)
        result = result._replace(x=x)
    return result
