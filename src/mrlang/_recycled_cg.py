"""One-call least-squares projection onto a bounded space of previous solutions."""

import math

import torch

from . import _least_squares as ls
from . import _stream
from ._precision_solve import Decision, Recycling
from ._tune_least_squares import _versions


def _norm(x):
    value = float(torch.linalg.vector_norm(x, dtype=torch.complex128))
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite recycled CG norm")
    return value


def _dot(x, y):
    return torch.vdot(x.reshape(-1), y.reshape(-1))


def _extend(basis, limit, x, ax, shift):
    # Store (v, A v). Inner products use [A; d I] so a projection of
    # [b; 0] minimizes the original damped objective over this space.
    v, u = x.cdouble(), ax.cdouble()
    original = math.hypot(_norm(u), math.sqrt(shift) * _norm(v))
    for _ in range(2):
        for q, aq in basis:
            alpha = _dot(aq, u) + shift * _dot(q, v)
            v.sub_(alpha * q)
            u.sub_(alpha * aq)
    length = math.hypot(_norm(u), math.sqrt(shift) * _norm(v))
    if length <= 32 * torch.finfo(torch.float32).eps * original:
        return "dependent"
    full = len(basis) == limit
    if full:
        basis.pop(0)
    basis.append((v.div_(length), u.div_(length)))
    return "evicted oldest" if full else "added"


def _project(basis, b, rhs):
    result = torch.zeros_like(rhs, dtype=torch.complex128)
    data = b.cdouble()
    for q, aq in basis:
        result.add_(_dot(aq, data) * q)
    return result.cfloat()


def _residual(a, x, b, shift):
    ax = a(x)
    residual = ax - b
    g = torch.add(a.H(residual), x, alpha=shift)
    return ax, _norm(residual), g.neg_().contiguous()


def _one(a, b, shift, accuracy, iters, check, basis, limit, state, last):
    rhs = a.H(b).contiguous()
    initial = _norm(rhs)
    rank = len(basis)
    steps = calls = 0
    x = None
    if rank and initial:
        x = _project(basis, b, rhs)
        ax, residual, rhs = _residual(a, x, b, shift)
        calls += 1
    remaining = _norm(rhs)
    correct = remaining > accuracy * initial
    if correct:
        # The native zero-start correction solves H delta = A.H b - H x.
        # Its relative target must refer to the current right-hand side.
        tol = min(0.5, accuracy * initial / remaining)
        delta, steps = ls._cg(a, rhs, shift, tol, iters, check)
        x = delta if x is None else x.add_(delta)
    if not calls or correct:
        if x is None:
            x = torch.zeros_like(rhs)
        ax, residual, rhs = _residual(a, x, b, shift)
        calls += 1
    normal = _norm(rhs)
    if normal > accuracy * initial:
        raise FloatingPointError(
            f"original normal residual {normal:g} exceeds {accuracy * initial:g} "
            f"after {steps} steps"
        )
    action = "released" if last else _extend(basis, limit, x, ax, shift)
    result = ls.LeastSquaresResult(
        x,
        "recycled_cg",
        "fixed damped normal with projected start",
        steps,
        True,
        residual,
        normal,
        initial,
        steps + calls,
        steps + calls + 1,
        state,
    )
    return Decision(
        result,
        None,
        0,
        (),
        peak_planned_bytes=state,
        recycling=Recycling(limit, rank, action, remaining),
    )


def solve(problem, limit, accuracy, iters, check):
    a, data, damp = problem.encoding, problem.data, problem.damp
    n = math.prod(a.ishape)
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= min(n, 32, len(data) - 1)
    ):
        raise ValueError(
            "recycle must be in [1, min(32, image size, acquisitions - 1)]"
        )
    image, sample = n * data.element_size(), data[0].nbytes
    # Returned images, a complex128 pair per direction, and a conservative
    # envelope for correction, projection, orthogonalization and readback.
    state = len(data) * image + (2 * limit + 10) * (image + sample)
    if state > _stream.budget(data.device):
        raise MemoryError(f"recycled CG needs {state} bytes of solver state")
    bindings, versions = ls._bindings(a), _versions(a)
    if versions is None:
        raise ValueError("recycled CG needs versioned encoding weights")
    basis, results = [], []
    with _stream.reserve(data.new_empty(1), state // data.element_size()):
        for i, b in enumerate(data):
            try:
                decision = _one(
                    a,
                    b,
                    damp**2,
                    accuracy,
                    iters,
                    check,
                    basis,
                    limit,
                    state,
                    i + 1 == len(data),
                )
            except FloatingPointError as exc:
                raise FloatingPointError(f"recycled CG acquisition {i}: {exc}") from exc
            finally:
                # A changed source can also make the readback fail. Report
                # that invalidation before blaming the numerical method.
                ls._check_bindings(a, bindings)
                if versions != _versions(a):
                    raise RuntimeError("encoding changed during recycled CG")
            results.append(decision)
    return tuple(results)
