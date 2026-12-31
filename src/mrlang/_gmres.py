"""Explicit restarted GMRES for fixed complex CPU operators."""

import math
from typing import NamedTuple

import torch

from . import _least_squares, _stream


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
    # SVD handles rank loss in the small Hessenberg least-squares problem.
    rhs = h.new_zeros(steps + 1)
    rhs[0] = beta
    y = torch.linalg.lstsq(h[: steps + 1, :steps], rhs, driver="gelsd").solution
    x.copy_((x.flatten().cdouble() + y @ q[:steps]).view_as(x))
    return steps, breakdown


def _run(a, b, restart, width, iters, tol, state):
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


def gmres(a, b, *, restart: int, iters: int, tol: float = 1e-5, max_state_bytes=None):
    """Solve a(x) = b from zero by explicit unpreconditioned restarted GMRES.

    Supply a fixed square CPU operator accepted by least_squares and
    complex64 data. No Hermitian, definiteness or uniqueness assumption.
    This checks the equation only, without selecting a gauge or minimizing
    the solution norm. Differentiation and changing operators are unsupported.

    Choose 1 <= restart <= 128 and a total Arnoldi step cap iters.
    Check ||a(x) - b|| <= tol ||b|| at each cycle end, the final step
    and breakdown. Inspect .converged before using .x. The breakdown flag
    also records successful termination on an invariant subspace.

    The basis and small least-squares problem use complex128, the
    operator and returned iterate complex64. max_state_bytes bounds the
    modeled solver arrays, excluding inputs, operator and library scratch.
    The operator shares the enclosing memory budget with solver state.
    """
    _least_squares._settings(0, tol, iters, 1, max_state_bytes, False, False)
    if (
        not isinstance(restart, int)
        or isinstance(restart, bool)
        or not 1 <= restart <= 128
    ):
        raise ValueError("GMRES restart must be an integer in [1, 128]")
    _least_squares._validate(a, b, False)
    if a.ishape != a.oshape:
        raise ValueError("GMRES requires a square operator on the same space")
    width = min(restart, iters, b.numel())
    # Row basis, wide work vectors and four small projected arrays.
    state = 16 * ((width + 12) * b.numel() + 4 * (width + 1) ** 2)
    if (
        max_state_bytes is not None and state > max_state_bytes
    ) or state > _stream.budget(b.device):
        raise MemoryError(f"GMRES needs {state} bytes of solver state")
    with (
        torch.no_grad(),
        _stream.memory(device="cpu"),
        _stream.reserve(b.new_empty(1), state // b.element_size()),
    ):
        return _run(a, b, restart, width, iters, tol, state)
