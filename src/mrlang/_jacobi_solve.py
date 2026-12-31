"""Fixed Cartesian SENSE with symmetric Jacobi scaling and counted CPU Krylov solves."""

import math
from typing import NamedTuple

import torch

from . import _least_squares as ls
from . import _precond, _stream
from ._algebra import concatenate
from ._linop import FFT, Coils, Diagonal, Sampling, _Compose
from ._shape import Reshape


class Attempt(NamedTuple):
    result: ls.LeastSquaresResult | None
    refusal: str
    peak: int = 0
    adjoints: int = 0
    over_budget: bool = False
    tile: int = 0
    gram: int = 0
    forwards: int = 0


@torch.no_grad()
def attempt(a, b, policy, cap, method):
    """Either return a checked solution or decline before the first iteration."""
    if policy.minimal:
        return Attempt(None, "Jacobi skipped for memory optimization")
    if type(a) is not _Compose or tuple(map(type, a._factors())) not in (
        (Sampling, FFT, Coils),
        (Diagonal, FFT, Coils),
    ):
        return Attempt(None, "Jacobi needs Cartesian SENSE")
    image = math.prod(a.ishape) * b.element_size()
    # Reserve one RHS while cg_plan checks room for its setup (16 images).
    # In the iteration allow four CG vectors, scales, intermediate images
    # and the augmented data panel. Leave operator scratch to the planner.
    setup = 17 * image
    state = 8 * image + 2 * b.nbytes
    if method != "cg":
        # Native Krylov vectors include two rows of data workspace.
        # Also own the padded input and reserve the scales, the setup
        # RHS and intermediates of the scaled pair. The call below runs
        # under this reservation, including the native vectors.
        panel = image + b.nbytes
        state = ls._state_sizes(image, panel)[method] + panel + 4 * image
    peak = max(setup, state)
    if peak > cap:
        return Attempt(None, f"Jacobi needs {peak} bytes", over_budget=True)
    with _stream.reserve(b, image / b.nbytes):
        rhs = a.H(b).contiguous()
        plan = _precond.cg_plan(
            a, rhs, lam=policy.damp**2, iters=policy.iters, precond="auto"
        )
    if not plan.eligible:
        return Attempt(None, "Jacobi: " + plan.reason, setup, 1)
    if policy.preview:
        from ._precision_solve import _Proposal

        return Attempt(_Proposal(method, plan.reason), "", peak)
    return scaled(
        a, b, policy, method, rhs, plan.precond.weights.sqrt(), state, peak, plan.reason
    )


def scaled(
    a, b, policy, method, rhs, scale, state, peak, reason, *, fourier=None, probes=0
):
    """Solve with x = S y or x = F.H S y, preserving both data and ridge."""
    kind = "Jacobi" if fourier is None else "circulant"
    with _stream.reserve(b, state / b.nbytes):
        initial = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        if fourier is None:
            data = a
            ridge = Reshape((1, *a.ishape), a.ishape)
        else:
            # F is unitary, so the ridge row needs only S. Flatten the
            # two rows independently for arbitrary sample and image ranks.
            data = Reshape((b.numel(),), a.oshape) @ a @ fourier.H
            ridge = Reshape((rhs.numel(),), a.ishape)
            rhs = fourier(rhs)
        augmented = concatenate([data, policy.damp * ridge]) @ Diagonal(scale)
        rhs = rhs * scale
        size = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        if not 0 < size < math.inf:
            return Attempt(
                None, f"{kind}: unsafe scaled right side", peak, 1, forwards=probes
            )
        # ||g|| <= ||S g|| / min(S). Keep the original absolute target
        # despite the different norm of the transformed right side.
        tol = policy.tol * initial * float(scale.min()) / size
        if method == "cg":
            y, steps = ls._cg(augmented, rhs, 0.0, tol, policy.iters, policy.check)
            forwards = adjoints = steps
        else:
            # The ridge is a row of the operator. Using damp again here
            # would add a second, unscaled penalty in y coordinates.
            padded = b.new_zeros(augmented.oshape)
            padded.view(-1)[: b.numel()].view_as(b).copy_(b)
            y, steps, stats = ls._run(
                augmented,
                padded,
                method,
                0,
                rhs.numel(),
                padded.numel(),
                policy.iters,
                policy.check,
                0.0,
                tol,
            )
            forwards, adjoints = int(stats[3]), int(stats[4])
            del padded
        x = y.mul_(scale)
        if fourier is not None:
            x = fourier.H(x)
        del rhs
        residual = a(x) - b
        normal = torch.add(a.H(residual), x, alpha=policy.damp**2)
        r = float(torch.linalg.vector_norm(residual, dtype=torch.complex128))
        g = float(torch.linalg.vector_norm(normal, dtype=torch.complex128))
        if not math.isfinite(r) or not g <= policy.tol * initial:
            raise FloatingPointError(
                f"{kind} {method.upper()} failed original normal residual"
            )
    result = ls.LeastSquaresResult(
        x,
        method,
        reason,
        steps,
        True,
        r,
        g,
        initial,
        forwards + 1 + probes,
        adjoints + 2,
        state,
    )
    return Attempt(result, "", peak)
