"""Fixed Cartesian SENSE with symmetric Jacobi scaling and counted CPU CG."""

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


@torch.no_grad()
def attempt(a, b, policy, cap):
    """Either return a checked solution or decline before the first CG step."""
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
    peak = max(setup, state)
    if peak > cap:
        return Attempt(None, f"Jacobi needs {peak} bytes")
    with _stream.reserve(b, image / b.nbytes):
        rhs = a.H(b).contiguous()
        plan = _precond.cg_plan(
            a, rhs, lam=policy.damp**2, iters=policy.iters, precond="auto"
        )
    if not plan.eligible:
        return Attempt(None, "Jacobi: " + plan.reason, setup, 1)
    with _stream.reserve(b, state / b.nbytes):
        initial = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        scale = plan.precond.weights.sqrt()
        # x = S y, S = sqrt(M). Both the encoding and the damping
        # row multiply S. A scalar shift on y would change the objective.
        ridge = Reshape((1, *a.ishape), a.ishape)
        augmented = concatenate([a, policy.damp * ridge]) @ Diagonal(scale)
        rhs = rhs * scale
        size = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        if not 0 < size < math.inf:
            return Attempt(None, "Jacobi: unsafe scaled right side", peak, 1)
        # ||g|| <= ||S g|| / min(S). Keep the original absolute target
        # despite the different norm of the transformed right side.
        tol = policy.tol * initial * float(scale.min()) / size
        y, steps = ls._cg(augmented, rhs, 0.0, tol, policy.iters, policy.check)
        x = y.mul_(scale)
        del rhs
        residual = a(x) - b
        normal = torch.add(a.H(residual), x, alpha=policy.damp**2)
        r = float(torch.linalg.vector_norm(residual, dtype=torch.complex128))
        g = float(torch.linalg.vector_norm(normal, dtype=torch.complex128))
        if not math.isfinite(r) or not g <= policy.tol * initial:
            raise FloatingPointError("Jacobi CG failed original normal residual")
    result = ls.LeastSquaresResult(
        x, "cg", plan.reason, steps, True, r, g, initial, steps + 1, steps + 2, state
    )
    return Attempt(result, "", peak)
