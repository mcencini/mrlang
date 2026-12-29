"""Finite conjugate-gradient iterates with an explicit differentiation target."""

import math

import torch

from ._apply import _leading
from ._autograd import live
from ._linop import LinearOperator
from ._solvers import _dot, square


def cg_steps(
    normal: LinearOperator,
    b: torch.Tensor,
    *,
    iters: int,
    lam: float | torch.Tensor = 0.0,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Take exactly ``iters`` unpreconditioned CG steps on ``normal + lam I``.

    Supply a Hermitian positive definite shifted system and complex64 CPU
    images. Leading batch entries run independently. Derivatives follow the
    finite recurrence, including the initial guess, shift and operator weights.
    Build a trainable operator with gradient recording enabled. The steps
    require the corresponding derivatives of the operator. Recording
    retains intermediate images for each step. No convergence test is made.
    A zero residual before a requested step, nonpositive curvature or
    nonfinite arithmetic raises instead of changing the step count.

    Use :func:`cg` for the implicit derivative of a converged solve.
    """
    if not isinstance(normal, LinearOperator):
        raise TypeError("expected a linear normal operator")
    square(normal)
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if (
        b.device.type != "cpu"
        or b.dtype != torch.complex64
        or b.layout != torch.strided
    ):
        raise TypeError("cg_steps needs complex64 CPU images")
    if x0 is not None and (
        x0.shape != b.shape
        or x0.dtype != b.dtype
        or x0.device != b.device
        or x0.layout != b.layout
    ):
        raise ValueError("x0 must match the right side")
    if isinstance(lam, torch.Tensor):
        if lam.device != b.device or lam.ndim or not lam.is_floating_point():
            raise ValueError("lam must be a real scalar on the image device")
        value = float(lam.detach())
    elif type(lam) in (float, int):
        value = float(lam)
    else:
        raise TypeError("expected a real shift")
    if not 0 <= value <= torch.finfo(torch.float32).max:
        raise ValueError("lam must be finite, nonnegative and fit in float32")
    # Two scalar tensors promote differently from an image and a scalar.
    # Keep the recurrence in image precision even for a rank-zero image.
    if isinstance(lam, torch.Tensor):
        lam = lam.float()
    if not b.numel() or (
        tuple(b.shape) != normal.ishape and _leading(normal, b) is None
    ):
        raise ValueError("expected nonempty images matching the normal operator")

    # MRLang normally skips live weights under no_grad. A forward tangent
    # of the operator still needs that path, even without a reverse graph.
    forward_only = (
        not torch.is_grad_enabled()
        and torch.autograd.forward_ad._current_level >= 0
        and live(normal)
    )

    def apply(p):
        if forward_only:
            with torch.enable_grad():
                image = normal(p)
            return image + lam * p
        return normal(p) + lam * p

    def solve(rhs, start):
        x = torch.zeros_like(rhs) if start is None else start
        r = rhs if start is None else rhs - apply(start)
        p = r
        rr = _dot(r, r)
        for i in range(iters):
            if not 0 < float(rr.detach()) < math.inf:
                raise ArithmeticError(f"zero or nonfinite residual before step {i + 1}")
            q = apply(p)
            curvature = _dot(p, q)
            if not 0 < float(curvature.detach()) < math.inf:
                raise ArithmeticError(f"invalid CG curvature at step {i + 1}")
            alpha = rr / curvature
            x = x + alpha * p
            if i + 1 < iters:
                r = r - alpha * q
                size = _dot(r, r)
                p = r + (size / rr) * p
                rr = size
        if not bool(torch.isfinite(x).all()):
            raise ArithmeticError("nonfinite CG iterate")
        return x

    if tuple(b.shape) == normal.ishape:
        return solve(b, x0)
    images = b.reshape(-1, *normal.ishape)
    starts = [None] * len(images) if x0 is None else x0.reshape_as(images)
    return torch.stack(
        [solve(y, s) for y, s in zip(images, starts, strict=True)]
    ).reshape_as(b)
