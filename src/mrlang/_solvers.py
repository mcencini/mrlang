"""Iterative solvers on compiled operators.

Operator applications are compiled kernels; the vector updates are in-place
PyTorch operations on the same device.  Scalars stay on the device: nothing
here reads a value back per iteration (which would make a GPU wait), except
the stopping tests, which run every ``check`` iterations and only when a
tolerance is asked for.
"""

from __future__ import annotations

from typing import Callable

import torch

Operator = Callable[[torch.Tensor], torch.Tensor]


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.vdot(a.flatten(), b.flatten()).real


def cg(normal: Operator, b: torch.Tensor, *, lam: float = 0.0, x0: torch.Tensor | None = None,
       iters: int = 30, tol: float = 0.0, check: int = 5) -> torch.Tensor:
    """Conjugate gradients for ``(N + lam I) x = b`` with ``N`` Hermitian
    positive semi-definite, typically ``A.N`` and ``b = A.H(y)``.

    Stops after ``iters`` iterations or, tested every ``check`` iterations,
    when the residual norm falls below ``tol`` times the norm of ``b``.
    Besides ``x`` it holds three vectors of the size of ``b``.
    """
    if x0 is None:
        x = torch.zeros_like(b)
        r = b.clone()
    else:
        x = x0.clone()
        r = b - normal(x)
        if lam:
            r.sub_(x, alpha=lam)
    p = r.clone()
    rs = _dot(r, r)
    stop = (tol * torch.linalg.vector_norm(b)) ** 2 if tol > 0 else None
    for i in range(iters):
        if stop is not None and i % check == 0 and bool(rs <= stop):
            break
        q = normal(p)
        if lam:
            q.add_(p, alpha=lam)
        alpha = rs / _dot(p, q)
        x.addcmul_(p, alpha)
        r.addcmul_(q, -alpha)
        del q
        rs_new = _dot(r, r)
        p.mul_(rs_new / rs).add_(r)
        rs = rs_new
    return x


def max_eig(normal: Operator, like: torch.Tensor, iters: int = 30, seed: int = 0) -> float:
    """The largest eigenvalue of a Hermitian positive semi-definite operator,
    by power iteration from a random vector shaped like ``like``.  The step
    of a proximal gradient method is one over it."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(like.shape, dtype=torch.float32, generator=g).to(like.device).to(like.dtype)
    value = torch.linalg.vector_norm(x)
    for _ in range(iters):
        x.div_(value)
        x = normal(x)
        value = torch.linalg.vector_norm(x)
    return float(value)


def soft_threshold(x: torch.Tensor, t: float) -> torch.Tensor:
    """In place: shrink the magnitude of every (complex) entry by ``t``; the
    proximal operator of ``t * ||x||_1``."""
    if t <= 0:
        return x
    # max(|x| - t, 0) / |x|  =  1 - t / max(|x|, t), on one real temporary.
    scale = x.abs().clamp_(min=t).reciprocal_().mul_(-t).add_(1.0)
    return x.mul_(scale)


def fista(normal: Operator, b: torch.Tensor, prox: Callable[[torch.Tensor, float], torch.Tensor], *,
          step: float | None = None, x0: torch.Tensor | None = None, iters: int = 50) -> torch.Tensor:
    """Accelerated proximal gradient for ``min_x 1/2 ||A x - y||^2 + g(x)``,
    given ``normal = A.N``, ``b = A.H(y)`` and ``prox(v, step)``, which
    returns ``argmin_x g(x) + ||x - v||^2 / (2 step)`` and may work in place.

    ``step`` defaults to one over the largest eigenvalue of ``normal``.
    """
    if step is None:
        step = 1.0 / max_eig(normal, b)
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    z = x.clone()
    t = 1.0
    for _ in range(iters):
        grad = normal(z)
        grad.sub_(b)
        z.sub_(grad, alpha=step)
        del grad
        new = prox(z, step)                 # z's storage, updated in place or replaced
        t_next = (1.0 + (1.0 + 4.0 * t * t) ** 0.5) / 2.0
        momentum = (t - 1.0) / t_next
        # z <- new + momentum (new - x);  x <- new, with two vectors in play.
        x.mul_(-momentum).add_(new, alpha=1.0 + momentum)
        x, z = new, x
        t = t_next
    return x
