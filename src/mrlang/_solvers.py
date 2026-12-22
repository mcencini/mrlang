"""Iterative solvers on compiled operators.

Operator applications are compiled kernels; the vector updates are in-place
PyTorch operations on the same device.  Scalars stay on the device: nothing
here reads a value back per iteration (which would make a GPU wait), except
the stopping tests, which run every ``check`` iterations and only when a
tolerance is asked for.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from . import _stream

Operator = Callable[[torch.Tensor], torch.Tensor]


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.vdot(a.flatten(), b.flatten()).real


def _ratio(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a / b, and zero where b is zero (a converged system), on the device."""
    return torch.where(b > 0, a / b, torch.zeros_like(a))


def cg(
    normal: Operator,
    b: torch.Tensor,
    *,
    lam: float = 0.0,
    x0: torch.Tensor | None = None,
    iters: int = 30,
    tol: float = 0.0,
    check: int = 5,
) -> torch.Tensor:
    """Conjugate gradients for ``(N + lam I) x = b`` with ``N`` Hermitian
    positive semi-definite, typically ``A.N`` and ``b = A.H(y)``.

    Stops after ``iters`` iterations or, tested every ``check`` iterations,
    when the residual norm falls below ``tol`` times the norm of ``b``.
    Besides ``x`` it holds three vectors of the size of ``b``.
    """
    with _stream.reserve(b, 4):  # x, r, p and q
        return _cg(normal, b, lam, x0, iters, tol, check)


def _cg(normal, b, lam, x0, iters, tol, check):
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
        alpha = _ratio(rs, _dot(p, q))
        x.addcmul_(p, alpha)
        r.addcmul_(q, -alpha)
        del q
        rs_new = _dot(r, r)
        p.mul_(_ratio(rs_new, rs)).add_(r)
        rs = rs_new
    return x


def max_eig(
    normal: Operator, like: torch.Tensor, iters: int = 30, seed: int = 0
) -> float:
    """The largest eigenvalue of a Hermitian positive semi-definite operator,
    by power iteration from a random vector shaped like ``like``.  The step
    of a proximal gradient method is one over it."""
    g = torch.Generator().manual_seed(seed)
    x = (
        torch.randn(like.shape, dtype=torch.float32, generator=g)
        .to(like.device)
        .to(like.dtype)
    )
    with _stream.reserve(like, 2):  # the vector and its image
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


def fista(
    normal: Operator,
    b: torch.Tensor,
    prox: Callable[[torch.Tensor, float], torch.Tensor],
    *,
    step: float | None = None,
    x0: torch.Tensor | None = None,
    iters: int = 50,
) -> torch.Tensor:
    """Accelerated proximal gradient for ``min_x 1/2 ||A x - y||^2 + g(x)``,
    given ``normal = A.N``, ``b = A.H(y)`` and ``prox(v, step)``, which
    returns ``argmin_x g(x) + ||x - v||^2 / (2 step)`` and may work in place.

    ``step`` defaults to one over the largest eigenvalue of ``normal``.
    """
    with _stream.reserve(b, 4):  # x, z, the gradient and the prox's temporary
        return _fista(normal, b, prox, step, x0, iters)


def _fista(normal, b, prox, step, x0, iters):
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
        new = prox(z, step)  # z's storage, updated in place or replaced
        t_next = (1.0 + (1.0 + 4.0 * t * t) ** 0.5) / 2.0
        momentum = (t - 1.0) / t_next
        # z <- new + momentum (new - x);  x <- new, with two vectors in play.
        x.mul_(-momentum).add_(new, alpha=1.0 + momentum)
        x, z = new, x
        t = t_next
    return x


def admm(
    normal: Operator,
    b: torch.Tensor,
    G,
    prox: Callable[[torch.Tensor, float], torch.Tensor],
    *,
    rho: float = 1.0,
    iters: int = 30,
    cg_iters: int = 5,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """ADMM for ``min_x 1/2 ||A x - y||^2 + g(G x)`` with ``normal = A.N``,
    ``b = A.H(y)``, a linear operator ``G`` (for total variation,
    ``mr.Gradient``) and ``prox(v, step)`` of ``g``, which may work in place.

    Each iteration solves ``(A^H A + rho G^H G) x = b + rho G^H (z - u)`` by a
    few warm-started conjugate-gradient steps, then updates ``z`` by the prox
    and the scaled dual ``u``.  ``A.N`` and ``G.N`` are compiled kernels.
    """
    # x and the right-hand side, and z, u, v in the range of G.
    ratio = math.prod(G.oshape) / max(b.numel(), 1)
    with _stream.reserve(b, 2 + 3 * ratio):
        return _admm(normal, b, G, prox, rho, iters, cg_iters, x0)


def _admm(normal, b, G, prox, rho, iters, cg_iters, x0):
    GN, GH = G.N, G.H

    def system(v: torch.Tensor) -> torch.Tensor:
        out = normal(v)
        return out.add_(GN(v), alpha=rho)

    x = torch.zeros_like(b) if x0 is None else x0.clone()
    z = G(x)
    u = torch.zeros_like(z)
    for _ in range(iters):
        rhs = GH(z.sub_(u))  # z - u, in z's storage (z is recomputed below)
        rhs.mul_(rho).add_(b)
        x = cg(system, rhs, x0=x, iters=cg_iters)
        del rhs
        v = G(x).add_(u)  # u + G x
        z = prox(z.copy_(v), 1.0 / rho)
        u = v.sub_(z)
    return x
