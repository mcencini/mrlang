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


def soft_threshold(
    x: torch.Tensor, t: float, joint_axes: tuple[int, ...] = ()
) -> torch.Tensor:
    """In place: shrink the magnitude of every (complex) entry by ``t``; the
    proximal operator of ``t * ||x||_1``.  Entries along ``joint_axes`` share
    one magnitude, their 2-norm, and are shrunk together."""
    if t <= 0:
        return x
    if joint_axes:
        size = torch.linalg.vector_norm(x, dim=joint_axes, keepdim=True)
    else:
        size = x.abs()
    # max(|x| - t, 0) / |x|  =  1 - t / max(|x|, t), on one real temporary.
    scale = size.clamp_(min=t).reciprocal_().mul_(-t).add_(1.0)
    return x.mul_(scale)


def _prox_of(prior, shape) -> Callable[[torch.Tensor, float], torch.Tensor]:
    """The proximal function of a prior on the image itself, or a proximal
    function as it is."""
    if not hasattr(prior, "prox"):
        return prior
    if prior.transform(shape) is not None:
        raise ValueError(
            f"{prior!r} acts on a transform of the image, which proximal gradient steps "  # noqa: E501
            "cannot use: solve with mr.admm"
        )
    return prior.prox


def fista(
    normal: Operator,
    b: torch.Tensor,
    prior,
    *,
    step: float | None = None,
    x0: torch.Tensor | None = None,
    iters: int = 50,
) -> torch.Tensor:
    """Accelerated proximal gradient for ``min_x 1/2 ||A x - y||^2 + g(x)``,
    given ``normal = A.N``, ``b = A.H(y)`` and ``g``: a prior from
    ``mr.priors``, or a function ``prox(v, step)`` that returns
    ``argmin_x g(x) + ||x - v||^2 / (2 step)`` and may work in place.

    ``step`` defaults to one over the largest eigenvalue of ``normal``.
    """
    prox = _prox_of(prior, tuple(b.shape))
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
    priors,
    *,
    rho: float = 1.0,
    iters: int = 30,
    cg_iters: int = 5,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """ADMM for ``min_x 1/2 ||A x - y||^2 + sum_j g_j(G_j x)`` with
    ``normal = A.N`` and ``b = A.H(y)``.

    ``priors`` is one prior from ``mr.priors``, or several.  Any object with
    ``prox(v, step)`` and ``transform(shape)`` (None for the identity) works.

    Each iteration solves ``(A^H A + rho sum_j G_j^H G_j) x = b + rho sum_j
    G_j^H (z_j - u_j)`` by a few warm-started conjugate-gradient steps, then
    updates each ``z_j`` by its prox and the scaled dual ``u_j``.  ``A.N``
    and ``G_j.N`` are compiled kernels; an identity costs none.  Per prior it
    holds two arrays of the size of ``G_j x``.
    """
    priors = [priors] if hasattr(priors, "prox") else list(priors)
    if not priors:
        raise ValueError("admm needs at least one prior; without one, use cg")
    G = [p.transform(tuple(b.shape)) for p in priors]
    # x and the right-hand side; z and u of every prior; v, one at a time.
    sizes = [b.numel() if g is None else math.prod(g.oshape) for g in G]
    vectors = 2 + (2 * sum(sizes) + max(sizes)) / max(b.numel(), 1)
    with _stream.reserve(b, vectors):
        return _admm(normal, b, priors, G, rho, iters, cg_iters, x0)


def _admm(normal, b, priors, G, rho, iters, cg_iters, x0):
    ridge = rho * sum(g is None for g in G)  # identities, together

    def system(v: torch.Tensor) -> torch.Tensor:
        out = normal(v)
        if ridge:
            out.add_(v, alpha=ridge)
        for g in G:
            if g is not None:
                out.add_(g.N(v), alpha=rho)
        return out

    def transformed(g, x: torch.Tensor) -> torch.Tensor:
        return x.clone() if g is None else g(x)

    x = torch.zeros_like(b) if x0 is None else x0.clone()
    z = [transformed(g, x) for g in G]
    u = [torch.zeros_like(v) for v in z]
    for _ in range(iters):
        rhs = b.clone()
        for g, zj, uj in zip(G, z, u, strict=True):
            d = zj.sub_(uj)  # in z's storage (z is recomputed below)
            rhs.add_(d if g is None else g.H(d), alpha=rho)
            del d
        x = cg(system, rhs, x0=x, iters=cg_iters)
        del rhs
        for j, (g, p) in enumerate(zip(G, priors, strict=True)):
            v = transformed(g, x).add_(u[j])  # u + G x
            z[j] = p.prox(z[j].copy_(v), 1.0 / rho)
            u[j] = v.sub_(z[j])
    return x
