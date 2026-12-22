"""Iterative solvers on compiled operators."""

from __future__ import annotations

from typing import Callable

import torch


def cg(normal: Callable[[torch.Tensor], torch.Tensor], b: torch.Tensor, *, lam: float = 0.0,
       x0: torch.Tensor | None = None, iters: int = 30, tol: float = 0.0) -> torch.Tensor:
    """Conjugate gradients for ``(N + lam I) x = b`` with ``N`` Hermitian
    positive semi-definite, typically ``A.N`` and ``b = A.H(y)``.

    Stops after ``iters`` iterations or when the residual norm falls below
    ``tol`` times the norm of ``b``.  The operator applications are compiled
    kernels; the vector updates are PyTorch operations on the same device.
    """
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - (normal(x) + lam * x) if x0 is not None else b.clone()
    p = r.clone()
    rs = torch.vdot(r.flatten(), r.flatten()).real
    stop = (tol * torch.linalg.vector_norm(b)) ** 2
    for _ in range(iters):
        if rs <= stop:
            break
        q = normal(p)
        if lam:
            q = q + lam * p
        alpha = rs / torch.vdot(p.flatten(), q.flatten()).real
        x = x + alpha * p
        r = r - alpha * q
        rs_new = torch.vdot(r.flatten(), r.flatten()).real
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x
