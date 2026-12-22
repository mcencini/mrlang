"""Solvers for nonlinear models."""

from __future__ import annotations

from collections.abc import Callable

import torch

from ._linear import _cg

__all__ = ["IRGNM"]


class IRGNM:
    """Iteratively regularised Gauss-Newton method.

    Minimises ``||F(x) - y||^2`` by linearising ``F`` at the current iterate
    and solving

    ``(J.H J + alpha_k I) d = J.H (y - F(x_k)) + alpha_k (x_ref - x_k)``

    with conjugate gradients, where ``alpha_k = max(alpha0 * q**k, alpha_min)``.

    Parameters
    ----------
    maxiter : int
        Gauss-Newton steps.
    alpha0, q, alpha_min : float
        Regularisation schedule.
    cg_iter : int
        Conjugate gradient steps per linearisation.
    callback : callable, optional
        Called as ``callback(iteration, x)``.

    Call as ``solver(y, F, x0, x_ref=None)`` with ``F`` an
    :class:`mrlang.nlop.Nlop`.  ``x_ref`` defaults to ``x0``.
    """

    def __init__(
        self,
        maxiter: int = 8,
        alpha0: float = 1.0,
        q: float = 0.5,
        alpha_min: float = 0.0,
        cg_iter: int = 30,
        callback: Callable | None = None,
    ):
        self.maxiter = int(maxiter)
        self.alpha0 = float(alpha0)
        self.q = float(q)
        self.alpha_min = float(alpha_min)
        self.cg_iter = int(cg_iter)
        self.callback = callback

    def __call__(
        self, y: torch.Tensor, F, x0: torch.Tensor, x_ref: torch.Tensor | None = None
    ):
        x = x0
        x_ref = x0 if x_ref is None else x_ref
        for k in range(self.maxiter):
            alpha = max(self.alpha0 * self.q**k, self.alpha_min)
            J = F.linearize(x)
            residual = y - F(x)
            rhs = J.adjoint(residual) + alpha * (x_ref - x)

            def lhs(v, J=J, alpha=alpha):
                return J.normal(v) + alpha * v

            d = _cg(lhs, rhs, torch.zeros_like(x), self.cg_iter, 0.0)
            x = x + d
            if self.callback is not None:
                self.callback(k, x)
        return x
