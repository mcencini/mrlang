"""Derivatives of the solvers: which rule applies, and the rules.

A *solver* (``cg``, ``fista``, ``admm``) is differentiated implicitly: the
gradient is that of the solution, whatever the loop did to reach it.  It
takes one more run of the same solver, stores no iterates, and is as good as
the two runs have converged.  A *step* (``mr.ISTBlock``, ``mr.FISTABlock``,
``mr.ADMMBlock``) is differentiated as written, which is what an unrolled
network with a few fixed iterations needs.

The operators' own rule is that a linear map is its own derivative and its
adjoint the gradient.  For the solutions:

- ``K x = b``: ``dx = K^-1 (db - dK x)``, and ``K`` is its own adjoint (BART
  ``src/nlops/norm_inv.c``; bartorch ``_Solve`` and ``_Resolvent``).
- ``x = P(x - s (N x - b))``, FISTA's fixed point: with ``D`` the derivative of
  the proximal step ``P`` there, ``dx = D (dx - s (N dx - db))``.  That is the
  fixed point of FISTA again, with ``D`` in the place of ``P``; so is the
  adjoint, with ``D^T``.
- ADMM's fixed point, ``N x + rho sum_j G_j^H u_j = b`` with ``G_j x = P_j(G_j x
  + u_j)``: likewise ADMM with ``D_j`` in the place of ``P_j``.

bartorch's ``FixedPoint`` iterates the vector-Jacobian product of a plain step
instead.  The forms above reach the same gradient with the accelerated,
compiled loops.
"""

from __future__ import annotations

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd.function import once_differentiable


def tracked(v) -> bool:
    """Whether a derivative is asked for, backward or forward."""
    if not isinstance(v, torch.Tensor):
        return False
    return v.requires_grad or fwAD.unpack_dual(v).tangent is not None


def recorded(*values) -> bool:
    """Whether an operation on these has to be recorded."""
    return torch.is_grad_enabled() and any(tracked(v) for v in values)


def plain(v) -> float:
    """A setting as a number."""
    return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)


def _contiguous(g: torch.Tensor) -> torch.Tensor:
    return g.resolve_conj().contiguous()


class Solution(torch.autograd.Function):
    """``x``, the solution of ``K x = b`` found already, as a function of the
    residual ``source``, whose derivatives are those of ``b - K x`` at fixed
    ``x``.  Forward and backward mode are one solve with ``K`` each."""

    @staticmethod
    def forward(ctx, source, x, solve):
        ctx.solve, ctx.real = solve, not source.is_complex()
        return x.view_as(x)

    @staticmethod
    @once_differentiable  # x is held fixed above, so no second derivative
    def backward(ctx, g):
        w = ctx.solve(_contiguous(g))
        return (w.real if ctx.real else w), None, None

    @staticmethod
    def jvp(ctx, source, *_):
        return ctx.solve(_contiguous(source))


class ProximalSolution(torch.autograd.Function):
    """``x``, a solution of a problem with priors found already.  ``source``
    carries the derivatives of ``b - N x`` at fixed ``x``, and every ``p`` those
    of a proximal step at a fixed argument, with respect to its parameters.

    ``adjoint(g)`` returns the gradients of the source and of every ``p``;
    ``tangent(source, p)`` the derivative of ``x``."""

    @staticmethod
    def forward(ctx, x, adjoint, tangent, source, *p):
        ctx.adjoint, ctx.tangent, ctx.count = adjoint, tangent, len(p)
        ctx.set_materialize_grads(False)
        return x.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        if g is None:
            return (None,) * (4 + ctx.count)
        w, p = ctx.adjoint(_contiguous(g))
        return None, None, None, w, *p

    @staticmethod
    def jvp(ctx, _x, _a, _t, source, *p):
        return ctx.tangent(source, p)


class Linearized:
    """The derivative of a proximal step at a point, by automatic
    differentiation: ``adjoint`` for the gradient, ``tangent`` for forward
    mode.  They are the same for the proximal step of a convex function,
    which is a gradient itself (``symmetric``)."""

    def __init__(self, prox, point: torch.Tensor, symmetric: bool = False) -> None:
        with torch.enable_grad():
            self.point = point.detach().clone().requires_grad_()
            # A proximal step may work in place, which a leaf does not allow.
            self.value = prox(self.point.view_as(self.point))
        if symmetric:
            self.tangent = self.adjoint

    def adjoint(self, w: torch.Tensor, _step=None) -> torch.Tensor:
        if not self.value.requires_grad:  # a constant
            return torch.zeros_like(self.point)
        (out,) = torch.autograd.grad(self.value, self.point, w, retain_graph=True)
        return out

    def tangent(self, v: torch.Tensor, _step=None) -> torch.Tensor:
        # The adjoint is linear in w: its own gradient is the derivative.
        if not self.value.requires_grad:
            return torch.zeros_like(v)
        with torch.enable_grad():
            w = torch.zeros_like(self.value, requires_grad=True)
            (back,) = torch.autograd.grad(self.value, self.point, w, create_graph=True)
            (out,) = torch.autograd.grad(back, w, v)
        return out
