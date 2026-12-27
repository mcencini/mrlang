"""Projections onto convex sets, as a block and as a solver.

BART's ``pocs`` (src/iter/italgos.c), after bartorch's ``POCSBlock``
(src/bartorch/optim/_pocs.py).  Those iterate on whatever the projections act
on, for POCSENSE the k-space of every coil (``pocsense``, BART's
src/sense/pocs.c).  Here the iterate is the image: with coil maps ``C`` whose
squares sum to one, the measured samples put back and then the range of the maps,
``k <- E E^H (k - M k + y)`` for ``k = E x``, are ``x <- x - A^H A x + A^H y``.
That is one normal operator, and no k-space is kept.  Left out:
soft-thresholding the misfit (``robust_consistency``), which needs the samples.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from . import _layout, _places
from ._blocks import ProximalBlock, _plans
from ._linop import LinearOperator, RealPart, _Adjoint
from ._partial_fourier import RealImage
from ._shape import Reshape
from ._solvers import _nothing_to_solve, _where

__all__ = ["POCSBlock", "pocs"]


class POCSBlock(ProximalBlock):
    """One sweep of projections onto convex sets, BART's ``pocs``: every one of
    ``projections`` in turn, then the measured samples put back, ``x <- x - (N x
    - b)``.

    A projection is a linear operator that is one, such as ``P @ P.H`` for ``P
    = mr.RealImage(phase)``, or a prior, whose proximal step is taken at step
    1: ``mr.priors.NonNegative()``, a sparsity, a denoiser.

    Putting the samples back is a projection where ``normal`` is: a unitary
    transform with a mask, and coil maps whose squared magnitudes sum to one.
    Weights, or other maps, need ``mr.pridu`` or ``mr.admm``.  The iteration
    starts from ``b``, the image with zeros for what is missing.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        b: torch.Tensor
        k: int = 0
        plans: dict = _plans()

    def __init__(self, projections) -> None:
        one = isinstance(projections, LinearOperator) or hasattr(projections, "prox")
        projections = [projections] if one else list(projections)
        for p in projections:
            if isinstance(p, LinearOperator):
                if p.ishape != p.oshape:
                    raise ValueError(f"{p!r} is no projection: its shapes differ")
            elif not hasattr(p, "prox"):
                raise TypeError(
                    "a projection is a linear operator or a prior, not "
                    f"{type(p).__name__}; mr.priors.ImplicitPrior takes a function"
                )
        super().__init__(projections)

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        # An array of its own, so that every sweep is the same list.
        return self.State(b.clone() if x0 is None else x0, b)

    def iterate(self, t, s: State) -> dict:
        x = s.x
        for j, p in enumerate(self.priors):
            if isinstance(p, LinearOperator):
                x = t.apply(p, x)
            else:
                x = t.prox(self.prior_at(j, s.k), x, 1.0)
        return {"x": t.sum((1.0, x), (-1.0, t.normal(x)), (1.0, s.b))}


def pocs(
    normal,
    b: torch.Tensor,
    projections,
    *,
    iters: int = 20,
    tol: float = 0.0,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Projections onto convex sets, with ``normal = A.N`` and ``b = A.H(y)``:
    ``mr.POCSBlock``, ``iters`` times or until a sweep changes the image by less
    than ``tol`` of its norm.  Partial Fourier with a known phase::

        P = mr.RealImage(phase)
        x = mr.pocs(A.N, A.H(y), P @ P.H)

    The image has the measured samples as they are, and elsewhere what the
    projections make of them.  ``mr.cg`` on ``A @ P`` solves for the same phase
    by least squares, in fewer steps, and trades noise against a penalty.

    Differentiable as ``mr.FixedPoint``: the gradient is that of the point it
    goes to, and takes as many steps at most.
    """
    from ._fixed_point import FixedPoint

    block = POCSBlock(projections)
    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    with torch.no_grad():
        x = _laid(normal, b, block.priors, iters, tol, x0)
    if x is None:
        return FixedPoint(block, iters, tol)(normal, b, x0)
    # At the point already: what is left is its gradient, if one is asked for.
    backward = {"backward_iters": iters, "backward_tol": tol}
    return FixedPoint(block, 0, tol, **backward)(normal, b, x)


def _laid(normal, b, projections, iters: int, tol: float, x0) -> torch.Tensor | None:
    """The sweeps in the order of the axes that suits the normal operator
    (``_layout.py``), for a few places at a time where they are apart
    (``_places.py``); None where neither pays or a projection does not say how
    it looks there.  Parts that each move by less than ``tol`` of their norm do
    so together."""
    from ._fixed_point import FixedPoint

    projections = [
        _phase_of(p) if isinstance(p, LinearOperator) else p for p in projections
    ]
    if any(p is None for p in projections):
        return None

    def run(normal, b, projections, x0, _):
        made = [p.op if isinstance(p, _Phase) else p for p in projections]
        return FixedPoint(POCSBlock(made), iters, tol)(normal, b, x0)

    device = _where(b)
    # x, the image the next one is made of, N x and b
    parts = _places.plan(normal, projections, b, device, iters, 4, items=False)
    if parts is not None:
        return parts.solve(run, x0)
    laid = _layout.plan(normal, projections, b, device, iters)
    if laid is None:
        return None

    def turned(normal, projections, b, x0):
        for p in projections:
            if isinstance(p, _Phase):
                p.fill(0, len(b), device)
        return run(normal, b, projections, x0, 0)

    return _layout.solved(laid, turned, b, x0)


class _Phase:
    """The projection onto images of a known phase, ``P @ P.H`` for ``P =
    mr.RealImage(phase)``, on an image with its axes in another order: for some
    places along the first one, whose phase is copied for ``op``."""

    def __init__(self, phase: torch.Tensor) -> None:
        self.phase, self.op = phase, None

    def moved(self, order) -> _Phase:
        return _Phase(self.phase.permute(order))

    def transform(self, shape) -> None:
        return None

    def fill(self, first: int, count: int, device) -> None:
        shape = (count, *self.phase.shape[1:])
        if self.op is None:
            flat = (math.prod(shape[:-2]), *shape[-2:])
            self._room = torch.empty(flat, dtype=torch.complex64, device=device)
            P = RealImage(self._room, shape if len(shape) == 3 else None)
            self.op = P @ P.H
            if len(shape) > 3:
                self.op = Reshape(shape, flat) @ self.op @ Reshape(flat, shape)
        self._room.view(shape).copy_(self.phase.narrow(0, first, count))


def _phase_of(op: LinearOperator) -> _Phase | None:
    """The phase of a projection made with ``mr.RealImage``."""
    factors = [f for f in op._factors() if type(f) is not Reshape]
    if len(factors) != 2:
        return None
    first, last = factors
    last = last.op if isinstance(last, _Adjoint) else last
    if type(first) is not RealPart or type(last) is not RealPart:
        return None
    if first.count != first.ishape[0] or last.count != last.ishape[0]:
        return None
    if first.scale is None or first.scale is not last.scale:
        return None
    if getattr(first, "_live", None) is not None:
        return None
    return _Phase(first.scale.expand(op.ishape))
