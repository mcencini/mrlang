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

import torch

from ._blocks import ProximalBlock, _plans
from ._linop import LinearOperator
from ._solvers import _nothing_to_solve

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

    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    return FixedPoint(POCSBlock(projections), iters, tol)(normal, b, x0)
