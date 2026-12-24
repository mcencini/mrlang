"""The primal-dual algorithm of Chambolle and Pock, as a block and as a solver.

BART's ``chambolle_pock`` (src/iter/italgos.c, called PRIDU there), after
bartorch's ``PRIDUBlock`` (``src/bartorch/optim/_blocks.py``).  Unlike ADMM it
solves no linear system: a step is one ``A.N`` and one ``G_j`` and ``G_j^H`` for
each prior, and no parameter but the step sizes.  Different here: the duals of the
priors are kept divided by sigma, which saves a pass over them, and the
relaxation and the adaptive steps of BART are left out.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from ._algebra import Identity
from ._blocks import ProximalBlock, _plans
from ._field import refuse
from ._linop import LinearOperator
from ._solvers import _nothing_to_solve, max_eig

__all__ = ["PRIDUBlock", "pridu"]


class PRIDUBlock(ProximalBlock):
    """One step of the primal-dual algorithm, BART's ``chambolle_pock``.

    The first prior, if it acts on the image itself, is applied to the image; all
    others and the data have a dual variable.  ``step`` is the product of the
    primal step tau and the dual step sigma, times the largest eigenvalue of
    ``A^H A + sum_j G_j^H G_j`` over the priors with a dual, and has to be below
    1 to converge.  ``ratio`` is sigma / tau.  With ``eigen=False`` that eigenvalue is
    taken to be 1 instead of estimated in ``start``.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        b: torch.Tensor
        ahead: torch.Tensor  # the image, extrapolated
        data: torch.Tensor  # the dual of the data, under A^H
        duals: tuple[torch.Tensor, ...]  # divided by sigma
        transforms: tuple[LinearOperator | None, ...]
        divisor: float = 1.0
        k: int = 0
        plans: dict = _plans()

    def __init__(
        self, priors, *, step: float = 0.95, ratio: float = 1.0, eigen: bool = True
    ) -> None:
        super().__init__([priors] if hasattr(priors, "prox") else priors)
        self.sigma = self.setting(math.sqrt(step * ratio))
        self.tau = self.setting(math.sqrt(step / ratio))
        self.eigen = bool(eigen)

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        G = [p.transform(tuple(b.shape)) for p in self.priors]
        refuse(G, "PRIDUBlock")
        if G and G[0] is None:
            G = G[1:]
        divisor = 1.0
        if self.eigen:
            divisor = math.sqrt(max_eig(_plus(normal, G), b.detach()))
        x = torch.zeros_like(b) if x0 is None else x0
        duals = tuple(
            torch.zeros(
                b.shape if g is None else g.oshape, dtype=b.dtype, device=b.device
            )
            for g in G
        )
        zero = torch.zeros_like(b)
        return self.State(x, b, x.clone(), zero, duals, tuple(G), divisor or 1.0)

    _lasting = "b", "x"

    def iterate(self, t, s: State) -> dict:
        sigma = self.value(self.sigma) / s.divisor
        tau = self.value(self.tau) / s.divisor
        keep = 1.0 / (1.0 + sigma)
        first = len(self.priors) - len(s.duals)  # one that has no dual
        ahead = t.normal(s.ahead)
        data = t.sum((sigma * keep, ahead), (keep, s.data), (-sigma * keep, s.b))
        down, duals, given = [(1.0, s.x), (-tau, data)], [], []
        # To all the priors first: then nobody reads the old duals.
        for g, u in zip(s.transforms, s.duals, strict=True):
            image = s.ahead if g is None else t.apply(g, s.ahead)
            given.append(t.sum((1.0, image), (1.0, u)))
        for j, g in enumerate(s.transforms):
            w, given[j] = given[j], None
            u = t.split(self.prior_at(first + j, s.k), w, 1.0 / sigma)[1]
            del w
            duals.append(u)
            down.append((-tau * sigma, u if g is None else t.apply(g.H, u)))
        x = t.sum(*down)
        if first:
            x = t.prox(self.prior_at(0, s.k), x, tau)
        more = t.sum((2.0, x), (-1.0, s.x))
        return {"x": x, "ahead": more, "data": data, "duals": tuple(duals)}


def _plus(normal, G):
    """``normal + sum_j G_j^H G_j``."""
    if isinstance(normal, LinearOperator):
        for g in G:
            normal = normal + (Identity(normal.ishape) if g is None else g.N)
        return normal
    return lambda v: sum((v if g is None else g.N(v) for g in G), start=normal(v))


def pridu(
    normal,
    b: torch.Tensor,
    priors,
    *,
    iters: int = 100,
    tol: float = 0.0,
    step: float = 0.95,
    ratio: float = 1.0,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """The primal-dual algorithm for ``min_x 1/2 ||A x - y||^2 + sum_j g_j(G_j x)``
    with ``normal = A.N`` and ``b = A.H(y)``: ``mr.PRIDUBlock``, ``iters`` times or
    until a step changes its state by less than ``tol`` of its norm.

    An iteration costs one ``A.N``, where one of ``mr.admm`` costs its CG steps,
    but it takes more of them.  ``step`` (below 1) and ``ratio`` as for the block.
    Differentiable as ``mr.FixedPoint``: the gradient is that of the solution, and
    takes as many steps at most.
    """
    from ._fixed_point import FixedPoint

    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    block = PRIDUBlock(priors, step=step, ratio=ratio)
    return FixedPoint(block, iters, tol)(normal, b, x0)
