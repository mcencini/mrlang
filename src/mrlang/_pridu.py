"""The primal-dual algorithm of Chambolle and Pock, as a block and as a solver.

BART's ``chambolle_pock`` (src/iter/italgos.c, called PRIDU there), after
bartorch's ``PRIDUBlock`` (``src/bartorch/optim/_blocks.py``).  Unlike ADMM it
solves no linear system: a step is one ``A.N`` and one ``G_j`` and ``G_j^H`` for
each prior, and no parameter but the step sizes.  Different here: the duals of the
priors are kept divided by sigma, which saves a pass over them, and the
relaxation and the adaptive steps of BART are left out.  The field of total
generalized variation is part of the unknown, as in BART: here beside the image, for
the priors that have one.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math

import torch

from . import _tape
from ._algebra import Identity
from ._blocks import ProximalBlock, _plans
from ._field import Strained
from ._linop import Gradient, LinearOperator
from ._norms import above
from ._solvers import _nothing_to_solve, kept, max_eig, top

__all__ = ["PRIDUBlock", "pridu"]


class PRIDUBlock(ProximalBlock):
    """One step of the primal-dual algorithm, BART's ``chambolle_pock``.

    The first prior, if it acts on the image itself, is applied to the image; all
    others and the data have a dual variable.  A step begins with the priors: a state
    has what they are applied to next, which for finite differences is all that is
    held of the dual (``_dual``).  ``step`` is the product of the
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
        #: ``G ahead`` and the dual divided by sigma, in one: the prior's step takes
        #: the shrunk part off, and the dual is what is left.
        duals: tuple[torch.Tensor, ...]
        transforms: tuple[LinearOperator | None, ...]
        divisor: float = 1.0
        #: of total generalized variation, one a prior that has it, and ahead
        fields: tuple[torch.Tensor, ...] = ()
        fields_ahead: tuple[torch.Tensor, ...] = ()
        k: int = 0
        plans: dict = _plans()

    def __init__(
        self, priors, *, step: float = 0.95, ratio: float = 1.0, eigen: bool = True
    ) -> None:
        super().__init__([priors] if hasattr(priors, "prox") else priors)
        self.sigma = self.setting(math.sqrt(step * ratio))
        self.tau = self.setting(math.sqrt(step / ratio))
        self.eigen = bool(eigen)

    #: What the steps are divided by, where it is known: of the whole image, for a part.
    divisor: float | None = None

    def largest(self, normal, b: torch.Tensor) -> float:
        """What divides both steps: the largest singular value of ``A`` and the
        transforms of the priors that have a dual."""
        G, beside = self._transforms(b), self._measures(b)

        def make():
            return math.sqrt(_largest(normal, G, b))

        key = "dual", beside, tuple(b.shape), b.dtype, b.device
        return make() if beside is None else kept(normal, key, make)

    def _measures(self, b) -> tuple | None:
        G = self._transforms(b)
        if not all(g is None or _differs(g) for g in G):
            return None
        return tuple(g and (type(g).__name__, g.axes, g.scales) for g in G)

    def held(self, b: torch.Tensor) -> float:
        """The image, ahead of it, the data's dual, ``b``, and what a step writes; an
        image for each part of a prior's dual, and the fields twice."""
        held = 5.0
        for g in self._transforms(b):
            held += 1 if g is None else math.prod(g.oshape) / b.numel()
            held += 2 * len(g.axes) if _strained(g) else 0
        return held

    def _transforms(self, b) -> list:
        """Those of the priors with a dual."""
        G = [p.transform(tuple(b.shape)) for p in self.priors]
        return G[1:] if G and G[0] is None else G

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        if any(hasattr(p, "convolved") for p in self.priors):
            raise ValueError("infimal convolution is solved with mr.admm")
        G = self._transforms(b)
        divisor = self.divisor if self.eigen else 1.0
        if divisor is None:
            divisor = self.largest(normal, b.detach())
        x = torch.zeros_like(b) if x0 is None else x0
        fields, more = (
            tuple(b.new_zeros((len(g.axes), *b.shape)) for g in G if _strained(g))
            for _ in range(2)
        )

        def first(g):
            if x0 is None:
                shape = b.shape if g is None else g.oshape
                return torch.zeros(shape, dtype=b.dtype, device=b.device)
            if _strained(g):
                return g.full(x, x.new_zeros((len(g.axes), *x.shape)))
            return x.clone() if g is None else g(x)

        return self.State(
            *(x, b, x.clone(), torch.zeros_like(b), tuple(map(first, G)), tuple(G)),
            *(divisor or 1.0, fields, more),
        )

    _lasting = "b", "x"
    _nothing = "x", "ahead", "data"

    def _dual(self, t, s: State, j: int, sigma) -> list:
        """The dual of prior ``j`` as the terms of a sum."""
        g, w = s.transforms[j], s.duals[j]
        prior = self.prior_at(len(self.priors) - len(s.duals) + j, s.k)
        # The dual's own array where PyTorch runs a prior later: nobody may write
        # into the last state's until then, or read it afterwards.
        whole = isinstance(t, _tape.Turn) or all(
            _tape.compiled(p, v) is not None or _tape._facts(p, v) is not None
            for p, v in self._where(s)
        )
        if whole and _differs(g) and _tape.compiled(prior, w.shape) is not None:
            return [(1.0, w), (-1.0, t.prox(prior, w, 1.0 / sigma))]
        return [(1.0, t.split(prior, w, 1.0 / sigma)[1])]

    def _where(self, s: State):
        """The priors, each with the shape of what it is applied to."""
        shapes = [w.shape for w in s.duals]
        if len(self.priors) > len(shapes):
            shapes.insert(0, s.x.shape)
        return zip(self.priors, shapes, strict=True)

    def _image(self, t, s: State):
        """The image, the dual of the data, and those of the priors as ``_dual`` has
        them."""
        sigma = self.value(self.sigma) / s.divisor
        tau = self.value(self.tau) / s.divisor
        keep = 1.0 / (1.0 + sigma)
        ahead = t.normal(s.ahead)
        data = t.sum((sigma * keep, ahead), (keep, s.data), (-sigma * keep, s.b))
        del ahead
        down, duals = [(1.0, s.x), (-tau, data)], []
        for j, g in enumerate(s.transforms):
            duals.append(self._dual(t, s, j, sigma))
            if g is None:
                down += [((-c, tau * sigma), v) for c, v in duals[-1]]
                continue
            u = t.sum(*duals[-1])
            back = t.drop(g, u) if _strained(g) else t.apply(g.H, u)
            down.append((-tau * sigma, back))
        x = t.sum(*down)
        if len(self.priors) > len(s.duals):  # one that has no dual
            x = t.prox(self.prior_at(0, s.k), x, tau)
        return x, data, duals, tau * sigma

    def finish(self, t, s: State) -> dict:
        return {"x": self._image(t, s)[0]}

    def iterate(self, t, s: State) -> dict:
        x, data, duals, both = self._image(t, s)
        fields, further, given = [], [], []
        ahead = t.sum((2.0, x), (-1.0, s.x))
        for g, dual in zip(s.transforms, duals, strict=True):
            if _strained(g):
                v = s.fields[len(fields)]
                fields.append(t.sum((1.0, v), (-both, t.drop(g, t.sum(*dual), True))))
                further.append(t.sum((2.0, fields[-1]), (-1.0, v)))
                image = t.lift(g, ahead, further[-1])
            else:
                image = ahead if g is None else t.apply(g, ahead)
            given.append(t.sum((1.0, image), *dual))
        made = {"x": x, "ahead": ahead, "data": data, "duals": tuple(given)}
        if fields:
            made |= {"fields": tuple(fields), "fields_ahead": tuple(further)}
        return made


def _strained(g) -> bool:
    return type(g) is Strained


def _differs(g) -> bool:
    return isinstance(g, Gradient | Strained)


def _largest(normal, G, b) -> float:
    """The largest eigenvalue of ``A^H A + sum_j G_j^H G_j``, by the image and the
    fields together where there are some."""
    G, shared = [g for g in G if not _strained(g)], [g for g in G if _strained(g)]
    total = _plus(normal, G)
    if not shared:
        # The differences mostly tell, and else a dozen products with all of it.
        bound = above(normal)
        alone, most = _between(0.0, G)[0], _between(bound, G)[1]
        return most if bound and most <= _NEAR * alone else max_eig(total, b)
    if isinstance(normal, LinearOperator):  # a product with the fields takes far longer
        key = "image", tuple(b.shape), b.dtype, b.device
        least, most = _between(kept(normal, key, lambda: top(normal, b)), G + shared)
        if most <= _NEAR * least:
            return most
    parts = [len(g.axes) for g in shared]

    def both(s):
        x, *fields = s.split([1, *parts])
        image, made = total(x[0]), []
        for g, v in zip(shared, fields, strict=True):
            slope = g.gram(x[0], v)
            image = image + slope[0]
            made.append(slope[1:] if len(shared) > 1 else slope)
        if len(shared) == 1:
            made[0][0] = image
            return made[0]
        return torch.cat([image[None], *made])

    like = b.new_zeros(()).expand(1 + sum(parts), *b.shape)  # of no memory
    return max_eig(both, like)


#: The steps may be the root of this shorter than they could be, where that saves the
#: products that would tell.
_NEAR = 1.1


def _between(top: float, G) -> tuple[float, float]:
    """Two numbers between which the largest eigenvalue of ``A^H A + sum_j G_j^H G_j``
    lies, for the largest ``top`` of ``A^H A``: more than of each alone, and less than
    with ``top`` everywhere instead of ``A^H A``.  Periodic differences are the same
    everywhere, so they are a small matrix for each frequency.  Zero and infinity where
    a prior has another transform."""
    each = [g for g in G if g is not None]
    axes = sorted({a for g in each for a in g.axes} if all(map(_differs, each)) else ())
    if not 0 < len(axes) < 5:
        return 0.0, math.inf
    beside = float(len(G) - len(each))  # the image itself
    how = tuple(
        (_strained(g), tuple(axes.index(a) for a in g.axes), g.scales) for g in each
    )
    alone, joint = (_symbol(how, len(axes), v) for v in (0.0, top))
    return beside + max(alone, top), beside + joint


@functools.lru_cache(64)
def _symbol(each, rank: int, top: float) -> float:
    """The largest eigenvalue over the frequencies of ``rank`` axes of the image and the
    fields together: ``each`` prior by whether it has a field, its axes and scales."""
    turn = torch.arange(16 if rank < 4 else 8, dtype=torch.float64)
    turn = torch.polar(torch.ones_like(turn), turn * (2 * math.pi / len(turn))) - 1
    steps = torch.meshgrid(*[turn] * rank, indexing="ij")
    steps = [d.reshape(-1) for d in steps]
    size = 1 + sum(len(axes) for field, axes, _ in each if field)
    rows, at = [], 1
    for field, axes, scales in each:
        d = [s * steps[a] for a, s in zip(axes, scales, strict=True)]
        one = torch.ones_like(d[0])
        for k, dk in enumerate(d):
            rows.append({0: dk, at + k: one} if field else {0: dk})
        if field:  # ``Strained``
            rows += [{at + k: dk} for k, dk in enumerate(d)]
            for k, m in itertools.combinations(range(len(d)), 2):
                half = math.sqrt(0.5)
                rows.append({at + m: half * d[k], at + k: half * d[m]})
            at += len(d)
    M = steps[0].new_zeros(len(steps[0]), len(rows) + 1, size)
    for i, row in enumerate(rows):
        for j, v in row.items():
            M[:, i, j] = v
    M[:, -1, 0] = math.sqrt(top)
    return float(torch.linalg.eigvalsh(M.mH @ M)[:, -1].max())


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
