"""Deep equilibrium: a block run until nothing moves, with the gradient of the
point where it stops.

After bartorch's ``FixedPoint`` (``src/bartorch/optim/_fixed_point.py``).  The
fixed point is ``s = f(s, p)`` for the state ``s`` of a block and everything ``p``
that is learned, and a gradient ``g`` by ``s`` becomes one by ``p`` through ``v = g
+ (df/ds)^T v``: another fixed point, of the gradient of one step.  Different
here: one step is recorded instead of two; the arrays of a state stay apart, so
nothing is copied into one vector; ADMM's gradient solves its linear systems to
the end, whatever its steps do; and both iterations may be accelerated.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from . import _tape, _turns
from ._autograd import apart, live, tracked
from ._blocks import ProximalBlock
from ._linop import LinearOperator
from ._unrolled import _each, _fields, _scans, _tensors, _with

__all__ = ["FixedPoint"]


class FixedPoint(nn.Module):
    """``block`` run to its fixed point: a deep equilibrium model.

    ``block`` is a proximal step (``mr.ISTBlock``, ``mr.ADMMBlock``,
    ``mr.PRIDUBlock``, or a ``mr.ProximalBlock`` of one's own) with any prior,
    learned networks included::

        model = mr.FixedPoint(mr.ADMMBlock(mr.priors.ImplicitPrior(net)))
        image = model(A.N, A.H(y))
        loss(image).backward()          # trains net

    It stops when a step changes the state by less than ``tol`` of its norm, or
    after ``iters`` steps, and records nothing on the way.  The gradient is that of
    the point, however it was reached: it iterates the gradient of one step in
    the same way, up to ``backward_iters`` times and to ``backward_tol`` (those
    of the forward iteration by default).  Memory is that of one recorded step.
    ``iterations`` and ``backward_iterations`` say how many the last ones took.

    A batch is solved scan by scan, as by ``mr.Unrolled``, each until it stops
    moving; the counts are then those of the slowest scan.

    ``anderson=m`` mixes the last ``m`` states (Anderson acceleration), which
    takes fewer steps and ``2 m`` states of memory.

    The step has to be the same map every time.  Random shifts of a prior are
    left out, and one whose level follows a list has the last one of it.  FISTA,
    whose momentum grows, several ``rho`` and a prior that asks for the index of
    the step are refused.  A fixed point has to exist as well: with a network it
    does if that does not expand (a ``rho`` large enough, spectral normalisation).
    """

    def __init__(
        self,
        block: nn.Module,
        iters: int = 100,
        tol: float = 1e-4,
        *,
        backward_iters: int | None = None,
        backward_tol: float | None = None,
        anderson: int = 0,
    ) -> None:
        super().__init__()
        if not getattr(block, "stationary", False):
            raise ValueError(
                f"the steps of this {type(block).__name__} are different maps "
                "(momentum, several rho, or a prior that is given the index of the "
                "step), which have no fixed point; mr.ISTBlock and mr.ADMMBlock with "
                "one rho do.  A block of your own says so with `stationary = True`"
            )
        self.block = block
        self.iters, self.tol = int(iters), float(tol)
        self.backward_iters = self.iters if backward_iters is None else backward_iters
        self.backward_tol = self.tol if backward_tol is None else float(backward_tol)
        self.anderson = int(anderson)
        self.iterations = self.backward_iterations = 0

    @apart
    def forward(
        self, normal, b: torch.Tensor, x0: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The image at the fixed point, for ``normal = A.N`` and ``b = A.H(y)``,
        looked for from zero or from ``x0``."""
        self.iterations = self.backward_iterations = 0
        scans = _scans(normal, b)
        if scans is None:
            return self._one(normal, b, x0)
        return _each(self._one, scans, b, x0)

    def _one(self, normal, b, x0):
        block = self.block.settled() if hasattr(self.block, "settled") else self.block
        with torch.no_grad():
            state = first = block.start(normal, b, x0)
            names = [n for n in _fields(state) if n != "b"]
            count = done = 0
            if self.anderson < 2 and isinstance(block, ProximalBlock):
                state, done, stopped = _turns.run(
                    *(lambda k: block, state, normal, self.iters),
                    theirs=(b, x0),
                    still=self.tol,
                )

            def step(values):
                new = block(_with(state, names, values), normal)
                return _tensors(new, names)

            point = _tensors(state, names)
            state = first  # its settings are those of every step
            if done < self.iters and not (done and stopped):
                how = self.iters - done, self.tol, self.anderson
                point, count = _iterate(step, point, *how)
        self.iterations = max(self.iterations, done + count)
        learns = any(p.requires_grad for p in block.parameters()) or tracked(b)
        moves = not isinstance(normal, LinearOperator) or live(normal)
        if not (torch.is_grad_enabled() and (learns or moves)):
            return block.output(_with(state, names, point))

        # One step more, recorded, from arrays that begin a graph of their own.
        # Through ``start`` once more, for what that computes from ``b``.
        state = dataclasses.replace(state, b=b)
        if hasattr(block, "recorded"):
            state = block.recorded(state, self.backward_tol)
        begin = _Begin.apply(torch.zeros((), requires_grad=True), *point)
        made = _tensors(block(_with(state, names, begin), normal), names)
        if any(t.requires_grad for t in made):
            made = _Implicit.apply(self, begin, made, b.grad_fn, *made)
        return block.output(_with(state, names, made))


class _Begin(torch.autograd.Function):
    """Arrays that a gradient can be asked for, and that keep none."""

    @staticmethod
    def forward(ctx, _, *values):
        ctx.count = 1 + len(values)
        ctx.set_materialize_grads(False)
        return tuple(v.view_as(v) for v in values)

    @staticmethod
    def backward(ctx, *grads):
        return (None,) * ctx.count


class _Implicit(torch.autograd.Function):
    """The state after the recorded step: its gradient takes in what every step
    before it would have added."""

    @staticmethod
    def forward(ctx, owner, begin, recorded, source, *made):
        ctx.set_materialize_grads(False)
        ctx.owner, ctx.begin, ctx.recorded = owner, begin, recorded
        ctx.source = source
        return tuple(t.view_as(t) for t in made)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        owner, begin = ctx.owner, ctx.begin
        on = [i for i, t in enumerate(ctx.recorded) if t.requires_grad]

        def pull(values):
            """What a gradient by the state after a step is before it."""
            some = [i for i in on if values[i] is not None]
            if not some:
                return [None] * len(begin)
            return torch.autograd.grad(
                [ctx.recorded[i] for i in some],
                begin,
                [values[i] for i in some],
                retain_graph=True,
                allow_unused=True,
            )

        def with_grads(v):
            return [
                g if h is None else h if g is None else g + h
                for g, h in zip(grads, v, strict=True)
            ]

        # Which arrays take part shows after a few steps: ADMM's image depends
        # on the duals, and is itself only where the next solve starts.
        v, taking = pull(grads), None
        while taking != (now := [t is not None for t in v]):
            v, taking = pull(with_grads(v)), now
        moving = [i for i, t in enumerate(v) if t is not None]
        if moving:

            def spread(some):
                out = [None] * len(begin)
                for i, t in zip(moving, some, strict=True):
                    out[i] = t
                return out

            def step(some):
                new = pull(with_grads(spread(some)))
                return [new[i] for i in moving]

            how = owner.backward_iters, owner.backward_tol
            found = None
            if owner.anderson < 2 and how[0]:
                found = _tape.iterated(ctx.recorded, begin, ctx.source, grads, v, *how)
            if found is None:
                some, count = _iterate(
                    step, [v[i] for i in moving], *how, owner.anderson
                )
                found = spread(some), count
            v, count = found
            owner.backward_iterations = max(owner.backward_iterations, count)
        return (None, None, None, None, *with_grads(v))


def _norm(values) -> float:
    return math.sqrt(sum(float(torch.linalg.vector_norm(v)) ** 2 for v in values))


def _moved(new, old) -> float:
    return _norm([a - b for a, b in zip(new, old, strict=True)])


def _iterate(step, values, iters: int, tol: float, anderson: int):
    """``values`` after ``values = step(values)`` until they move by less than
    ``tol`` of their norm, and how often that was."""
    if anderson > 1:
        return _anderson(step, values, iters, tol, anderson)
    count = 0
    for count in range(1, iters + 1):  # noqa: B007
        new = step(values)
        done = tol > 0 and _moved(new, values) <= tol * _norm(new)
        values = new
        if done:
            break
    return values, count


def _anderson(step, x, iters: int, tol: float, m: int):
    """Anderson acceleration: the next point is the mean of the last ``m`` images
    whose weights, of sum one, make the mean of their residuals smallest.  As in
    the tutorial of Kolter, Duvenaud and Johnson on implicit layers
    (http://implicit-layers-tutorial.org, chapter 4), with the ridge on the scale
    of the residuals."""
    images, residuals, count = [], [], 0
    gram = torch.zeros(m, m, dtype=torch.float64)
    for count in range(1, iters + 1):  # noqa: B007
        fx = step(x)
        r = [a - b for a, b in zip(fx, x, strict=True)]
        if tol > 0 and _norm(r) <= tol * _norm(fx):
            return fx, count
        at = (count - 1) % m
        if len(images) < m:
            images.append(fx)
            residuals.append(r)
        else:
            images[at], residuals[at] = fx, r
        n = len(images)
        for k, other in enumerate(residuals):
            dot = sum(
                float(torch.linalg.vecdot(a.flatten(), b.flatten()).real)
                for a, b in zip(r, other, strict=True)
            )
            gram[at, k] = gram[k, at] = dot
        G = gram[:n, :n]
        ridge = 1e-8 * G.diagonal().max().clamp(min=1e-300) * torch.eye(n)
        w = torch.linalg.solve(G + ridge, torch.ones(n, dtype=torch.float64))
        w = (w / w.sum()).tolist()
        x = [sum(c * v for c, v in zip(w, parts, strict=True)) for parts in zip(*images, strict=True)]  # fmt: skip # noqa: E501
    return x, count
