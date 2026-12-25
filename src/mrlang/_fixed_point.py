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

from . import _stream, _tape, _turns
from ._autograd import apart, images_only, live, tracked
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
    takes fewer steps and ``2 m`` states of memory, of ADMM one image each: in host
    memory, for large images of a card.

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
            stopped = False
            if self.anderson < 2 and isinstance(block, ProximalBlock):
                state, done, stopped = _turns.run(
                    *(lambda k: block, state, normal, self.iters),
                    theirs=(b, x0),
                    still=self.tol,
                )
            if done:
                # The settings are those of every step.
                state = _with(first, names, _tensors(state, names))
            del first  # nobody else has its arrays
            left = 0 if done and stopped else self.iters - done
            if left and self._measured(block, state, normal):
                state, count = self._measuring(block, state, normal, (b, x0), left)
                left = 0

            def step(values):
                new = block(_with(state, names, values), normal)
                return _tensors(new, names)

            point = _tensors(state, names)
            if left:
                how = left, self.tol, self.anderson, _leading(block, state, names)
                state = _with(state, names, [t.new_empty(0) for t in point])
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

    def _measured(self, block, state, normal) -> bool:
        """Whether a step says how far it went."""
        measures = getattr(block, "measures", False) and self.anderson < 2
        return measures and block._measured(state, normal)

    def _measuring(self, block, state, normal, theirs, iters: int):
        """The state at the fixed point and the steps, where they say how far they
        went: nobody needs the state before one, and each works in the arrays of the
        last."""
        count = 0
        for count in range(1, iters + 1):  # noqa: B007
            far = [0.0, 0.0]
            state = block._advance(state, normal, False, theirs, far)
            if far[0] <= self.tol**2 * far[1]:
                break
        return state, count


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
        ctx.owner, ctx.source = owner, source
        # Where a gradient enters and leaves the step, without the arrays there.
        edge = torch.autograd.graph.get_gradient_edge
        ctx.begin = [edge(t) for t in begin]
        ctx.recorded = [edge(t) if t.requires_grad else None for t in recorded]
        return tuple(t.view_as(t) for t in made)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        owner, begin = ctx.owner, ctx.begin
        on = [i for i, at in enumerate(ctx.recorded) if at is not None]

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

        iters, tol = owner.backward_iters, owner.backward_tol
        if owner.anderson < 2:

            def rest(*how):
                """The terms that are left, all in C++ where the step is one list."""
                return _tape.iterated(ctx.recorded, begin, ctx.source, *how)

            total, count = _summed(pull, grads, iters, tol, rest)
            owner.backward_iterations = max(owner.backward_iterations, count)
            return (None, None, None, None, *total)

        # Which arrays take part shows after a few steps: ADMM's image depends
        # on the duals, and is itself only where the next solve starts.
        v, taking = pull(grads), None
        while taking != (now := [t is not None for t in v]):
            v, taking = pull(with_grads(v)), now
        moving = [i for i, t in enumerate(v) if t is not None]
        if not moving:
            return (None, None, None, None, *with_grads(v))

        def spread(some):
            out = [None] * len(begin)
            for i, t in zip(moving, some, strict=True):
                out[i] = t
            return out

        def step(some):
            with images_only():
                new = pull(with_grads(spread(some)))
            return [new[i] for i in moving]

        start, v = [v[i] for i in moving], None
        some, count = _anderson(step, start, iters, tol, owner.anderson, loose=True)
        v = spread(some)
        owner.backward_iterations = max(owner.backward_iterations, count)
        return (None, None, None, None, *with_grads(v))


def _summed(pull, grads, iters: int, tol: float, rest):
    """``v = g + J^T v`` for the gradients ``g`` and ``J^T = pull``, and the steps
    taken: ``J^T`` is linear, so a step is taken of what the last one added, and
    ``v`` is the sum of all.  That gets smaller, so a linear solve in the step needs
    fewer digits of it each time, and there is no older ``v`` to compare with.
    ``rest(d, v, steps, tol)`` may go on by itself, from the step where the same
    arrays take part as before it: ADMM's image depends on the duals, and is itself
    only where the next solve starts."""
    total, new, count, taking = list(grads), list(grads), 0, None
    size = whole = _norm([g for g in grads if g is not None])
    for count in range(1, iters + 1):  # noqa: B007
        # A tenth of what is still allowed for ``v``, and no solve so loose that the
        # steps would not get smaller as they should.
        digits = min(0.1 * tol * whole / size, 0.01) if size > 0 else 0.0
        with _tape.within(digits), images_only():
            now = [d is not None for d in new]
            if rest is not None and now == taking:
                found, rest = rest(new, total, iters - count + 1, tol), None
                if found is not None:
                    return found[0], count - 1 + found[1]
            taking, new = now, pull(new)
        for i, d in enumerate(new):
            if d is None:
                continue
            if total[i] is None:  # its own array: ``new`` is read once more
                total[i] = d.clone()
            else:  # the gradients that came are not ours to write into
                own = total[i] is not grads[i]
                total[i] = total[i].add_(d) if own else total[i] + d
        size = _norm([d for d in new if d is not None])
        whole = _norm([t for t in total if t is not None])
        if size <= tol * whole:
            break
    return total, count


def _leading(block, state, names) -> list[int] | None:
    """Of the arrays ``_tensors(state, names)`` those that all others follow from."""
    follow = getattr(block, "_follow", ())
    at, out = 0, []
    for name in names:
        count = len(_tensors(state, [name]))
        out += [] if name in follow else range(at, at + count)
        at += count
    return out


def _norm(values) -> float:
    return math.sqrt(sum(float(torch.linalg.vector_norm(v)) ** 2 for v in values))


def _moved(new, old) -> float:
    return math.hypot(*(_norm([a - b]) for a, b in zip(new, old, strict=True)))


def _iterate(step, values, iters: int, tol: float, anderson: int, of=None):
    """``values`` after ``values = step(values)`` until they move by less than
    ``tol`` of their norm, and how often that was.  The list is empty then: who gave
    the arrays holds them no more."""
    if anderson > 1:
        return _anderson(step, values, iters, tol, anderson, of)
    count, given, values = 0, values, list(values)
    given.clear()
    for count in range(1, iters + 1):  # noqa: B007
        new = step(values)
        done = tol > 0 and _moved(new, values) <= tol * _norm(new)
        values = new
        if done:
            break
    return values, count


def _anderson(step, x, iters: int, tol: float, m: int, of=None, loose=False):
    """Anderson acceleration: the next point is the mean of the last ``m`` images
    whose weights, of sum one, make the mean of their residuals smallest.  As in
    the tutorial of Kolter, Duvenaud and Johnson on implicit layers
    (http://implicit-layers-tutorial.org, chapter 4), with the ridge on the scale
    of the residuals.  ``of``: the places of the arrays that all others follow from,
    which are those of the last step.  Large images of a card wait in host memory.
    ``loose``: the solves in a step need a tenth of what the last one was off by."""
    of = range(len(x)) if of is None else of
    images, residuals, count = [None] * m, [None] * m, 0
    given, x = x, list(x)
    given.clear()
    digits = 0.01 if loose else 0.0
    gram = torch.zeros(m, m, dtype=torch.float64)
    for count in range(1, iters + 1):  # noqa: B007
        with _tape.within(digits):
            fx = step(x)
        r = [fx[i] - x[i] for i in of]
        x = None
        off, whole = _norm(r), _norm([fx[i] for i in of])
        if tol > 0 and off <= tol * whole:
            return fx, count
        digits = min(0.1 * off / whole, 0.01) if loose and whole > 0 else 0.0
        at, n = (count - 1) % m, min(count, m)
        images[at] = [_Waiting(fx[i]) for i in of]
        residuals[at] = [_Waiting(t) for t in r]
        for k in range(n):
            dot = 0.0
            for a, b in zip(r, r if k == at else residuals[k], strict=True):
                b = b if k == at else b.back()
                dot += float(torch.linalg.vecdot(a.flatten(), b.flatten()).real)
            gram[at, k] = gram[k, at] = dot
        del r, a, b
        G = gram[:n, :n]
        ridge = 1e-8 * G.diagonal().max().clamp(min=1e-300) * torch.eye(n)
        w = torch.linalg.solve(G + ridge, torch.ones(n, dtype=torch.float64))
        w = (w / w.sum()).tolist()
        x = list(fx)
        del fx
        for j, i in enumerate(of):
            x[i] = w[at] * x[i]
            for k in range(n):
                if k != at:
                    x[i].add_(images[k][j].back(), alpha=w[k])
    return x, count


class _Waiting:
    """An array that is wanted again after a few steps."""

    def __init__(self, t: torch.Tensor) -> None:
        self.host, self.device = _stream.aside(t), t.device
        self.t = t if self.host is None else None

    def back(self) -> torch.Tensor:
        if self.host is None:
            return self.t
        return _stream.fetched(self.host, self.device)
