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

import copy
import dataclasses
import functools
import math
import sys

import torch
from torch import nn

from . import _native, _parts, _stream, _tape, _turns
from ._autograd import Once, apart, images_only, live, tracked, transposing
from ._blocks import ProximalBlock, _learns
from ._carried import within
from ._linop import LinearOperator
from ._real import norm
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
        if self.anderson > _native._Mixing.MOST:
            raise ValueError(f"anderson: at most {_native._Mixing.MOST} states")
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
            return self._whole(normal, b, x0)
        return _each(self._whole, scans, b, x0)

    def _whole(self, normal, b, x0) -> torch.Tensor:
        """The image, found a few places after others where the readout leaves them
        apart (``_parts.py``): each part stops by itself."""
        block = self.block.settled() if hasattr(self.block, "settled") else self.block
        x = _parts.solved(self, [block], normal, b, x0, self.iters, self.tol)
        return self._run(normal, b, x0) if x is None else x

    _solves = True

    def _with(self, priors, divisor, tol: float) -> FixedPoint:
        other = copy.copy(self)
        other._modules = dict(self._modules)
        (other.block,) = _parts.others([self.block.settled()], priors, divisor)
        other.tol, other.iterations, other.backward_iterations = tol, 0, 0
        return other

    def _keeps(self, parts, few) -> bool:
        return True  # one step

    def _rather_whole(self, parts) -> bool:
        return False

    def _seen(self, few: FixedPoint) -> None:
        self.iterations = max(self.iterations, few.iterations)
        self.backward_iterations = max(
            self.backward_iterations, few.backward_iterations
        )

    def _run(self, normal, b, x0) -> torch.Tensor:
        block = self.block.settled() if hasattr(self.block, "settled") else self.block
        learns = _learns(block) or tracked(b)
        learns = learns or not isinstance(normal, LinearOperator) or live(normal)
        learns = learns and torch.is_grad_enabled()
        # All the steps, and only the image is wanted.
        image = not learns and self.tol == 0 and self.anderson < 2
        with torch.no_grad():
            state = first = block.start(normal, b, x0)
            names = [n for n in _fields(state) if n != "b"]
            count = done = 0
            stopped = False
            if isinstance(block, ProximalBlock):
                state, done, stopped = _turns.run(
                    *(lambda k: block, state, normal, self.iters),
                    theirs=(b, x0),
                    still=self.tol,
                    mixing=self._mixing(),
                    less=False if image else None,
                    zero=x0 is None,
                )
            if done:
                # The settings are those of every step.
                state = _with(first, names, _tensors(state, names))
            del first  # nobody else has its arrays
            left = 0 if done and stopped else self.iters - done
            if left and self._measured(block, state, normal):
                given, state = [state], None  # the arrays are the steps' own
                state, count = self._measuring(block, given, normal, (b, x0), left)
                left = 0

            mixing = self._mixing()

            def step(values):
                old = _with(state, names, values)
                if mixing is None or not isinstance(block, ProximalBlock):
                    return _tensors(block(old, normal), names)
                # What is mixed is compared with, the rest is the step's to use.
                return _tensors(block._advance(old, normal, False, (b, x0)), names)

            point = _tensors(state, names)
            if left:
                how = left, self.tol, mixing, _leading(block, state, names)
                state = _with(state, names, [t.new_empty(0) for t in point])
                point, count = _iterate(step, point, *how)
        self.iterations = max(self.iterations, done + count)
        if not learns:
            return block.output(_with(state, names, point))

        # One step more, recorded, from arrays that begin a graph of their own.
        # Through ``start`` once more, for what that computes from ``b``.
        state = dataclasses.replace(state, b=b)
        if hasattr(block, "recorded"):
            state = block.recorded(state, self.backward_tol)
        begin = _Begin.apply(torch.zeros((), requires_grad=True), *point)
        # Of those that all others follow from: the rest are the step's to use.
        lead = _leading(block, state, names)
        begin = [t if i in lead else point[i] for i, t in enumerate(begin)]
        state = _with(state, names, begin)
        del point
        if done + count and isinstance(block, ProximalBlock):  # nobody else has these
            # Of the last state only the image is read, and a graph needs no more.
            image = type(block).output is ProximalBlock.output
            how = {"reads": ("x",) if image else None}
            with _stream.one_step():
                made = block._advance(state, normal, False, (b, x0), **how)
        else:
            made = block(state, normal)
        made = _tensors(made, names)
        if any(t.requires_grad for t in made):
            made = _Implicit.apply(self, begin, made, b.grad_fn, *made)
        return block.output(_with(state, names, made))

    def _mixing(self):
        """What makes the ``_native.Mixing`` of some arrays, or None."""
        if self.anderson < 2:
            return None
        return lambda arrays: _native.Mixing(self.anderson, arrays)

    def _measured(self, block, state, normal) -> bool:
        """Whether a step says how far it went."""
        measures = getattr(block, "measures", False) and self.anderson < 2
        return measures and block._measured(state, normal)

    def _measuring(self, block, given, normal, theirs, iters: int):
        """The state at the fixed point and the steps, where they say how far they
        went: nobody needs the state before one, and each works in the arrays of the
        last.  ``given``: a list with the first state, which is empty then."""
        count, state = 0, given.pop()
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


class _Give(torch.autograd.Function):
    """Hands the gradients in ``given`` to a recorded step, which then is the only one
    that has them."""

    @staticmethod
    def forward(ctx, given, *made):
        ctx.given = given
        return torch.zeros(())

    @staticmethod
    def backward(ctx, _):
        return None, *ctx.given.pop()


class _Sole(Once):
    """Counts the references to a gradient that nobody else has."""

    @staticmethod
    def forward(ctx, found, x):
        ctx.found = found
        return x.view_as(x)

    @staticmethod
    def backward(ctx, *grads):
        ctx.found += _held(grads)
        return None, None


@functools.cache
def _sole() -> int:
    found: list[int] = []
    with torch.enable_grad():
        x = torch.ones(1, requires_grad=True)
        torch.autograd.grad(_Sole.apply(found, x).square(), x, allow_unused=True)
    return found[0]


class _Implicit(Once):
    """The state after the recorded step: its gradient takes in what every step
    before it would have added."""

    @staticmethod
    def forward(ctx, owner, begin, recorded, source, *made):
        ctx.set_materialize_grads(False)
        ctx.owner, ctx.source = owner, source
        # Where a gradient enters and leaves the step, without the arrays there.
        edge = torch.autograd.graph.get_gradient_edge
        ctx.begin = [edge(t) if t.requires_grad else None for t in begin]
        ctx.recorded = [edge(t) if t.requires_grad else None for t in recorded]
        ctx.given = []
        with torch.enable_grad():
            ctx.root = edge(_Give.apply(ctx.given, *recorded))
        return tuple(t.view_as(t) for t in made)

    @staticmethod
    def backward(ctx, *grads):
        held = zip(grads, _held(grads), strict=True)
        ours = [g is not None and n == _sole() and _tape.alone(g) for g, n in held]
        owner, begin = ctx.owner, ctx.begin

        def pull(values):
            """What a gradient by the state after a step is before it.  The list is
            empty then, and the step may use the memory of arrays that nobody else
            holds."""
            pairs = zip(values, ctx.recorded, strict=True)
            some = [None if at is None else t for t, at in pairs]
            values.clear()
            if all(t is None for t in some):
                return [None] * len(begin)
            ctx.given.append(some)
            del some
            one = torch.ones(())
            how = {"retain_graph": True, "allow_unused": True}
            into = [at for at in begin if at is not None]
            made = iter(torch.autograd.grad([ctx.root], into, [one], **how))
            return [None if at is None else next(made) for at in begin]

        mixing = owner._mixing()

        def rest(d, total, iters, tol):
            """The terms that are left, all in C++ where the step is one list."""
            found, how = None, (iters, tol, mixing)
            if _tape.one_list(ctx.recorded, begin) is not None:
                every = [None if t is None else t.back() for t in total]
                how = d, every, *how
                found = _tape.iterated(ctx.recorded, begin, ctx.source, *how)
                how = how[2:]
            return _mixed(pull, d, total, *how) if found is None and mixing else found

        iters, tol = owner.backward_iters, owner.backward_tol
        found = None
        if iters > 0 and not mixing:
            how = ctx.recorded, begin, ctx.source, grads, iters, tol
            found = _tape.settled(*how)
        total, count = found or _summed(pull, grads, ours, iters, tol, rest)
        owner.backward_iterations = max(owner.backward_iterations, count)
        total = _tape.last(ctx.recorded, begin, total)
        return (None, None, None, None, *total)

    absent = True

    @staticmethod
    def jvp(ctx, _owner, _begin, _recorded, _source, *moved):
        """``v = d + J v`` for the change ``d`` that the data make in one step."""
        owner, begin = ctx.owner, [at for at in ctx.begin if at is not None]
        # The gradient of a step along zeros, whose own gradient is J v.
        device = next(v.device for v in moved if v is not None)
        with transposing(), torch.enable_grad():
            along = [
                (
                    None
                    if at is None
                    else torch.zeros(
                        like[0], dtype=like[1], device=device, requires_grad=True
                    )
                )
                for at, like in zip(ctx.recorded, ctx.shaped[4:], strict=True)
            ]
            pulled = torch.autograd.grad(
                [at for at in ctx.recorded if at is not None],
                begin,
                [w for w in along if w is not None],
                create_graph=True,
                allow_unused=True,
            )
        pulled = iter(pulled)
        pulled = [None if at is None else next(pulled) for at in ctx.begin]

        def push(values):
            """What a change of the state is after a step.  The list is empty then."""
            kept = [
                (g, v)
                for g, v in zip(pulled, values, strict=True)
                if g is not None and g.requires_grad and v is not None
            ]
            values.clear()
            if not kept:
                return [None] * len(along)
            some = [w for w in along if w is not None]
            how = {"retain_graph": True, "allow_unused": True}
            made, d = zip(*kept, strict=True)
            made = iter(torch.autograd.grad(made, some, d, **how))
            return [None if w is None else next(made) for w in along]

        mixing = owner._mixing()

        def rest(d, total, iters, tol):
            return _mixed(push, d, total, iters, tol, mixing) if mixing else None

        iters, tol = owner.backward_iters, owner.backward_tol
        total, count = _summed(push, moved, [False] * len(moved), iters, tol, rest)
        owner.backward_iterations = max(owner.backward_iterations, count)
        return tuple(total)


def _held(arrays) -> list[int]:
    """How often Python refers to each."""
    return [sys.getrefcount(t) for t in arrays]


def _summed(pull, grads, ours, iters: int, tol: float, rest):
    """``v = g + J^T v`` for the gradients ``g`` and ``J^T = pull``, and the steps
    taken: ``J^T`` is linear, so a step is taken of what the last one added, and
    ``v`` is the sum of all.  That gets smaller, so a linear solve in the step needs
    fewer digits of it each time, and there is no older ``v`` to compare with.
    ``rest(d, v, steps, tol)`` may go on by itself, from the step where the same
    arrays take part as before it: ADMM's image depends on the duals, and is itself
    only where the next solve starts.  ``ours``: nobody else has that gradient."""
    size = whole = _norm([g for g in grads if g is not None])
    total = [None if g is None else _Waiting(g) for g in grads]
    new = [None if t is None else t.back() for t in total]
    count, taking, own = 0, None, set()
    for count in range(1, iters + 1):  # noqa: B007
        # A tenth of what is still allowed for ``v``, and no solve so loose that the
        # steps would not get smaller as they should.
        digits = min(0.1 * tol * whole / size, 0.01) if size > 0 else 0.0
        with within(digits), images_only():
            now = [d is not None for d in new]
            if rest is not None and now == taking:
                found, rest = rest(new, total, iters - count + 1, tol), None
                if found is not None:
                    return found[0], count - 1 + found[1]
            taking, new = now, pull(new)
        for i, g in enumerate(grads if count == 1 else ()):
            if ours[i] and total[i].host is not None:  # its values wait there
                g.untyped_storage().resize_(0)
        square = 0.0
        for i, d in enumerate(new):
            t = None if total[i] is None else total[i].back()
            if d is not None:
                if t is None:
                    t = d.clone()
                else:
                    t = t.add_(d) if i in own else t + d
                own.add(i)
                total[i] = _Waiting(t)
            if t is not None:
                square += _norm([t]) ** 2
            del t
        size, whole = _norm([d for d in new if d is not None]), math.sqrt(square)
        if size <= tol * whole:
            break
        del d
    return [None if t is None else t.back() for t in total], count


def _mixed(pull, d, total, iters: int, tol: float, mixing):
    """``total`` with the terms after ``d`` added, as ``v = d + J^T v`` less ``d``, and
    the steps taken."""
    moving = [i for i, t in enumerate(d) if t is not None]
    start = [d[i] for i in moving]
    first = [_Waiting(t) for t in start]
    d.clear()

    def step(v):
        out = [None] * len(total)
        for i in reversed(moving):
            out[i] = v.pop()
        new = pull(out)
        return [new[i].add(t.back()) for i, t in zip(moving, first, strict=True)]

    # The solves in a step need a tenth of what the last one was off by.
    v, count = _anderson(step, start, iters, tol, mixing, loose=True)
    total = [None if t is None else t.back() for t in total]
    for i, t, d in zip(moving, v, first, strict=True):
        total[i] = t.sub(d.back()).add_(total[i])
    return total, count


class _Waiting:
    """An array that is wanted again after a step: a large one of a card waits in host
    memory, where a step needs all there is."""

    def __init__(self, t: torch.Tensor) -> None:
        self.host, self.device = _stream.aside(t), t.device
        self.t = t if self.host is None else None
        # One more reference to its memory, so that no step takes it for its own.
        self.more = None if self.t is None else t.view(t.shape)

    @property
    def there(self) -> torch.Tensor:
        """The array where it is."""
        return self.t if self.host is None else self.host

    def back(self) -> torch.Tensor:
        """Its values: in memory of their own only if it was away."""
        if self.host is None:
            return self.t.view(self.t.shape)
        return _stream.fetched(self.host, self.device)


def _leading(block, state, names) -> list[int]:
    """Of the arrays ``_tensors(state, names)`` those that all others follow from."""
    follow = block._follow(state) if isinstance(block, ProximalBlock) else ()
    at, out = 0, []
    for name in names:
        count = len(_tensors(state, [name]))
        out += [] if name in follow else range(at, at + count)
        at += count
    return out


def _norm(values) -> float:
    return math.sqrt(sum(norm(v) ** 2 for v in values))


def _moved(new, old) -> float:
    return math.hypot(*(_norm([a - b]) for a, b in zip(new, old, strict=True)))


def _iterate(step, values, iters: int, tol: float, mixing, of=None):
    """``values`` after ``values = step(values)`` until they move by less than
    ``tol`` of their norm, and how often that was.  The list is empty then: who gave
    the arrays holds them no more."""
    if mixing is not None:
        return _anderson(step, values, iters, tol, mixing, of)
    count, given, values = 0, values, list(values)
    given.clear()
    for count in range(1, iters + 1):  # noqa: B007
        new = step(values)
        done = tol > 0 and _moved(new, values) <= tol * _norm(new)
        values = new
        if done:
            break
    return values, count


def _anderson(step, x, iters: int, tol: float, mixing, of=None, loose=False):
    """Anderson acceleration (``mix`` in runtime/layers.h) of a step that Python has to
    run.  ``of``: the places of the arrays that all others follow from, which are those
    of the last step.  ``loose``: the solves in a step need a tenth of what the last one
    was off by."""
    of = range(len(x)) if of is None else of
    given, x = x, list(x)
    given.clear()
    # Written into, so nobody else's: the step has them, or a copy if they are away.
    before = [_Waiting(x[i].clone()) for i in of]
    mixed, count = mixing([x[i] for i in of]), 0
    digits = 0.01 if loose else 0.0
    for count in range(1, iters + 1):  # noqa: B007
        for i, t in zip(of, before, strict=True):
            x[i] = t.back()
        with within(digits):
            x = list(step(x))
        if mixed([x[i] for i in of], [t.there for t in before], tol):
            break
        digits = min(0.1 * mixed.off, 0.01) if loose else 0.0
    else:
        for i, t in zip(of, before, strict=True):
            x[i] = t.back()
    mixed.close()
    return x, count
