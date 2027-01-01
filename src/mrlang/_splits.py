"""ADMM as a list of operations: one iteration is that of ``mr.ADMMBlock``, described
here once, and C++ runs it again and again (``Rows`` in runtime/common/schedule.h)."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Sequence

import torch

from . import _loops, _native, _tape
from ._blocks import ADMMBlock
from ._field import Strained
from ._linop import Gradient
from ._loops import launched
from ._turns import Arrays
from .priors import TotalGeneralizedVariation, TotalVariation


@dataclasses.dataclass(frozen=True)
class _State(ADMMBlock.State):
    #: Where the residuals are wanted: the sums of the G^H z and of the G^H u
    sums: tuple = ()


class _Iteration:
    """One iteration of ``ADMMBlock``, with numbers for its settings."""

    iterate, _solve, _duals = ADMMBlock.iterate, ADMMBlock._solve, ADMMBlock._duals
    _move, _alone = staticmethod(ADMMBlock._move), False

    def __init__(self, priors, G, linear, alpha: float, measured: bool) -> None:
        self.priors, self.G, self.linear = priors, G, linear
        self.alpha, self.measured, self._varies = alpha, measured, False
        self.rho = 1.0  # of the step that is described
        self.domain = None
        self.pairs = False  # see ``_tape.Native``

    def prior_at(self, j: int, _k: int):
        return self.priors[j]

    def value(self, v):
        return v

    def _rho(self, _k: int) -> float:
        return self.rho

    def _one(self, prior, shape) -> bool:
        if self.measured:
            return False
        return _tape.compiled(prior, shape, self.pairs) is not None

    def start(self, b) -> _State:
        """The state that a step begins with, but for its arrays."""
        shapes = [tuple(b.shape if g is None else g.oshape) for g in self.G]
        pairs = list(zip(self.priors, shapes, strict=True))
        one = [self._one(p, s) for p, s in pairs]
        w, z = (
            tuple(
                b.new_empty(1).expand(s)
                for s, o in zip(shapes, one, strict=True)
                if o == on
            )  # fmt: skip # noqa: E501
            for on in (True, False)
        )
        v = tuple(
            b.new_empty(1).expand(len(g.axes), *b.shape)
            for g in self.G
            if type(g) is Strained
        )
        sums = (b, b) if self.measured else ()
        return _State(b, b, w, z, z, self.linear, b, fields=v, sums=sums)

    def described(self, normal, state, plans, old: float, new: float, alpha: float):
        """The plan of a step that takes rho from ``old`` to ``new``, its scalars, the
        arrays that no step changes, and the priors that Python runs."""
        arrays = Arrays(state)
        t = _tape.Turn(
            normal, state.b, plans, [v.shape for v in arrays.of(state)], self.domain
        )
        t.waits, t.pairs = self._varies, self.pairs
        if self._varies:
            old, new = _tape.Moving(old), _tape.Moving(new)
        after = tuple((j, p, old) for j, p in enumerate(self.priors) if self._has(j))
        before = dataclasses.replace(state, rho=old, after=after)
        before = arrays.put(before, t.state)
        self.rho, given = new, self.alpha
        self.alpha = alpha
        try:
            made = (self._measured if self.measured else self.iterate)(t, before)
        finally:
            self.alpha = given
        plan, values = t.described(arrays.of(dataclasses.replace(before, **made)))
        return plan, values, t.inputs, t.priors

    def _has(self, j: int) -> bool:
        g = self.G[j]
        shape = self.linear.shape if g is None else g.oshape
        return self._one(self.priors[j], tuple(shape))

    def names(self, state: _State) -> list:
        """The arrays of the state in their order, by the names of ``movable``."""
        one = [j for j in range(len(self.G)) if self._has(j)]
        two = [j for j in range(len(self.G)) if j not in one]
        split = [("z", j) for j in (*one, *two)] + [("u", j) for j in two]
        rest = len(state.fields) + len(state.sums)
        return ["x", *split, "r", *(None,) * rest]

    def duals(self, state: _State, like, held, rho: float) -> list[torch.Tensor]:
        """The scaled duals, in the arrays of the state."""
        names = self.names(state)
        behind = names.index("r") + 1
        given = dict(zip(names[:behind], held[:behind], strict=True))
        fields = iter(held[behind:])
        held.clear()
        found = []
        for j, (g, prior) in enumerate(zip(self.G, self.priors, strict=True)):
            if ("u", j) in given:
                found.append(given.pop(("u", j)))
                continue
            w = given.pop(("z", j)).to(like.device)
            axis = _along(prior, w)
            if axis is None:
                u = self._dual(prior, w, like, rho)
            else:  # in the memory of the split, some places at a time
                u, plans = w, {}
                for some in w.split(-(-w.shape[axis] // PARTS), axis):
                    one = like.new_empty(some.shape[1:])
                    some.copy_(self._dual(prior, some.contiguous(), one, rho, plans))
            found.append(u)
            if type(g) is Strained:
                g.add(next(fields), u)
        return found

    def _dual(self, prior, w, like, rho: float, plans=None) -> torch.Tensor:
        """What the step of ``prior`` takes off ``w``, which it may write over."""
        t = _tape.Native(None, like, {} if plans is None else plans)
        t.pairs = self.pairs
        t.spent.add(id(w))
        return t.finish(t.split(prior, w, 1.0 / rho)[1])

    def _measured(self, t, s: _State) -> dict:
        """``iterate`` with the residuals: the sums over all splits are part of the
        state, so that the next right-hand side takes no adjoint of its own."""
        rho, (hz, hu) = self.rho, s.sums
        scale, e = s.rho / rho, s.e
        if self._varies:
            images = [s.x if g is None else t.pull(g, s.x) for g in self.G]
            e = t.sum((1.0, e), *((s.rho - rho, v) for v in images))
        x, e = t.resume(s.b, [(rho, hz), (-rho * scale, hu)], rho, s.linear, s.x, e)
        z, u, one = [], [], (1.0, -1)
        for j, g in enumerate(self.G):
            image = x if g is None else t.apply(g, x)
            old = (1.0 - self.alpha, s.z[j]), (scale, s.u[j])
            v = t.sum((self.alpha, image), *old)
            near = x if g is None else None
            new, dual = t.split(self.priors[j], v, 1.0 / rho, near)
            t.square([(one, image), ((-1.0, -1), new)], 0)
            t.square([(one, image)], 1)
            t.square([(one, new)], 2)
            z.append(new)
            u.append(dual)

        def gathered(all):
            each = zip(self.G, all, strict=True)
            back = [v if g is None else t.apply(g.H, v) for g, v in each]
            if len(back) == 1 and self.G[0] is not None:
                return back[0]
            return t.sum(*((1.0, v) for v in back))

        fresh = gathered(z)
        t.square([(one, fresh), ((-1.0, -1), hz)], 3)
        duals = gathered(u)  # where hz was
        t.square([(one, duals)], 4)
        made = {"x": x, "e": e, "z": tuple(z), "u": tuple(u)}
        return made | {"sums": (fresh, duals)}


#: So many parts of a split are worked on one after the other once the solve is over.
PARTS = 8


def _along(prior, w) -> int | None:
    """The first image axis of a split ``w`` whose places a prior on finite differences
    takes each by itself.  None: there is none, or the split is small."""
    if type(prior) not in (TotalVariation, TotalGeneralizedVariation):
        return None
    if w.numel() * w.element_size() < _tape._HALVED:
        return None
    each = [p for *_, p in _native.pieces(prior, w.shape) or [(0, w.shape, prior)]]
    if any(getattr(p, "where", None) is not None for p in each):
        return None
    ndim = w.dim()
    joint = {a % ndim for p in each for a in _native._joint(p, ndim)}
    free = (a for a in range(1, ndim) if a not in joint and w.shape[a] >= PARTS)
    return next(free, None)


def _changes(rhos: Sequence[float], hogwild: bool, iters: int) -> list[float]:
    """The rho of every iteration."""
    if hogwild and len(rhos) == 1:  # doubled after iteration 1, 3, 7, 15, ...
        return [rhos[0] * 2.0 ** (i.bit_length() - 1) for i in range(1, iters + 1)]
    return [rhos[min(i, len(rhos) - 1)] for i in range(iters)]


@torch.no_grad()
def admm(
    normal,
    b,
    priors,
    G,
    rhos,
    iters,
    inner,
    x0,
    alpha,
    balance,
    hogwild,
    monitor,
    precond=None,
    image_only=False,
    device=None,
    apart=0,
    places=None,
    paired=False,
    launch=launched,
    partition=None,
    ordered=None,
):
    """See ``_solvers.admm``.  Returns x, the scaled duals and the last rho.
    With ``image_only`` the priors are not applied after the last solve.  ``paired``:
    the image is real, two neighbours along its last axis an entry (``in_pairs``).

    An iteration is that of ``ADMMBlock``.  Its state is x, the residual of the linear
    system, and z and u of every prior or their sum; beside it there are the other
    vectors of the linear solve, which the priors have to work in between two solves.

    ``apart`` counts the arrays kept in page-locked host memory, in the order
    of ``movable``: the solver's passes use them there, and a prior that is
    called back gets its argument on the card."""
    device = b.device if device is None else device
    movable, _ = _native.movable(priors, G, balance, x0, precond, b, pairs=paired)
    away = set(movable[:apart])
    own, started = isinstance(x0, list), x0 is not None
    x0 = x0.pop() if own else x0
    if own and x0.device == device and "x" not in away:
        x = x0.contiguous()  # nobody else holds it
    else:
        x = _native._room(b, device, apart="x" in away)
        x = x.copy_(x0) if started else x
    x0 = None
    if b.device != device:  # read once an iteration, by a pass
        b = _native._room(b, device, apart=True).copy_(b)
    like = b if b.device == device else b.new_empty(1, device=device).expand(b.shape)
    b = b.contiguous()

    how = inner["iters"], inner["tol"], precond, inner.get("drop", 0.0)
    linear = _tape.LinearSolve(G, *how, places or False)
    linear.shape = tuple(b.shape)
    if started and alpha != 1.0:
        alpha = _tape.Moving(alpha)
    step = _Iteration(priors, G, linear, alpha, balance.wanted)
    step.pairs = paired
    selected = None
    if not balance.wanted and all(g is None or type(g) is Gradient for g in G):
        if partition is not None:
            selected, step.domain = _loops.partition(partition)
        elif ordered is not None and tuple(b.shape) == ordered.image:
            step.domain = ordered
    state = step.start(like)
    plans: dict = {}
    each = _changes(rhos, hogwild, iters)
    rho, done, held, drawn = each[0] if each else rhos[0], 0, None, None
    if not iters:
        return x.zero_() if not started else x, [], rho

    # Turns of one list: with a preconditioner, or a rho that follows the residuals,
    # only those of one rho.
    alone = balance.move or precond is not None
    step._varies = not alone and len(set(each)) > 1
    n, over = b.numel(), False
    entries = sum(n if g is None else math.prod(g.oshape) for g in G)
    real = 2 if b.is_complex() else 1
    limits, moves = (), ()
    if balance.wanted:
        limits = balance.abstol, balance.reltol, balance.mu, balance.tau_max
        moves = bool(balance.move), bool(balance.dynamic_tau), bool(balance.relative)
    try:
        while done < iters and not over:
            new, count = each[done], iters - done
            if alone:
                step._varies = new != rho
                if step._varies:
                    count = 1
                else:
                    alike = (k for k in range(count) if each[done + k] != new)
                    count = next(alike, count)
            pairs = [(rho, new)]
            if step._varies and not alone:
                pairs += zip(each[done:], each[done + 1 :], strict=False)
                while len(pairs) > 1 and pairs[-1] == pairs[-2]:
                    pairs.pop()
            given = normal, state, plans
            try:
                rows = [step.described(*given, *pair, alpha) for pair in pairs]
            except _tape.OtherLayout:
                step.domain = None
                rows = [step.described(*given, *pair, alpha) for pair in pairs]
            plan, _, constants, called = rows[0]
            if selected is not None:
                selected.placed = plan.placed
            if held is None and started:
                # The state of the start is what an iteration leaves that has solved
                # for it, from zero and without relaxation.
                one = alpha if alpha == 1.0 else _tape.Moving(1.0)
                rows.append(step.described(*given, rho, rho, one))
            if any(row[0] is not plan for row in rows):
                raise RuntimeError("the iterations of admm are not one list")
            values = [row[1] for row in rows]
            ahead = values.pop() if held is None and started else ()
            image = image_only and not balance.wanted and done + count == iters
            size = len(step.names(state))
            rough = image and held is None and plan.roughly(size, count)
            run = plan._again(size, False, (), rough, image)
            where = 0 if held is None and not started else 1 if held is None else 2
            data = [v is like for v in constants].index(True)
            shifts = tuple(was != now for was, now in pairs)
            run.list.admm(
                *(tuple(values), ahead, shifts, count, where),
                *(size, size + data, "x" in away, new, limits, moves),
                *(real * entries, real * n),
            )
            if held is None:
                held = _filled(run, step.names(state), away, x, device)
                x = None
            arrays = dict(zip(run.inputs, [*held, b], strict=True))
            held = None
            if precond is not None:
                precond.set(new, new * linear.identities)
            if where < 2:
                run.list.begin(0.0)
            how = arrays, count + (where < 2), where == 0, [called]
            seen = _shown(monitor, done, device)
            held = run.solver(*how, functools.partial(launch, "admm"), seen, drawn)
            held = held[:size]
            del arrays, how
            done += run.list.done()
            drawn = drawn[0] if drawn else run.drawn(), done + 1
            rho = each[done - 1]  # of the last turn, which the duals carry
            over, factor = run.list.verdict()
            if factor != 1.0:
                each[done:] = [rho * factor] * (iters - done)
    finally:
        if away or b.device != device:
            _native._settle(device)
    return held[0], [] if image_only else step.duals(state, like, held, rho), rho


def _shown(monitor, first: int, device):
    """``monitor`` for the turns from ``first`` on."""
    if monitor is None:
        return None

    def shown(i: int, x: torch.Tensor) -> None:
        if x.device != device:
            _native._settle(device)
        monitor(first + i, x)

    return shown


def _filled(run, names, away, x, device) -> list[torch.Tensor]:
    """Arrays for the state ``names`` of a list, of which ``x`` is the first."""
    like, made = run.like, [x]
    for name, at in zip(names[1:], run.inputs[1:], strict=False):
        shape = run.cells[at]
        made.append(_native._room(like, device, shape, apart=name in away))
    return made
