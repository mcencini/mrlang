"""Many steps of a block as one loop in C++.

A block says what one step does (``_blocks.py``), with settings that may change
from step to step: a momentum, a penalty.  Here the steps are described ahead,
without arrays, until they repeat themselves; those that are the same list of
operations run as one, with a row of scalars for each (``Layer::turns`` in
runtime/common/ops.h).  Python sees none of them, but for the networks
among the priors, which the loop calls.
"""

from __future__ import annotations

import dataclasses

import torch

from . import _stream, _tape
from ._autograd import live, tracked
from ._linop import LinearOperator


class Arrays:
    """The fields of a state that hold arrays, or tuples of them."""

    def __init__(self, state) -> None:
        self.sizes = {}
        for f in dataclasses.fields(state):
            v = getattr(state, f.name)
            some = v if isinstance(v, tuple) else (v,)
            if some and all(isinstance(t, torch.Tensor) and t.dim() for t in some):
                self.sizes[f.name] = len(v) if isinstance(v, tuple) else None
        self.sizes.pop("b", None)  # the data: the same in every step

    def of(self, state) -> list:
        """The arrays one after another."""
        out: list = []
        for name, size in self.sizes.items():
            v = getattr(state, name)
            if size is not None and len(v) != size:
                raise _tape.Interrupted
            out += [v] if size is None else v
        return out

    def leading(self, follow) -> tuple:
        """Which of them are not of the fields ``follow``."""
        return tuple(
            name not in follow
            for name, size in self.sizes.items()
            for _ in range(1 if size is None else size)
        )

    def put(self, state, arrays):
        """``state`` with these instead."""
        left = iter(arrays)
        return dataclasses.replace(
            state,
            **{
                name: (
                    next(left)
                    if size is None
                    else tuple(next(left) for _ in range(size))
                )  # fmt: skip # noqa: E501
                for name, size in self.sizes.items()
            },
        )

    def rest(self, state) -> list:
        """What a step may depend on beside the arrays and its number."""
        skipped = {*self.sizes, "b", "k", "plans"}
        fields = [f.name for f in dataclasses.fields(state)]
        return [getattr(state, name) for name in fields if name not in skipped]


def _same(a, b) -> bool:
    if isinstance(a, list | tuple) and type(a) is type(b):
        return len(a) == len(b) and all(map(_same, a, b))
    return a is b or isinstance(a, float) and isinstance(b, float) and a == b


def _memory(t: torch.Tensor) -> int:
    return t.untyped_storage().data_ptr()


@dataclasses.dataclass
class _Same:
    """Steps that are one list."""

    plan: object
    constants: list  # the arrays that no step changes
    values: list  # the scalars of each; the last ones for all that follow
    count: int
    priors: list  # those of each that Python runs, as ``values``
    ends: list  # the state behind each, but for the arrays, as ``values``

    def after(self, turns: int):
        return self.ends[min(turns, len(self.ends)) - 1]


def _described(
    block, state, normal, count: int, arrays: Arrays, tested, zeros=()
) -> list[_Same]:
    from ._blocks import each_of

    shapes = [t.shape for t in arrays.of(state)]
    found: list[_Same] = []
    # A step that is the same map as the last, of a state with the same settings.
    settled = all(block(0) is block(k) for k in range(1, count)) and block(0).stationary
    settled = settled and not any(
        hasattr(p, "_at") for prior in block(0).priors for p in each_of(prior)
    )
    tuned = getattr(getattr(state, "linear", None), "precond", None) is not None
    # One list for all steps begins with arrays in half precision (``roughly``): that
    # saves more than a first step of its own, with less to do.
    known = set() if settled else set(map(id, zeros))
    nothing = {i for i, v in enumerate(arrays.of(state)) if id(v) in known}
    for k in range(count):
        t = _tape.Turn(normal, state.b, state.plans, shapes)
        t.far = [] if tested else None  # by the step's own measure, if it has one
        t.zeros = {id(t.state[i]) for i in nothing}
        before = arrays.put(state, t.state)
        made = block(k).iterate(t, before)
        if "k" not in made and hasattr(state, "k"):
            made["k"] = state.k + 1
        after = dataclasses.replace(before, **made)
        plan, values = t.described(arrays.of(after))
        nothing = ()  # nor another list for the second step, for one term of a sum
        last = found[-1] if found else None
        if (
            last is None
            or last.plan is not plan
            or not _same(last.constants, t.inputs)
            or (tuned and last.values[-1] != values)
        ):
            found.append(last := _Same(plan, t.inputs, [], 0, [], []))
        last.values.append(values)
        last.priors.append(t.priors)
        last.count += 1
        last.ends.append(after)
        if settled and _same(arrays.rest(before), arrays.rest(after)):
            last.count += count - k - 1
            break
        state = after
    return found


def learns(block, normal, *arrays) -> bool:
    """Whether a gradient is wanted of what a block, or several in turn, does.  A weight
    may be any tensor, such as what a network says, and no parameter of the block."""
    from ._blocks import given  # made on top of this

    return torch.is_grad_enabled() and (
        any(map(tracked, given(block)))
        or any(t is not None and t.requires_grad for t in arrays)
        or not isinstance(normal, LinearOperator)
        or live(normal)
    )


def _bare(block) -> bool:
    """Whether the image of a state is what ``output`` returns."""
    from ._blocks import ProximalBlock

    return type(block).output is ProximalBlock.output


def run(
    block,
    state,
    normal,
    count: int,
    *,
    theirs=(),
    still: float = 0.0,
    mixing=None,
    less: bool | None = None,
    zero: bool = False,
    zeros=(),
):
    """``count`` steps from ``state``, or until one moves it by less than ``still``
    of its norm: the state, how many were done, and whether it was still.  Fewer
    are where PyTorch has to run a part of them.  ``block(k)`` is that of step
    ``k``, and the arrays ``theirs`` are not written into.  ``mixing(arrays)`` gives a
    ``_native.Mixing`` for those that all others of the state follow from.  With
    ``less`` given, ``state`` is that of ``start`` and nobody wants more than what the
    last block's ``output`` makes of the end.  Where that is the image as it is, the
    last step leaves out what does not change it; else, where ``less`` is true, all
    but the last are done, of which a part is enough.  ``zero``: that start is from
    zero, so that arrays may begin in half precision, where they have no scale yet.
    ``zeros``: the arrays of ``state`` to which nothing has to be done."""
    nothing = state, 0, False
    kinds = {id(b): b for b in map(block, range(count))}.values()
    if count < 2 or not isinstance(normal, LinearOperator) or live(normal):
        return nothing
    if not all(b._spends() for b in kinds) or not hasattr(state, "plans"):
        return nothing
    if not all(type(b._tape(state, normal)) is _tape.Native for b in kinds):
        return nothing
    arrays, done = Arrays(state), 0
    with torch.no_grad():
        try:
            tested = still > 0 and mixing is None
            steps = _described(block, state, normal, count, arrays, tested, zeros)
        except _tape.Interrupted:
            return nothing
        if mixing is not None and len(steps) != 1:
            return nothing
        held = len(arrays.of(state))
        image = less is not None and next(iter(arrays.sizes)) == "x"
        image = image and _bare(block(count - 1))
        rough = image and zero and len(steps) == 1
        rough = rough and steps[0].plan.roughly(held, count)
        if less and not image:
            last = steps[-1]
            last.count -= 1
            last.values = last.values[: max(last.count, 1)]
            steps = steps if last.count else steps[:-1]
        given = (state.b, *theirs)
        seen = {_memory(t) for t in given if isinstance(t, torch.Tensor)}
        own = []
        for t in arrays.of(state):
            own.append(t.clone() if _memory(t) in seen else t)
            seen.add(_memory(t))
        del t
        state = arrays.put(state, own)
        mixed = None
        if mixing is not None:
            which = arrays.leading(block(0)._follow(state))
            some = [t for t, lead in zip(own, which, strict=True) if lead]
            mixed = mixing(some), which
        while steps:
            some = steps.pop(0)
            made = some.plan.repeat(
                *(own, some.constants, some.values, some.count, still, mixed, rough),
                priors=some.priors,
                image=image and not steps,
            )
            if made is None:
                break
            own, turns = made
            done += turns
            state = arrays.put(dataclasses.replace(some.after(turns), b=state.b), own)
            if hasattr(state, "k"):
                state = dataclasses.replace(state, k=done)
            if turns < some.count:
                return state, done, True
    return state, done, False


#: Steps in one list at most: the first run takes time to make it.
_JOINED = 32


def joined(block, state, normal, count: int, zeros=()) -> torch.Tensor | None:
    """The image after ``count`` steps from ``state`` with its gradient, as one list and
    one node of PyTorch's graph: for small images Python would take longer between the
    steps than they do.  Large ones are kept step by step, where each may wait in half
    precision or in host memory.  None where that is not for these."""
    each = [block(k) for k in range(count)]
    if count > _JOINED or not isinstance(normal, LinearOperator):
        return None
    if _stream.large(state.b) or not all(b._joins and b._spends() for b in each):
        return None
    if not all(type(b._tape(state, normal)) is _tape.Native for b in each):
        return None
    t = _tape.Joined(normal, state.b, getattr(state, "plans", {}))
    t.zeros = set(map(id, zeros))
    try:
        for b in each:
            made = b.iterate(t, state)
            state = dataclasses.replace(state, **{"k": state.k + 1, **made})
        return t.finish(b._ending(t, state))
    except _tape.Interrupted:
        return None


__all__ = ["joined", "learns", "run"]
