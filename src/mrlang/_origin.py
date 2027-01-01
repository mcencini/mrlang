"""What an operator was made from, so that weights written into in place are noticed.

An operator works out a good deal from its weights once: their copy in the shape a
kernel reads, ``|w|^2``, the matrices of a mask with a basis, the function of a
trajectory.  PyTorch counts what is written into a tensor.  An operator keeps these
counters, and no tensor by them, and the recipe it was made by.  Where a counter has
moved, the next run makes the operator again; where what it was given is gone by then,
that is an error and not an image of the old weights.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import weakref

import torch
from torch.utils.weak import TensorWeakRef

from ._autograd import outside_transforms

_PLAIN = (int, float, complex, str, type(None), torch.dtype, torch.device, slice)
_KINDS = (torch.Tensor, torch.nn.Parameter)


@functools.cache
def _nothing(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.empty(0, dtype=dtype, device=device)


def counter(t: torch.Tensor) -> torch.Tensor:
    """The counter of what is written into ``t``, without its memory: detached, a
    tensor shares it, and given other data it lets go of the memory."""
    alone = t.detach()
    alone.data = _nothing(t.dtype, t.device)
    return alone


def _bare(op):
    from ._linop import bare

    return bare(op)


class _Lost(Exception):
    """What an operator was made from is not there any more."""


class _Weak:
    """An argument of a recipe that is not kept alive by it, unless it is ``held``."""

    __slots__ = ("ref", "held")

    def __init__(self, ref) -> None:
        self.ref, self.held = ref, None

    def there(self, _made: dict):
        found = self.ref()
        if found is None:
            found = self.held
        if found is None:
            raise _Lost
        return found


class _Part:
    """An operator as an argument: itself while it is there, or made again."""

    __slots__ = ("ref", "origin", "held")

    def __init__(self, op) -> None:
        self.ref, self.origin = weakref.ref(op), op.__dict__["_origin"]
        self.held = None

    def there(self, made: dict):
        """``made``: what this renewal has by now.  An operator and its adjoint in one
        product stay a pair only if both come from one operator."""
        if self.origin not in made:
            found = self.ref()
            if found is None:
                found = self.held
            if found is not None:
                renew(found)
            made[self.origin] = self.origin.make(made) if found is None else found
        return made[self.origin]


def _is_operator(v) -> bool:
    return hasattr(v, "_factors") and hasattr(v, "_kept")


def _noted(v, counts: dict, loose: list):
    """``v`` as a recipe keeps it.  ``counts``: the counters of its tensors; ``loose``:
    what is not held by it."""
    if isinstance(v, _PLAIN):
        return v
    if type(v) in (list, tuple):
        return type(v)(_noted(e, counts, loose) for e in v)
    if isinstance(v, dict):
        return {k: _noted(e, counts, loose) for k, e in v.items()}
    if isinstance(v, torch.Tensor):
        if type(v) in _KINDS and not v.is_inference():
            count = counter(v)
            counts[id(count)] = count, v._version
        kept = _Weak(TensorWeakRef(v))
    elif (origin := getattr(v, "__dict__", {}).get("_origin")) is not None:
        counts.update(origin.counts)
        kept = _Part(v)
    elif _is_operator(v):
        if not any(isinstance(e, torch.Tensor) for e in v.__dict__.values()):
            return v
        kept = _Weak(weakref.ref(v))
    else:
        try:
            kept = _Weak(weakref.ref(v))
        except TypeError:
            return v
    loose.append((kept, v))
    return kept


#: Bytes that a recipe holds in any case, in a tensor or an operator.
SMALL = 1 << 16


def _bytes(v) -> int:
    return v.numel() * v.element_size() if isinstance(v, torch.Tensor) else 0


def _learned(v) -> bool:
    if isinstance(v, torch.Tensor):
        return v.requires_grad
    origin = getattr(v, "__dict__", {}).get("_origin")
    return origin is not None and origin.learned


def _there(v, made: dict):
    if isinstance(v, _Weak | _Part):
        return v.there(made)
    if type(v) in (list, tuple):
        return type(v)(_there(e, made) for e in v)
    if isinstance(v, dict):
        return {k: _there(e, made) for k, e in v.items()}
    return v


class Origin:
    """The recipe of an operator and the counters of the tensors in it."""

    __slots__ = ("recipe", "counts", "learned", "whole", "again")

    def __init__(self, recipe: tuple, counts: dict, learned: bool, whole: bool) -> None:
        self.recipe, self.counts = recipe, counts
        self.learned = learned  # whether a tensor in it requires a gradient
        self.whole = whole  # whether it holds all that it needs
        self.again = False  # whether the operator was made again

    @property
    def written(self) -> bool:
        """Whether something was written into a tensor since."""
        return any(c._version != then for c, then in self.counts.values())

    def make(self, made: dict):
        function, given, named = self.recipe
        given, named = _there(given, made), _there(named, made)
        with torch.enable_grad():  # weights that are learned stay so
            op = function(*given, **named)
        if "_origin" not in op.__dict__:
            op.__dict__["_origin"] = of(function, given, named)  # a class
        return op


class Noted:
    """What is no operator but makes some, from tensors given to it."""

    def __new__(cls, *given, **named):
        self = object.__new__(cls)
        if (origin := of(cls, given, named)) is not None:
            self.__dict__["_origin"] = origin
        return self


# The old, already materialized leaves of this renewal only. Neither the
# recipe nor any global table acquires an extra numerical array.
_DONORS: contextvars.ContextVar = contextvars.ContextVar("mrlang_donors", default=None)


def _candidates(op, origin):
    from ._linop import Mix, _Compose

    entries, events = {}, []
    if not origin.learned:
        for part in op.factors if type(op) is _Compose else (op,):
            if type(part) is not Mix:
                continue
            item = vars(part).get("_materialized")
            if item is not None:
                key, ref, generation, inspect, work = item
                t = ref()
                if (
                    t is not None
                    and vars(part).get("weights") is t
                    and t._version == generation
                    and not t.requires_grad
                ):
                    entries[key] = (t, generation, inspect, work)
                else:
                    events.append((key[0], "changed or expired", 0))
    return entries, events


@contextlib.contextmanager
def _use(entries, events):
    token = _DONORS.set((entries, events) if entries else None)
    try:
        yield events
    finally:
        _DONORS.reset(token)
        entries.clear()


class _Offer:
    """One generation between losing an obsolete normal and needing a new one."""

    def __init__(self, entries, history):
        self.entries = entries
        self.history = history
        self.size = sum(t.untyped_storage().nbytes() for t, *_ in entries.values())
        self.status = "admitted"

    def drop(self, reason):
        if self.entries:
            self.entries.clear()
            self.status = reason


def _offer(op, normal, previous):
    from . import _stream
    from ._linop import _Compose

    if type(op) is not _Compose or normal is None or _DONORS.get() is not None:
        return None
    origin = vars(normal).get("_origin")
    if origin is None or origin.learned:
        return None
    entries, _ = _candidates(normal, origin)
    if not entries:
        return None
    offer = _Offer(entries, previous)
    # Reserve room for a full replacement on a miss, the sources, and the
    # intermediates of the forward call. Never include these in saved work.
    inspect = sum(item[2] for item in entries.values())
    work = sum(item[3] for item in entries.values())
    # Use complex-double size here, including when a real Gram is applied
    # to double-precision images.
    workspace = offer.size + inspect + sum(16 * math.prod(f.oshape) for f in op.factors)
    if not _stream.retain(offer, workspace, inspect, work, *previous):
        offer.drop("declined")
    return offer


@contextlib.contextmanager
def pending(kept):
    from . import _stream

    offer = kept["idle"]
    if not _stream.claim(offer):
        yield
        return
    events = []
    offer.status = "discarded"
    with _use(offer.entries, events):
        yield
    hits, attempts = offer.history
    reused = any(reason == "reused" for _, reason, _ in events)
    kept["reuse_history"] = hits + int(reused), attempts + 1
    kept["material_updates"] = tuple(events)
    offer.status = "consumed" if reused else "miss"


def materialize(key, inputs, build, wrap, visits):
    """Pure CPU rewrite with one dense result. Compare actual input contents,
    including copied or repacked weights. The rewrite must list every scalar
    and layout dependency in key. Never donate an operator, graph or plan."""
    if (
        _off()
        or torch.is_inference_mode_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch.is_autocast_enabled("cpu")
        or any(
            type(t) not in _KINDS
            or t.device.type != "cpu"
            or t.is_inference()
            or t.requires_grad
            or not t.is_contiguous()
            or t.is_conj()
            or t.is_neg()
            for t in inputs
        )
    ):
        return wrap(build())

    from ._nufft import _digest

    # As for Toeplitz functions. The old source may have been overwritten
    # through an alias, or have disappeared entirely by the time we compare.
    versions = tuple(t._version for t in inputs)
    key = (
        *key,
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
        versions,
        *((_digest(t), t.stride()) for t in inputs),
    )
    value = None
    if (active := _DONORS.get()) is not None:
        entries, events = active
        if (donor := entries.get(key)) is not None:
            t, version, *_ = donor
            if t._version == version and not t.requires_grad:
                value = t
        events.append(
            (
                key[0],
                "recomputed" if value is None else "reused",
                0 if value is None else _bytes(value),
            )
        )
    out = wrap(build() if value is None else value)
    if versions != tuple(t._version for t in inputs):
        raise RuntimeError("rewrite inputs changed during materialization")
    result = vars(out).get("weights")
    if result is not None and not result.requires_grad:
        inspect = sum(map(_bytes, inputs))
        work = _bytes(result) * visits
        out._materialized = key, TensorWeakRef(result), result._version, inspect, work
    return out


def renew(op) -> None:
    """Make ``op`` again, in place, if something was written into what it is made of:
    all that hold it see the new one.  What it kept (plans, its adjoint, its normal
    operator) goes too."""
    given = op.__dict__
    origin = given.get("_origin")
    if origin is None:
        return
    events = reused = ()
    if origin.written and not _refilled(op):
        try:
            with outside_transforms(), _use(*_candidates(op, origin)) as events:
                new = origin.make({})
        except _Lost:
            new = None
        shapes = op.ishape, getattr(op, "oshape", None)
        there = getattr(new, "ishape", None), getattr(new, "oshape", None)
        if type(new) is not type(op) or there != shapes:
            raise RuntimeError(
                f"a tensor that {op!r} was made from has been written into, and it "
                "cannot be made again from what is left: make the operator anew"
            )
        # Only after the new recipe has succeeded. Never preserve compiled
        # products, live tapes or dependent weights across this boundary.
        if not origin.learned and _is_operator(op) and not _learned(new):
            from ._nufft import reuse_points

            reused = reuse_points(op, new)
        fresh = dict(new.__dict__)
        given.clear()
        given.update(fresh)
        origin = given["_origin"]
        origin.again = True
    if not _is_operator(op):
        return
    kept = op._kept
    # Written into since by this handle or by another, which shares the description.
    if kept.get("of", None if origin.again else origin) is not origin:
        up = kept.get("up")
        offer = _offer(op, kept.get("N"), kept.get("reuse_history", (0, 0)))
        kept.clear()
        if offer is not None:
            kept["idle"] = offer
        if up is not None:
            kept["up"] = up
    kept["of"] = origin
    if events:
        kept["material_updates"] = tuple(events)
    if reused:
        kept["point_updates"] = reused


def _refilled(op) -> bool:
    """Whether mrlang itself writes into weights of ``op`` between its runs."""
    from ._linop import refilled

    return _is_operator(op) and any(map(refilled, op._factors()))


def _off() -> bool:
    return torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active()


def of(function, given: tuple, named: dict, held=True, op=None) -> Origin | None:
    """The origin of ``op = function(*given, **named)``; None where no tensor is in it.

    An operator with something to learn will be made again: it holds all it was given,
    such as a mask that the caller made for the call alone.  Else it holds what is
    small, and what it is made of anyway.  Not ``held``: what was given keeps the
    operator, and neither would ever be freed."""
    if _off():
        return None
    counts: dict = {}
    loose: list = []
    recipe = function, _noted(given, counts, loose), _noted(named, counts, loose)
    if not counts:
        return None
    learned = any(_learned(v) for _, v in loose)
    inside = {id(f.__dict__) for f in op._factors()} if op is not None else ()
    for kept, v in loose if held else ():
        if learned or not isinstance(v, torch.Tensor) and not _is_operator(v):
            kept.held = v
        elif isinstance(v, torch.Tensor):
            kept.held = v if _bytes(v) <= SMALL else None
        elif op is None or v.__dict__ is not op.__dict__:
            whole = getattr(v.__dict__.get("_origin"), "whole", False)
            small = not whole and sum(map(_bytes, vars(v).values())) <= SMALL
            if small or id(v.__dict__) in inside:
                kept.held = _bare(v)  # its description, without what it keeps
    return Origin(recipe, counts, learned, all(map(_sure, loose)))


def _sure(one: tuple) -> bool:
    """Whether a recipe has an argument for good."""
    kept, _ = one
    return kept.held is not None or isinstance(kept, _Part) and kept.origin.whole


def noted(function):
    """For a function that makes an operator from others or from tensors."""

    @functools.wraps(function)
    def make(*given, **named):
        out = function(*given, **named)
        if not _is_operator(out):
            return out
        return belongs(out, make, given, named)

    return make


def belongs(op, function, given: tuple, named: dict | None = None, held=True):
    """``op``, which ``function`` made of what it was given, with its origin."""
    origin = of(function, given, named or {}, held, op)
    if origin is None:
        return op
    known = op.__dict__.get("_origin")
    if known is not None and known.counts.keys() == origin.counts.keys():
        return op  # one of what was given, or made of the very same
    # Simplified to one factor, it may be what one of the given keeps, and must not lead
    # back to that.
    if known is not None or not op._made_of_others:
        new = object.__new__(type(op))
        new.__dict__.update({k: v for k, v in op.__dict__.items() if k != "_pair"})
        op = new
    op.__dict__["_origin"] = origin
    return op


def copied(kind: type, state: dict) -> None:
    """Give ``state``, the description of a copied, moved or unpickled operator, an
    origin: the recipe it was made by leads to what the first one was given, so the
    copy is made again from what it holds itself."""
    if _off():
        return
    for t, live in _learns(kind, state):
        alike = t.shape == live.shape and t.dtype == live.dtype
        if alike and t.data_ptr() != live.data_ptr() and torch.equal(t, live):
            t.data = live.detach()  # one array again, as in the first one
    spread = state.get("_spread")
    if spread is not None and not spread.fleeting:
        state["weights"] = spread.whole()  # now, to see what is written there too
    tensors, parts = _held(list(state.values()))
    counts: dict = {}
    for t in tensors:
        if type(t) in _KINDS and not t.is_inference():
            count = counter(t)
            counts[id(count)] = count, t._version
    for part in parts:
        if (origin := part.__dict__.get("_origin")) is not None:
            counts.update(origin.counts)
    if counts:
        learned = any(map(_learned, (*tensors, *parts)))
        full = state["weights"]._version if "weights" in state and spread else 0
        recipe = _restated, (kind, dict(state), full), {}
        state["_origin"] = Origin(recipe, counts, learned, True)


def _held(values: list) -> tuple[list, list]:
    """The tensors and the operators among ``values`` and in the lists there."""
    tensors, parts = [], []
    while values:
        v = values.pop()
        if isinstance(v, torch.Tensor):
            tensors.append(v)
        elif _is_operator(v):
            parts.append(v)
        elif isinstance(v, list | tuple):
            values.extend(v)
        elif isinstance(v, dict):
            values.extend(v.values())
        elif isinstance(getattr(v, "compact", None), torch.Tensor):  # ``Spread``
            tensors.append(v.compact)
    return tensors, parts


def _restated(kind: type, state: dict, full: int):
    """An operator of that description, without what was worked out from it.  ``full``:
    the count of its weights written out, where they are kept as they were given too."""
    from ._algebra import total
    from ._linop import _Compose, _product

    for part in _held(list(state.values()))[1]:
        renew(part)
    how, parts = state.get("_written", (None, ()))
    if how in ("product", "sum"):
        op = (_product if how == "product" else total)(list(parts))
        # Simplified to one operator before, it may be a sum of several now.
        op = op if type(op) is kind or kind is not _Compose else _Compose([op])
        copied(type(op), op.__dict__)
        return op
    if how is not None:
        raise _Lost
    state = dict(state)
    if (spread := state.get("_spread")) is not None:
        if "weights" in state and state["weights"]._version != full:
            del state["_spread"]
        else:
            state["_spread"] = type(spread)(spread.compact, spread.shape, spread.brief)
            state.pop("weights", None)
    op = object.__new__(kind)
    op.__dict__.update(state)
    learned = _learns(kind, state)
    if not learned and _held([state.get("_live")])[0]:
        raise _Lost
    for t, live in learned:
        now = torch.view_as_real(live) if state.get("pairs") else live
        t.data = now.detach().to(t.dtype).expand(t.shape).contiguous()
    op._restated()
    state = op.__getstate__()
    op = object.__new__(kind)
    op.__dict__.update(state)
    copied(kind, op.__dict__)
    return op


def _learns(kind: type, state: dict) -> list[tuple]:
    """The tensors that kernels read in an operator of that description, each with what
    is learned in its place."""
    live = state.get("_live")
    live = live if isinstance(live, tuple) else (live,)
    pairs = zip(kind._learns or ("weights",), live, strict=False)
    spread = state.get("_spread")
    own = state if spread is None else {**state, "weights": spread.compact}
    pairs = [(own.get(name), v) for name, v in pairs]
    return [p for p in pairs if all(isinstance(v, torch.Tensor) for v in p)]


def counters(op) -> tuple:
    """What a short call looks at."""
    origin = op.__dict__.get("_origin")
    if origin is None:
        return ()
    return tuple(origin.counts.values())
