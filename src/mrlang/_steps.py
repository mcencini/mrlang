"""Reads what a user's PyTorch function does to one block of an image as a list of steps
(runtime/block_steps.h, docs/design/steps-on-patches.md).

``read`` runs the function once on stand-ins that hold no numbers of an image:

- ``_Entries``, an array whose entries are some of the block's, by number, so that every
  change of shape or order is one of these numbers;
- ``_Sizes``, functions of a size: the absolute value of an entry, the norm of a voxel's
  joint entries, or a singular value.  As the threshold is known, each is a sum of
  powers of the size between a few places where it bends (``_Curve``), which
  comparisons, ``clamp`` and ``where`` keep;
- ``_Factor``, one of the two matrices of singular vectors.

An array times a function of its own sizes is a step, and so is one that is put together
again from its singular vectors, or multiplied by a real matrix along one axis.
Anything else is refused with ``Unreadable``, and the function runs in PyTorch instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

from ._equation import Unreadable
from ._priors import LOWER, SOFTEN, TURN, BlockStep

#: Relative differences that are rounding.
NEAR = 1e-6


class _Curve:
    """A function of a size s > 0: up to each of ``ends`` (the last is infinite) a sum
    of ``c * s ** p``, as ``{p: c}``, or for a comparison whether it holds.

    ``degree``: how it grows where the size and the threshold do together, None for
    zero, which grows in any way.  A gain of degree zero is the same function for every
    threshold, measured by it.  Where such a degree does not exist it is NaN."""

    def __init__(self, ends: Sequence[float], parts: Sequence, degree=0.0) -> None:
        self.ends, self.parts, self.degree = [], [], degree
        for end, part in zip(ends, parts, strict=True):
            if self.parts and _same(self.parts[-1], part):
                self.ends[-1] = end
            else:
                self.ends.append(end), self.parts.append(part)
        if all(isinstance(p, dict) and not p for p in self.parts):
            self.degree = None

    @staticmethod
    def number(value: float, degree: float | None = 0.0) -> _Curve:
        return _Curve([math.inf], [{0: value} if value else {}], degree)

    def map(self, change: Callable, degree) -> _Curve:
        return _Curve(self.ends, [change(p) for p in self.parts], degree)

    def powers(self, p: float) -> _Curve:
        if any(len(part) != 1 or min(part.values()) < 0 for part in self.parts if part):
            raise Unreadable("a power of a sum")
        if p <= 0 and not all(self.parts):
            raise Unreadable("a power of zero")
        degree = None if self.degree is None else self.degree * p
        return self.map(lambda a: {q * p: c**p for q, c in a.items()}, degree)

    def is_number(self) -> float | None:
        if len(self.parts) == 1 and set(self.parts[0]) <= {0}:
            return self.parts[0].get(0, 0.0)
        return None


def _same(a, b) -> bool:
    if not isinstance(a, dict):
        return a == b
    most = max((abs(c) for c in (*a.values(), *b.values())), default=0.0)
    return all(
        abs(a.get(p, 0.0) - b.get(p, 0.0)) <= 1e-12 * most for p in a.keys() | b.keys()
    )


def _plus(a: dict, b: dict, times: float = 1.0) -> dict:
    out = dict(a)
    for p, c in b.items():
        before = out.get(p, 0.0)
        out[p] = before + times * c
        if abs(out[p]) <= 1e-12 * max(abs(before), abs(times * c)):
            del out[p]
    return out


def _times(a: dict, b: dict) -> dict:
    out: dict = {}
    for p, c in a.items():
        out = _plus(out, {p + q: c * d for q, d in b.items()})
    return out


def _over(a: dict, b: dict) -> dict:
    if len(b) != 1:
        raise Unreadable("a quotient of sums, or by zero")
    ((q, d),) = b.items()
    return {p - q: c / d for p, c in a.items()}


def _joined(a, b):
    """The degree of a sum, a maximum or a choice."""
    return b if a is None else a if b is None else a if a == b else math.nan


def _each(a: _Curve, b: _Curve, make: Callable, degree) -> _Curve:
    """``make(p, q)`` wherever both are one sum of powers."""
    ends = sorted({*a.ends, *b.ends})

    def at(f, end):
        return f.parts[next(i for i, e in enumerate(f.ends) if e >= end)]

    return _Curve(ends, [make(at(a, e), at(b, e)) for e in ends], degree)


def _above(a: _Curve, b: _Curve) -> _Curve:
    """Where a > b."""
    off = _each(a, b, lambda p, q: _plus(p, q, -1.0), 0.0)
    ends, holds, begin = [], [], 0.0
    for end, part in zip(off.ends, off.parts, strict=True):
        places = [r for r in _roots(part) if begin * (1 + 1e-9) < r < end * (1 - 1e-9)]
        for stop in [*places, end]:
            middle = 2 * begin + 1 if stop == math.inf else (begin + stop) / 2
            ends.append(stop)
            holds.append(sum(c * middle**p for p, c in part.items()) > 0)
            begin = stop
    degree = _joined(a.degree, b.degree)
    return _Curve(
        ends, holds, math.nan if degree is not None and math.isnan(degree) else 0.0
    )


def _roots(part: dict) -> list[float]:
    """The sizes for which a sum of powers is zero."""
    if len(part) < 2:
        return []
    least = min(part)
    powers = [p - least for p in part]
    if any(p != int(p) for p in powers):
        raise Unreadable("a comparison of roots")
    line = [0.0] * (int(max(powers)) + 1)
    for p, c in zip(powers, part.values(), strict=True):
        line[int(p)] = c
    while line and not line[-1]:
        line.pop()
    if len(line) < 2:
        return []
    matrix = torch.diag(torch.ones(len(line) - 2, dtype=torch.float64), -1)
    matrix[0] = -torch.tensor(line[-2::-1], dtype=torch.float64) / line[-1]
    found = torch.linalg.eigvals(matrix).tolist()
    return sorted(float(r.real) for r in found if r.real > 0 and abs(r.imag) < 1e-9 * abs(r))  # fmt: skip # noqa: E501


def _choice(where: _Curve, a: _Curve, b: _Curve) -> _Curve:
    first = _each(where, a, lambda w, p: (w, p), 0.0)
    picked = _each(first, b, lambda f, q: f[1] if f[0] else q, 0.0)
    degree = _joined(
        _joined(a.degree, b.degree), None if where.degree == 0 else math.nan
    )
    return _Curve(picked.ends, picked.parts, degree)


class _Reading:
    """The steps so far.  ``array``: how often the block has been replaced by what a
    step makes of it; only the newest can be read."""

    def __init__(self, joint: int, sides: Sequence[int]) -> None:
        self.joint, self.sides = joint, tuple(sides)
        self.voxels = math.prod(sides)
        self.steps: list[BlockStep] = []
        self.gains: list[_Curve | None] = []  # of each step
        self.array = self.svds = 0
        self.matrices: list[torch.Tensor] = []

    def add(self, step: BlockStep, gain: _Curve | None = None) -> None:
        self.array += 1
        if gain is not None:
            if gain.is_number() == 1.0:
                return
            per = _soft(gain)
            step = step._replace(per=per or 1.0, shape=None if per else _shape(gain))
        self.steps.append(step)
        self.gains.append(gain)


def _soft(gain: _Curve) -> float | None:
    """c where a gain is ``max(1 - c / s, 0)``."""
    if len(gain.parts) == 2 and not gain.parts[0] and set(gain.parts[1]) == {0, -1}:
        c = -gain.parts[1][-1]
        if abs(gain.parts[1][0] - 1) < NEAR and abs(gain.ends[0] - c) < NEAR * c:
            return c
    return None


def _shape(gain: _Curve) -> tuple[tuple[float, ...], ...]:
    """The gain as rows of ``BlockStep.shape``."""
    if set(gain.parts[0]) - {0} or any(set(p) - {0, -1, -2} for p in gain.parts):
        raise Unreadable("a function of sizes with other powers")
    rows = zip(gain.ends, gain.parts, strict=True)
    return tuple((end, *(p.get(-q, 0.0) for q in range(3))) for end, p in rows)


class _Stand(torch.Tensor):
    """``at``: for every place of the array the number of what it is of."""

    @staticmethod
    def __new__(cls, reading, at, dtype, device, *rest):
        return torch.Tensor._make_wrapper_subclass(
            cls, tuple(at.shape), dtype=dtype, device=device, requires_grad=False
        )

    def __init__(self, reading, at, dtype, device, *rest) -> None:
        self.reading, self.at = reading, at

    def like(self, at, *rest, dtype=None) -> _Stand:
        rest = rest or self._rest()
        dtype = self.dtype if dtype is None else dtype
        return type(self)(self.reading, at, dtype, self.device, *rest)

    def _rest(self) -> tuple:
        return ()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        with torch._C.DisableTorchFunctionSubclass():
            if func is torch.einsum:
                args = _block_first(*args)
            return func(*args, **(kwargs or {}))

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        name, kwargs = func.overloadpacket.__name__, kwargs or {}
        run = _RULES.get(name)
        if run is None or func.namespace != "aten":
            raise Unreadable(str(func))
        for a in args:
            if isinstance(a, torch.Tensor) and not isinstance(a, _Stand):
                if a.requires_grad:
                    raise Unreadable("a gradient by what it closes over")
        return run(func, *args, **kwargs)


def _block_first(how, *of):
    """The arguments of ``einsum`` with the block in front: they are multiplied from
    left to right, and two matrices along different axes would become one."""
    of = of[0] if len(of) == 1 and isinstance(of[0], list | tuple) else of
    if not isinstance(how, str):
        return how, *of
    names, *out = how.replace(" ", "").split("->")
    order = sorted(range(len(of)), key=lambda i: not isinstance(of[i], _Stand))
    names = names.split(",")
    names = ",".join(names[i] for i in order)
    return "->".join([names, *out]), *(of[i] for i in order)


class _Entries(_Stand):
    """Entries of the block's ``array``, joint entry x voxel, times ``gain`` of the
    ``source`` of sizes, which is no step yet."""

    def __init__(self, reading, at, dtype, device, array, source=None, gain=None):
        super().__init__(reading, at, dtype, device)
        self.array, self.source, self.gain = array, source, gain

    def _rest(self):
        return self.array, self.source, self.gain

    def read(self) -> None:
        """Only the block as it is now can be looked at, all of it for a step."""
        if self.array != self.reading.array:
            raise Unreadable("a block that was replaced")
        if self.gain is not None:
            if self.at.unique().numel() != self.reading.voxels * self.reading.joint:
                raise Unreadable("a part of a block")
            gain, together = self.gain, self.source == "joint"
            self.reading.add(BlockStep(SOFTEN, together=together), gain)
            self.array, self.source, self.gain = self.reading.array, None, None

    def numbers(self, source: str) -> torch.Tensor:
        """Which size of ``source`` belongs to each entry."""
        return self.at % self.reading.voxels if source == "joint" else self.at


class _Sizes(_Stand):
    """``curve`` of sizes: ``source`` is "each" entry, "joint" entries of a voxel, the
    number of a decomposition, or None where they do not matter."""

    def __init__(self, reading, at, dtype, device, source, curve, array=0) -> None:
        super().__init__(reading, at, dtype, device)
        self.source, self.curve, self.array = source, curve, array

    def _rest(self):
        return self.source, self.curve, self.array


class _Factor(_Stand):
    """``U`` or ``V`` of decomposition ``svd`` of the entries ``of``, whose columns, or
    rows, are times ``gain``; or that gain alone, as the diagonal matrix ``D``."""

    def __init__(self, reading, at, dtype, device, which, svd, of, gain) -> None:
        super().__init__(reading, at, dtype, device)
        self.which, self.svd, self.of, self.gain = which, svd, of, gain

    def _rest(self):
        return self.which, self.svd, self.of, self.gain


_RULES = {}


def _rule(*names: str):
    def keep(run):
        _RULES.update(dict.fromkeys(names, run))
        return run

    return keep


# --- another shape or order -----------------------------------------------------------


@_rule(
    *"view reshape _unsafe_view permute transpose t mT numpy_T".split(),
    *"expand unsqueeze squeeze".split(),
    *"select slice flip alias detach clone contiguous diagonal lift_fresh".split(),
)
def _moved(func, x, *args, **kwargs):
    kwargs.pop("memory_format", None)
    if isinstance(x, _Factor) and func.overloadpacket.__name__ not in (
        *("alias", "detach", "clone", "contiguous", "lift_fresh"),
        *("unsqueeze", "squeeze", "view", "expand"),
    ):
        raise Unreadable("singular vectors in another order")
    # A block's numbers may lie in another order than PyTorch takes them to.
    if func.overloadpacket.__name__ in ("view", "_unsafe_view"):
        return x.like(x.at.reshape(*args))
    return x.like(func(x.at, *args, **kwargs))


@_rule("_to_copy", "to")
def _converted(func, x, *args, dtype=None, **kwargs):
    dtype = x.dtype if dtype is None else dtype
    if x.dtype.is_complex and not dtype.is_complex:
        raise Unreadable("a complex number made real")
    return x.like(x.at, dtype=dtype)


# --- numbers --------------------------------------------------------------------------


def _curve(x, like: _Stand) -> _Sizes:
    """A number, or functions of sizes, as the latter."""
    if isinstance(x, _Sizes):
        return x
    if isinstance(x, _Stand):
        raise Unreadable("entries of a block and sizes together")
    if isinstance(x, torch.Tensor):
        if x.is_complex() and bool(x.imag.any()):
            raise Unreadable("a complex number")
        x = x.real if x.is_complex() else x
        if x.numel() == 0 or bool((x != x.flatten()[0]).any()):
            raise Unreadable("numbers that differ from entry to entry")
        at, x = torch.zeros(x.shape, dtype=torch.int64), float(x.flatten()[0])
    else:
        at = torch.tensor(0)
    if isinstance(x, complex):
        raise Unreadable("a complex number")
    args = like.reading, at, torch.float32, like.device
    return _Sizes(*args, None, _Curve.number(float(x)))


def _sizes(a: _Sizes, b: _Sizes, curve: _Curve, dtype=None) -> _Sizes:
    """``curve`` of the sizes of both."""
    if a.source is None or b.source is None:
        one, other = (b, a) if a.source is None else (a, b)
        at = torch.broadcast_to(one.at, torch.broadcast_shapes(a.shape, b.shape))
    else:
        one, (at, other) = a, torch.broadcast_tensors(a.at, b.at)
        if (a.source, a.array) != (b.source, b.array) or not torch.equal(at, other):
            raise Unreadable("sizes of different entries together")
    if dtype is None:
        dtype = torch.promote_types(a.dtype, b.dtype)
    return one.like(at, one.source, curve, one.array, dtype=dtype)


def _added(a: _Curve, b: _Curve, times: float = 1.0) -> _Curve:
    degree = _joined(a.degree, b.degree)
    return _each(a, b, lambda p, q: _plus(p, q, times), degree)


def _multiplied(a: _Curve, b: _Curve) -> _Curve:
    degree = None if a.degree is None or b.degree is None else a.degree + b.degree
    return _each(a, b, _times, degree)


def _divided(a: _Curve, b: _Curve) -> _Curve:
    degree = None if a.degree is None or b.degree is None else a.degree - b.degree
    return _each(a, b, _over, degree)


def _gained(x: _Entries, by: _Sizes, how: Callable) -> _Entries:
    """Entries times, or over, a function of their own sizes."""
    source, at = by.source, torch.broadcast_to(x.at, torch.broadcast_shapes(x.shape, by.shape))  # fmt: skip # noqa: E501
    if source is not None:
        if x.array != by.array:  # sizes of what the entries were
            raise Unreadable("sizes of another block")
        if not isinstance(source, str):
            raise Unreadable("entries times singular values")
        moved = x.like(at)
        if not torch.equal(moved.numbers(source), torch.broadcast_to(by.at, at.shape)):
            raise Unreadable("entries times the sizes of others")
        if x.source not in (None, source):
            raise Unreadable("two kinds of sizes in one step")
    gain = how(_Curve.number(1.0) if x.gain is None else x.gain, by.curve)
    dtype = torch.promote_types(x.dtype, by.dtype)
    return x.like(at, x.array, x.source or source, gain, dtype=dtype)


def _scaled(x: _Factor, by: _Sizes, how: Callable) -> _Factor:
    """Singular vectors, each times a function of its own singular value."""
    at = torch.broadcast_to(x.at, torch.broadcast_shapes(x.shape, by.shape))
    if by.source is not None:
        if by.source != x.svd or not torch.equal(
            at, torch.broadcast_to(by.at, at.shape)
        ):
            raise Unreadable("singular vectors times the values of others")
    return x.like(at, x.which, x.svd, x.of, how(x.gain, by.curve))


def _by(x, by, how):
    return (_gained if isinstance(x, _Entries) else _scaled)(x, by, how)


@_rule("mul")
def _mul(func, a, b):
    if not isinstance(a, _Entries | _Factor):
        a, b = b, a
    b = _curve(b, a if isinstance(a, _Stand) else b)
    if isinstance(a, _Entries | _Factor):
        return _by(a, b, _multiplied)
    a = _curve(a, b)
    return _sizes(a, b, _multiplied(a.curve, b.curve))


@_rule("div")
def _div(func, a, b, *, rounding_mode=None):
    if rounding_mode is not None:
        raise Unreadable("a rounded quotient")
    like = a if isinstance(a, _Stand) else b
    b = _curve(b, like)
    if isinstance(a, _Entries | _Factor):
        return _by(a, b, _divided)
    a = _curve(a, like)
    return _sizes(a, b, _divided(a.curve, b.curve))


def _sum(a, b, times: float):
    like = a if isinstance(a, _Stand) else b
    if isinstance(a, _Entries) and isinstance(b, _Entries):
        same = a.array == b.array and a.shape == b.shape and torch.equal(a.at, b.at)
        if not same or (a.source and b.source and a.source != b.source):
            raise Unreadable("a sum of different entries")
        one = _Curve.number(1.0)
        gain = _added(a.gain or one, b.gain or one, times)
        return a.like(a.at, a.array, a.source or b.source, gain)
    a, b = _curve(a, like), _curve(b, like)
    return _sizes(a, b, _added(a.curve, b.curve, times))


@_rule("add")
def _add(func, a, b, *, alpha=1):
    return _sum(a, b, float(alpha))


@_rule("sub")
def _sub(func, a, b, *, alpha=1):
    return _sum(a, b, -float(alpha))


@_rule("rsub")
def _rsub(func, a, b, *, alpha=1):
    if alpha != 1:
        raise Unreadable("alpha")
    return _sum(b, a, -1.0)


@_rule("neg")
def _neg(func, a):
    return _mul(None, a, -1.0)


@_rule("square")
def _square(func, a):
    return _mul(None, _curve(a, a), a)


@_rule("pow")
def _pow(func, a, p):
    if not isinstance(p, int | float):
        raise Unreadable("a power that is an array")
    a = _curve(a, a)
    return a.like(a.at, a.source, a.curve.powers(p), a.array)


@_rule("sqrt")
def _sqrt(func, a):
    return _pow(None, a, 0.5)


@_rule("reciprocal")
def _reciprocal(func, a):
    return _pow(None, a, -1)


# --- choices --------------------------------------------------------------------------


def _larger(a, b, sign: float = 1.0):
    """The larger of two, or with -1 the smaller."""
    like = a if isinstance(a, _Stand) else b
    a, b = _curve(a, like), _curve(b, like)
    first, second = (a, b) if sign > 0 else (b, a)
    where = _above(first.curve, second.curve)
    return _sizes(a, b, _choice(where, a.curve, b.curve))


@_rule("maximum", "clamp_min")
def _maximum(func, a, b):
    return _larger(a, b)


@_rule("minimum", "clamp_max")
def _minimum(func, a, b):
    return _larger(a, b, -1.0)


@_rule("clamp")
def _clamp(func, a, min=None, max=None):
    a = a if min is None else _larger(a, min)
    return a if max is None else _larger(a, max, -1.0)


@_rule("relu")
def _relu(func, a):
    return _larger(a, 0.0)


@_rule("gt", "ge")
def _greater(func, a, b):
    like = a if isinstance(a, _Stand) else b
    a, b = _curve(a, like), _curve(b, like)
    return _sizes(a, b, _above(a.curve, b.curve), torch.bool)


@_rule("lt", "le")
def _less(func, a, b):
    return _greater(None, b, a)


@_rule("where")
def _where(func, where, a, b):
    if not isinstance(where, _Sizes):
        raise Unreadable("a choice that is no comparison of sizes")
    parts, one = [], next(
        (v for v in (a, b) if isinstance(v, _Entries | _Factor)), None
    )
    if one is None:
        a, b = _curve(a, where), _curve(b, where)
        both = _sizes(a, b, _Curve.number(1.0))
        return _sizes(where, both, _choice(where.curve, a.curve, b.curve), both.dtype)
    for v, on in ((a, True), (b, False)):
        if v is one or isinstance(v, _Entries | _Factor):
            some = where.curve.map(lambda w, on=on: {0: 1.0} if w is on else {}, 0.0)
            some.degree = where.curve.degree
            some = where.like(where.at, where.source, some, where.array, dtype=torch.float32)  # fmt: skip # noqa: E501
            parts.append(_by(v, some, _multiplied))
        elif _curve(v, where).curve.is_number() != 0.0:
            raise Unreadable("a choice between entries and numbers")
    return parts[0] if len(parts) == 1 else _sum(*parts, 1.0)


@_rule("zeros_like", "ones_like")
def _constant(func, x, **kwargs):
    value = float(func.overloadpacket.__name__ == "ones_like")
    at, dtype = torch.zeros(x.shape, dtype=torch.int64), kwargs.get("dtype") or x.dtype
    args = x.reading, at, dtype, x.device
    return _Sizes(*args, None, _Curve.number(value))


# --- sizes ----------------------------------------------------------------------------


_SIZE = _Curve([math.inf], [{1: 1.0}], 1.0)


@_rule("abs")
def _abs(func, x):
    if isinstance(x, _Sizes):
        return _larger(x, _neg(None, x))
    if not isinstance(x, _Entries):
        raise Unreadable("the size of singular vectors")
    x.read()
    args = x.reading, x.at, x.dtype.to_real(), x.device
    return _Sizes(*args, "each", _SIZE, x.array)


@_rule("sgn")
def _sgn(func, x):
    return _by(x, _abs(None, x), _divided)


def _together(x: torch.Tensor, dim, reading: _Reading) -> torch.Tensor:
    """The voxels of sums along ``dim``, which have to be over all joint entries."""
    dim = range(x.dim()) if dim is None else [dim] if isinstance(dim, int) else dim
    dim = sorted(d % x.dim() for d in dim)
    lines = torch.movedim(x, dim, list(range(len(dim)))).flatten(0, len(dim) - 1)
    voxel, joint = lines % reading.voxels, lines // reading.voxels
    joint = joint.sort(0).values
    every = torch.arange(reading.joint).reshape(-1, *[1] * (joint.dim() - 1))
    if len(joint) != reading.joint or not bool((joint == every).all()):
        raise Unreadable("a norm that is not over all joint entries")
    if not bool((voxel == voxel[:1]).all()):
        raise Unreadable("a norm over voxels")
    return voxel[0]


def _kept(x: torch.Tensor, dim, shape, keepdim: bool) -> torch.Tensor:
    if not keepdim:
        return x
    dim = range(len(shape)) if dim is None else [dim] if isinstance(dim, int) else dim
    dim = {d % len(shape) for d in dim}
    return x.reshape([1 if d in dim else n for d, n in enumerate(shape)])


@_rule("linalg_vector_norm")
def _norm(func, x, ord=2, dim=None, keepdim=False, *, dtype=None):
    if ord != 2 or not isinstance(x, _Entries):
        raise Unreadable("another norm")
    x.read()
    at = _kept(_together(x.at, dim, x.reading), dim, x.shape, keepdim)
    args = x.reading, at, x.dtype.to_real(), x.device
    return _Sizes(*args, "joint", _SIZE, x.array)


@_rule("norm")
def _old_norm(func, x, p=2, dim=None, keepdim=False, dtype=None):
    return _norm(None, x, 2 if p is None else p, dim, keepdim)


@_rule("sum")
def _summed(func, x, dim=None, keepdim=False, *, dtype=None):
    """Of squares of sizes: the square of the norm."""
    square = _Curve([math.inf], [{2: 1.0}])
    if not isinstance(x, _Sizes) or x.source != "each":
        raise Unreadable("a sum that is no norm")
    if len(x.curve.parts) != 1 or not _same(x.curve.parts[0], square.parts[0]):
        raise Unreadable("a sum that is no norm")
    at = _kept(_together(x.at, dim, x.reading), dim, x.shape, keepdim)
    return x.like(at, "joint", x.curve, x.array)


# --- matrices -------------------------------------------------------------------------


@_rule("_linalg_svd")
def _svd(func, x, full_matrices=False, compute_uv=True, *, driver=None):
    if not isinstance(x, _Entries):
        raise Unreadable("singular values of something else")
    x.read()
    r, *lead = x.reading, *x.shape[:-2]
    m, n = x.shape[-2:]
    at = x.at.reshape(-1, m, n)
    if len(at) != 1 or {m, n} != {r.joint, r.voxels}:
        raise Unreadable("singular values of a part of a block")
    joint, voxel = at[0] // r.voxels, at[0] % r.voxels
    if (m, n) != (r.joint, r.voxels) or not bool((joint == joint[:, :1]).all()):
        joint, voxel = joint.T, voxel.T
    fits = joint.shape == (r.joint, r.voxels)
    fits = fits and bool((joint == joint[:, :1]).all() and (voxel == voxel[:1]).all())
    if not fits or joint[:, 0].unique().numel() != r.joint:
        raise Unreadable(
            "singular values of another matrix than joint entries by voxels"
        )
    if voxel[0].unique().numel() != r.voxels:
        raise Unreadable("a voxel twice")
    k = min(m, n)
    if full_matrices and m != n:
        raise Unreadable("all singular vectors: full_matrices=False")
    r.svds += 1
    numbers, one = torch.arange(k), _Curve.number(1.0)
    how = x.dtype, x.device
    U = _Factor(r, numbers.expand(*lead, m, k), *how, "U", r.svds, x, one)
    V = _Factor(r, numbers[:, None].expand(*lead, k, n), *how, "V", r.svds, x, one)
    real = x.dtype.to_real(), x.device
    return U, _Sizes(r, numbers.expand(*lead, k), *real, r.svds, _SIZE, x.array), V


@_rule("diag_embed", "diag")
def _diagonal(func, x, *args):
    if any(args) or not isinstance(x, _Sizes) or not isinstance(x.source, int):
        raise Unreadable("a diagonal matrix of something else than singular values")
    n = x.shape[-1]
    if not torch.equal(x.at, torch.arange(n).expand(x.shape)):
        raise Unreadable("singular values in another order")
    at = torch.zeros(*x.shape, n, dtype=torch.int64)
    return _Factor(x.reading, at, x.dtype, x.device, "D", x.source, None, x.curve)


@_rule("mm", "bmm")
def _product(func, a, b):
    if isinstance(a, _Factor) and isinstance(b, _Factor):
        return _of_factors(a, b)
    if isinstance(a, _Entries) and not isinstance(b, _Stand):
        return _product(None, b.mT, a.mT).mT
    if not isinstance(b, _Entries) or isinstance(a, _Stand):
        raise Unreadable("a product of blocks")
    return _turned(a, b)


def _of_factors(a: _Factor, b: _Factor):
    if a.svd != b.svd:
        raise Unreadable("singular vectors of different matrices")
    gain, pair = _multiplied(a.gain, b.gain), a.which + b.which
    if pair in ("UD", "DV"):
        one = a if pair == "UD" else b
        return one.like(one.at, one.which, one.svd, one.of, gain)
    if pair != "UV":
        raise Unreadable("a product of singular vectors")
    x = a.of
    if x.array != x.reading.array or x.gain is not None:
        raise Unreadable("a block that was replaced")
    x.reading.add(BlockStep(LOWER), _divided(gain, _SIZE))  # times what it was
    return x.like(x.at, x.reading.array, None, None)


def _turned(M: torch.Tensor, x: _Entries) -> _Entries:
    """M x, along the one axis of the block that x has as its rows."""
    x.read()
    r = x.reading
    at = x.at.reshape(-1, *x.shape[-2:])
    M = M.reshape(-1, *M.shape[-2:])
    if x.at.numel() != r.voxels * r.joint or bool((M != M[:1]).any()):
        raise Unreadable("a matrix for a part of a block")
    M, stride = M[0], r.voxels
    if M.is_complex():
        if bool(M.imag.any()):
            raise Unreadable("a complex matrix")
        M = M.real
    M = M.detach().to("cpu", torch.float64)
    n = at.shape[1]
    for axis, side in enumerate(r.sides):  # noqa: B007
        stride //= side
        place = at // stride % side
        first = place[0, :, 0]
        rest = at - place * stride
        if side == n and first.unique().numel() == n:
            if bool((place == first[:, None]).all() and (rest == rest[:, :1]).all()):
                break
    else:
        raise Unreadable("a matrix along something else than one axis of the block")
    if M.shape != (n, n):
        raise Unreadable("a matrix that is not square")
    ordered = torch.empty_like(M)
    ordered[:, first] = M
    for matrix in r.matrices:
        if torch.equal(matrix.mT, ordered) or torch.equal(matrix, ordered):
            back = torch.equal(matrix.mT, ordered)
            r.add(BlockStep(TURN, axis, matrix, back))
            break
    else:
        r.matrices.append(ordered)
        r.add(BlockStep(TURN, axis, ordered))
    # Row i of the result is entry i along the axis, wherever row i of x was.
    at = (rest + torch.arange(n)[:, None] * stride).reshape(x.shape)
    return x.like(at, r.array, None, None)


# --- the function ---------------------------------------------------------------------


def read(
    step: Callable, joint: Sequence[int], sides: Sequence[int], t: float | None = None
) -> list[BlockStep]:
    """The steps of ``step(x, t)`` for an array ``x`` of ``joint`` by ``sides``.  With
    ``t`` None they are for a threshold of one and hold, times it, for any other; a
    function for which that is not so is refused, and can be read for one ``t``."""
    reading = _Reading(math.prod(joint), sides)
    shape = *joint, *sides
    numbers = torch.arange(math.prod(shape)).reshape(shape)
    x = _Entries(reading, numbers, torch.complex64, torch.device("cpu"), 0)
    at = torch.tensor(0)
    size = _Curve.number(1.0 if t is None else t, 1.0)
    limit = _Sizes(reading, at, torch.float32, x.device, None, size)
    with torch.no_grad():
        out = step(x, limit)
    if not isinstance(out, _Entries) or out.shape != x.shape:
        raise Unreadable("a result that is no block")
    out.read()
    if not torch.equal(out.at, numbers):
        raise Unreadable("entries in another order")
    if t is None and any(g is not None and g.degree != 0 for g in reading.gains):
        raise Unreadable("another function for every threshold")
    return reading.steps
