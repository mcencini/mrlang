"""Sums, stacks and blocks of linear operators.

``A + B``, ``A - B``, ``-A``, ``2 * A``, ``A / 2``, ``A ** 2`` and
``concatenate``, ``stack``, ``hstack``, ``block_diag``, ``block`` give
operators like any other: they have ``.H`` and ``.N``, compose with ``@``,
are differentiable and say in ``plan()`` what they run.

All of them are one class, ``_Block``: a list of operators, each reading the
whole input or its own part of one axis, and adding to the whole output or
writing its own part of one axis.  The terms are planned, fused and run in
slabs one by one; results are accumulated in place, so beyond the output one
term's result is held at a time.

What can be known from the algebra is not computed: numbers are gathered into
one factor (or into the terms of a sum), a term that occurs twice is applied
once, zeros and identities cost nothing, and the normal operator of a stack is
the sum of the normal operators of its rows, each in its own fused form.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from numbers import Number

import torch

from ._autograd import remember, remember_adjoint
from ._call import extension
from ._linop import LinearOperator, RealPart, _Adjoint, _Compose, _product
from ._origin import noted


def _plain(value) -> float | complex:
    """A Python number, real where it is real."""
    value = complex(value)
    return value.real if value.imag == 0 else value


class Identity(LinearOperator):
    """The identity on tensors of ``shape``.  In a product it disappears and
    in a sum it costs one vector update: ``A.N + 0.1 * mr.Identity(A.ishape)``."""

    _native = True
    _any_precision = True
    _label = "a vector update"

    def __init__(self, shape: Sequence[int]) -> None:
        self.ishape = self.oshape = tuple(shape)

    @property
    def H(self) -> LinearOperator:
        return self

    @property
    def N(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return x.clone()


class Zero(LinearOperator):
    """The operator whose output is zero, from ``ishape`` (default: the same
    as ``oshape``) to ``oshape``."""

    _native = True
    _any_precision = True
    _label = "nothing to compute"

    def __init__(
        self, oshape: Sequence[int], ishape: Sequence[int] | None = None
    ) -> None:
        self.oshape = tuple(oshape)
        self.ishape = self.oshape if ishape is None else tuple(ishape)

    def _reversed(self) -> LinearOperator:
        return Zero(self.ishape, self.oshape)

    @property
    def N(self) -> LinearOperator:
        return Zero(self.ishape)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.oshape, dtype=x.dtype, device=x.device)


class _Scale(LinearOperator):
    """Multiplication by a number."""

    _native = True
    _any_precision = True
    _label = "in place"

    def __init__(self, value: float | complex, shape: Sequence[int]) -> None:
        self.value = _plain(value)
        self.ishape = self.oshape = tuple(shape)

    @property
    def H(self) -> LinearOperator:
        if isinstance(self.value, float):
            return self
        return super().H

    def _own_adjoint(self) -> bool:
        return not self.value.imag

    def _reversed(self) -> LinearOperator:
        return _Scale(self.value.conjugate(), self.ishape)

    def _split(self, present: bool):
        if not present:
            return None
        return True, lambda n, take: _Scale(self.value, (n, *self.ishape[1:]))

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.value

    def _name(self) -> str:
        return _number(self.value)


def _number(value: float | complex) -> str:
    return f"{value:g}" if isinstance(value, float) else f"({value:g})"


def _unscaled(op: LinearOperator) -> tuple[float | complex, LinearOperator]:
    """``op`` as a number times an operator."""
    if isinstance(op, _Scale):
        return op.value, Identity(op.ishape)
    if isinstance(op, _Compose) and isinstance(op.factors[0], _Scale):
        rest = _product(op.factors[1:] or [Identity(op.ishape)])
        return op.factors[0].value, rest
    return 1.0, op


@noted
def scaled(value, op: LinearOperator) -> LinearOperator:
    """``value * op``, with the number merged into what ``op`` already has."""
    return remember(_total([(value, op)]), "sum", [(value, op)])


class _Block(LinearOperator):
    """Terms ``a_i A_i`` between parts of an input and parts of an output.

    ``iaxis``: the axis along which the terms' inputs are laid end to end, or
    None when they all read the whole input; ``oaxis`` the same for outputs,
    None when they add up.  With ``inew`` (``onew``) that axis is one the
    terms do not have, with an entry per term.
    """

    _native = True
    _any_precision = True
    adjoint = False

    @property
    def toeplitz(self) -> bool:
        """Whether ``A^H A`` in a product is replaced by ``N``: when the
        blocks do not meet in the output, it is their own normal operators
        (a function per item of a dynamic series, no samples)."""
        return self.oaxis is not None

    def __init__(
        self,
        terms: list[tuple[float | complex, LinearOperator]],
        iaxis: int | None = None,
        oaxis: int | None = None,
        inew: bool = False,
        onew: bool = False,
    ) -> None:
        self.terms = terms
        self.iaxis, self.oaxis, self.inew, self.onew = iaxis, oaxis, inew, onew
        self.ishape, self._iparts = _laid_out([t.ishape for _, t in terms], iaxis, inew)
        self.oshape, self._oparts = _laid_out([t.oshape for _, t in terms], oaxis, onew)

    def _like(self, terms) -> _Block:
        return _Block(terms, self.iaxis, self.oaxis, self.inew, self.onew)

    @property
    def _label(self) -> str:
        if self.iaxis is None and self.oaxis is None:
            return f"sum of {len(self.terms)} terms"
        return f"{len(self.terms)} blocks"

    _made_of_others = True

    def _own_adjoint(self) -> bool:
        """A sum, or blocks along the diagonal, of terms that are theirs."""
        where = (self.iaxis, self.inew) == (self.oaxis, self.onew)
        return super()._own_adjoint() or (
            where and all(not a.imag and t._own_adjoint() for a, t in self.terms)
        )

    def _reversed(self) -> LinearOperator:
        terms = [(_plain(complex(a).conjugate()), t.H) for a, t in self.terms]
        new = _Block(terms, self.oaxis, self.iaxis, self.onew, self.inew)
        return remember_adjoint(new, self)

    def _normal(self) -> LinearOperator:
        """Blocks that do not meet in the output do not meet in ``A^H A``: it
        is the sum (one input) or the block diagonal (an input each) of the
        terms' own normal operators, in their own fused forms."""
        if self.oaxis is None:
            return self._squared()
        if self.iaxis is None:
            return _normals(self.terms)
        terms = [(abs(a) ** 2, t.N) for a, t in self.terms]
        return _Block(terms, self.iaxis, self.iaxis, self.inew, self.inew)

    def _apply_native(self, x: torch.Tensor, run=None, into=None) -> torch.Tensor:
        """``into``: where the parts of the output go."""
        if self.oaxis is None:
            return self._summed(x, run)
        if run is None:
            from ._apply import _run as run

        out = into
        if out is None:
            out = torch.empty(self.oshape, dtype=x.dtype, device=x.device)
        for (a, op), ipart, opart in zip(
            self.terms, self._iparts, self._oparts, strict=True
        ):
            source = _part(x, self.iaxis, self.inew, ipart)
            target = _part(out, self.oaxis, self.onew, opart)
            if isinstance(op, Zero):
                target.zero_()
                continue
            if isinstance(op, Identity):
                y = source
            else:
                y = run(op, source, out=target if target.is_contiguous() else None)
            if y is not target:
                target.copy_(y)
            if a != 1:
                target.mul_(a)
            y = None  # before the next term makes its own
        return out

    def _summed(self, x: torch.Tensor, run) -> torch.Tensor:
        """The terms added up in one array, by the kernels themselves where they
        can: no term then has an array of its own.  A number in front of a term is
        put on what is there already, ``a A + b B = b ((a / b) A + B)``."""
        from ._apply import _run

        inside = run is None  # not while gradients are recorded
        run = run or _run
        out, by = None, 1.0  # the sum so far is ``by * out``
        plain = []
        for (a, op), ipart in zip(self.terms, self._iparts, strict=True):
            source = _part(x, self.iaxis, self.inew, ipart)
            if isinstance(op, Identity):
                plain.append((a, source))
            elif isinstance(op, Zero):
                continue
            elif out is None:
                out = run(op, source)
                if inside and a != 0:
                    by = a
                    out = out if _owns_result(op) else out.clone()
                elif a != 1:
                    out = out * a
                elif not _owns_result(op):
                    out = out.clone()
            elif not inside:
                out.add_(run(op, source), alpha=a)
            else:
                if a != by and 1e-6 < abs(by / a if a else 0) < 1e6:
                    out.mul_(by / a)
                    by = a
                into = out if a == by and out.is_contiguous() else None
                y = run(op, source, out=into, add=into is not None)
                if y is not out:
                    out.add_(y, alpha=a / by)
                y = None  # before the next term makes its own
        if out is not None and by != 1:
            out.mul_(by)
        for a, y in plain:
            if out is None:
                out = y * a if a != 1 else y.clone()
            else:
                out.add_(y, alpha=a)
        if out is None:
            out = torch.zeros(self.oshape, dtype=x.dtype, device=x.device)
        return out

    def _split(self, present: bool):
        """A sum whose terms all make the leading axis (segments over the coils),
        or all sum it away, does so an entry at a time: a slab of the sum is the
        sum of the terms' slabs.  Of other sums the terms go in slabs."""
        from ._stream import _product, _restrict, _unsliced

        if self.iaxis is not None or self.oaxis is not None:
            return None
        count = (self.ishape if present else self.oshape)[0]
        sums = []
        for a, term in self.terms:
            there, parts = present, []
            for f in reversed(term._factors()):
                # A sum over the axis is one over the slabs too, but only what is
                # linear in it may follow: it is not made a second time.
                got = _restrict(f, there) if there or not present else None
                if got is None:
                    if there:
                        return None
                    parts.append(lambda n, take, f=f: _unsliced(f, take))
                    continue
                if not (got[0] or present):
                    return None
                if got[0] and not there and f.oshape[0] != count:
                    return None
                there = got[0]
                parts.append(got[1])
            if there == present:
                return None
            sums.append((a, parts))

        def build(n, take):
            if getattr(take, "probe", False):  # asked which weights are sliced
                for part in (part for _, parts in sums for part in parts):
                    part(n, take)
                return self
            slabs = [(a, [part(n, take) for part in parts]) for a, parts in sums]
            return _Block([(a, _product(factors)) for a, factors in slabs])

        return not present, build

    def _name(self) -> str:
        if self.iaxis is None and self.oaxis is None:
            text = ""
            for i, (a, t) in enumerate(self.terms):
                negative = isinstance(a, float) and a < 0
                size = -a if negative else a
                if i:
                    text += " - " if negative else " + "
                elif negative:
                    text += "-"
                text += ("" if size == 1 else _number(size) + " ") + t._name()
            return text
        kind = (
            "block_diag"
            if None not in (self.iaxis, self.oaxis)
            else ("hstack" if self.oaxis is None else "concatenate")
        )
        if self.onew or self.inew:
            kind = "stack" if self.iaxis is None else "stack.H"
        names = [scaled(a, t)._name() for a, t in self.terms]
        if len(names) > 4:
            names = [*names[:2], f"... {len(names)} operators"]
        return f"{kind}({', '.join(names)})"


def _normals(terms: list[tuple[float | complex, LinearOperator]]) -> LinearOperator:
    """The sum of ``|a_i|^2 A_i^H A_i``.  Where encodings of one image have the coils
    in common it is one encoding whose weights are the sum of theirs (ShareEnds in
    NormalRules.cpp): they are added up one by one, and what was made for one of
    them alone, a convolution's function, does not stay."""
    parts = [(t, *t._factors()) for _, t in terms]
    new = [[p for p in each if "N" not in p._kept] for each in parts]
    out, rest = None, [(abs(a) ** 2, t) for a, t in terms]
    while rest:
        a, t = rest.pop(0)
        one = scaled(a, t.N)
        both = one if out is None else total([(1.0, out), (1.0, one)])
        if out is not None and isinstance(both, _Block):  # nothing in common
            return total([(1.0, out), (1.0, one), *((b, s.N) for b, s in rest)])
        out = both
        done = len(terms) - len(rest)
        for part in itertools.chain(*new[: done if done > 1 else 0]):
            part._kept.pop("N", None)
    return out


class _MovedBlock(LinearOperator):
    """Blocks whose parts are read from, or written to, where a ``Permute`` before or
    behind them has the entries: frames made one after the other and stored coils
    first.  The output is there once, not once more in another order."""

    _native = True
    _any_precision = True

    def __init__(self, block: _Block, before: list, behind: list) -> None:
        self.block, self.terms = block, block.terms
        self.before, self.behind = before, behind  # in order of application
        self.ishape = (before or [block])[0].ishape
        self.oshape = (behind or [block])[-1].oshape

    @property
    def _label(self) -> str:
        return f"{self.block._label}, each where its entries lie"

    def _name(self) -> str:
        parts = [*reversed(self.behind), self.block, *reversed(self.before)]
        return " @ ".join(f._name() for f in parts)

    def _reversed(self) -> LinearOperator:
        moves = [f.H for f in reversed(self.behind)], [
            f.H for f in reversed(self.before)
        ]
        return _MovedBlock(self.block._reversed(), *moves)

    def _seen(self, x: torch.Tensor) -> torch.Tensor:
        """The input as the blocks take it, without a copy."""
        for f in self.before:
            x = f.H._looked_at(x)
        return x

    def _placed(self, out: torch.Tensor) -> torch.Tensor:
        """The output as the blocks leave it."""
        for f in reversed(self.behind):
            out = f._looked_at(out)
        return out

    def _apply_native(self, x: torch.Tensor, run=None) -> torch.Tensor:
        x = self._seen(x)
        if not self.behind:
            return self.block._apply_native(x, run)
        out = torch.empty(self.oshape, dtype=x.dtype, device=x.device)
        self.block._apply_native(x, run, self._placed(out))
        return out


def _whole_real(f: LinearOperator):
    """The ``RealPart`` that ``f`` or its adjoint is, if it takes every entry."""
    part = f.op if isinstance(f, _Adjoint) else f
    fits = type(part) is RealPart and part.count == part.ishape[0]
    return part if fits and getattr(part, "_live", None) is None else None


def _real_inside(block: _Block, real: LinearOperator, between: list, ahead: bool):
    """``block`` with the real part ``real`` taken by each term of its part, or None.
    ``between``: the moves of axes that lie between the two; ``ahead``: whether the
    images are the input.  Then there is one real image at a time, not a series."""
    from ._shape import Reshape

    if not ahead and any(complex(a).imag for a, _ in block.terms):
        return None  # i times a real part is not the real part of i times it
    axis, new, parts = block.iaxis, block.inew, block._iparts
    if not ahead:
        axis, new, parts = block.oaxis, block.onew, block._oparts
    scale = _whole_real(real).scale
    if scale is not None:
        scale = scale.expand(real.ishape)
        try:
            for f in between if ahead else reversed(between):
                scale = (f.H if ahead else f)._looked_at(scale)
        except RuntimeError:
            return None
    terms = []
    for (a, t), part in zip(block.terms, parts, strict=True):
        shape, own = t.ishape if ahead else t.oshape, None
        if isinstance(t, Zero):
            terms.append((a, t))
            continue
        if scale is not None:
            own = _part(scale, axis, new, part)
            while own.dim() > 1 and own.stride(0) == 0:
                own = own[0]  # the same for all entries
            if not own.is_contiguous():
                return None  # it would be there twice
        # As (entries that share the scale, its lines, a line): one form for all.
        line = shape[-1]
        lines = 1 if own is None else own.numel() // line
        lay = (math.prod(shape) // (lines * line), lines, line)
        one = RealPart(lay, lay[0], None if own is None else own.reshape(lay[1:]))
        one = one.H if isinstance(real, _Adjoint) else one
        one = [Reshape(shape, one.oshape), one, Reshape(one.ishape, shape)]
        terms.append((a, _product([t, *one] if ahead else [*one, t])))
    return block._like(terms)


#: Steps more for each block on a card where it takes its own part of the output, of the
#: input, or the real part, and the launches a step costs with what Python adds.  A40,
#: 200 frames of 64^2 and 40 of 192^2: 14, 40 and 55 us a frame.
OUTPUT, INPUT, REAL = 1, 3, 4
LAUNCHES = 2.4


def _worth(block: _Block, steps: int, shape: Sequence[int], device) -> bool:
    """Whether the blocks take over a pass over a series of ``shape``, which is there
    twice otherwise.  On a card a pass costs little beside a few launches for each of
    many small blocks: 200 frames of 64^2, the adjoint with 8 coils, took 13.5 ms
    for 4.6 on an A40, and 6 volumes of 192^3 58 for 57 in 2 GiB less."""
    if device.type != "cuda":
        return True
    from . import _choices, _stream

    held = 8 * math.prod(shape)
    if held > _stream.available(device) // 4:
        return True
    m, count = _choices.machine(device), len(block.terms)
    most = 8 * max(math.prod(block.ishape), math.prod(block.oshape))
    step = LAUNCHES * m.launch * count
    # The blocks themselves: at least a pass each for maps, transforms and pattern.
    apart = 8 * most / m.memory + 3 * step
    times = apart, apart + steps * step
    return extension().taken(times, (held + most, most)) == 1


def moved(order: list[LinearOperator], device: torch.device) -> list[LinearOperator]:
    """``order``, factors in order of application, with the moves of axes beside blocks
    made by the blocks themselves, where every part lies at even distances then, and
    with the real part of a series taken by each block, where that pays (``_worth``).
    """
    from ._shape import Permute, Reshape

    def moves(run: list) -> bool:
        return any(not f._view for f in run)

    def there(shape, look) -> bool:
        try:
            look(torch.empty(shape, device="meta"))
        except RuntimeError:
            return False
        return True

    out: list[LinearOperator] = []
    at = 0
    while at < len(order):
        f = order[at]
        at += 1
        if type(f) is not _Block:
            out.append(f)
            continue
        before, behind = [], []
        while f.iaxis is not None and out:
            if type(out[-1]) in (Permute, Reshape):
                before.insert(0, out.pop())
                continue
            real = _whole_real(out[-1]) and _worth(f, REAL, f.ishape, device)
            real = real and _real_inside(f, out[-1], before, True)
            if not real:
                break
            f = real
            out.pop()
        while f.oaxis is not None and at < len(order):
            if type(order[at]) not in (Permute, Reshape):
                real = _whole_real(order[at]) and _worth(f, REAL, f.oshape, device)
                real = real and _real_inside(f, order[at], behind, False)
                if not real:
                    break
                f = real
            else:
                behind.append(order[at])
            at += 1
        first = before if moves(before) and _worth(f, INPUT, f.ishape, device) else []
        if first and not there(first[0].ishape, _MovedBlock(f, first, [])._seen):
            first = []
        last = behind if moves(behind) and _worth(f, OUTPUT, f.oshape, device) else []
        if last and not there(last[-1].oshape, _MovedBlock(f, [], last)._placed):
            last = []
        out += [] if first else before
        out.append(_MovedBlock(f, first, last) if first or last else f)
        out += [] if last else behind
    return out


def _laid_out(shapes, axis: int | None, new: bool):
    """The shape of parts laid along an axis, and where each part is on it."""
    if axis is None:
        return shapes[0], [None] * len(shapes)
    if new:
        first = shapes[0]
        return (*first[:axis], len(shapes), *first[axis:]), list(range(len(shapes)))
    parts, at = [], 0
    for s in shapes:
        parts.append((at, s[axis]))
        at += s[axis]
    first = shapes[0]
    return (*first[:axis], at, *first[axis + 1 :]), parts


def _part(x: torch.Tensor, axis: int | None, new: bool, part) -> torch.Tensor:
    if axis is None:
        return x
    return x.select(axis, part) if new else x.narrow(axis, *part)


def _owns_result(op: LinearOperator) -> bool:
    """Whether what ``op`` returns may be overwritten.  A function of the
    user's may return its input, or something it keeps."""
    from ._torchop import TorchOp

    return not isinstance(op._factors()[0], TorchOp)


@noted
def total(terms: list[tuple[float | complex, LinearOperator]]) -> LinearOperator:
    """The sum of ``a_i A_i``, with nested sums opened, equal terms gathered
    and zeros dropped: OpenSums and GatherTerms in NormalRules.cpp."""
    return remember(_total(terms), "sum", list(terms))


def _total(terms: list[tuple[float | complex, LinearOperator]]) -> LinearOperator:
    from ._rewrite import added

    shapes = {(t.ishape, t.oshape) for _, t in terms}
    if len(shapes) > 1:
        raise ValueError(
            "operators that are added must have the same shapes, not "
            + " and ".join(f"{i} -> {o}" for i, o in sorted(shapes))
        )
    found, blocks = added(terms)
    if not found:
        return Zero(terms[0][1].oshape, terms[0][1].ishape)
    parts = [(_plain(a), op) for a, op in found]
    if blocks is not None:
        return blocks._like(parts)
    parts = [(a, _unscaled(op)[1]) for a, op in parts]
    if len(parts) > 1:
        return _Block(parts)
    value, op = parts[0]
    if value == 1:
        return op
    if isinstance(op, _Block):  # what was left of several: the number goes in
        return _total(parts)
    number = _Scale(value, op.oshape)
    return remember(_Compose([number, op]), "product", [number, op])


def _operators(ops, what: str) -> list[LinearOperator]:
    ops = list(ops)
    if not ops:
        raise ValueError(f"{what} needs at least one operator")
    for op in ops:
        if not isinstance(op, LinearOperator):
            raise TypeError(f"{what} takes linear operators, not {type(op).__name__}")
    return ops


def _axis(axis: int, rank: int) -> int:
    if not -rank <= axis < rank:
        raise ValueError(f"axis {axis} is out of range for {rank} axes")
    return axis % rank


def _agree(shapes, axis: int | None, what: str) -> None:
    """All shapes equal, except along ``axis``."""
    seen = {
        s if axis is None else (len(s), *s[:axis], None, *s[axis + 1 :]) for s in shapes
    }
    if len(seen) > 1:
        where = "" if axis is None else f" except along axis {axis}"
        raise ValueError(f"{what} must agree{where}, not {', '.join(map(str, shapes))}")


@noted
def concatenate(ops: Sequence[LinearOperator], axis: int = 0) -> LinearOperator:
    """Every operator on the same input, outputs concatenated along ``axis``.

    ``torch.cat`` of the outputs; the normal operator is the sum of the
    operators' own.
    """
    ops = _operators(ops, "concatenate")
    if len(ops) == 1:
        return ops[0]
    axis = _axis(axis, len(ops[0].oshape))
    _agree([op.ishape for op in ops], None, "the inputs of concatenated operators")
    _agree([op.oshape for op in ops], axis, "the outputs of concatenated operators")
    return _Block([_unscaled(op) for op in ops], None, axis)


@noted
def stack(ops: Sequence[LinearOperator], axis: int = 0) -> LinearOperator:
    """Every operator on the same input, outputs stacked on a new ``axis``."""
    ops = _operators(ops, "stack")
    axis = _axis(axis, len(ops[0].oshape) + 1)
    _agree([op.ishape for op in ops], None, "the inputs of stacked operators")
    _agree([op.oshape for op in ops], None, "the outputs of stacked operators")
    return _Block([_unscaled(op) for op in ops], None, axis, onew=True)


@noted
def hstack(ops: Sequence[LinearOperator], axis: int = 0) -> LinearOperator:
    """The input split between the operators along ``axis``, outputs added:
    ``[A B] [x; y] = A x + B y``."""
    ops = _operators(ops, "hstack")
    if len(ops) == 1:
        return ops[0]
    axis = _axis(axis, len(ops[0].ishape))
    _agree([op.ishape for op in ops], axis, "the inputs of operators in a row")
    _agree([op.oshape for op in ops], None, "the outputs of operators in a row")
    return _Block([_unscaled(op) for op in ops], axis, None)


@noted
def block_diag(
    ops: Sequence[LinearOperator], axis: int = 0, domain_axis: int | None = None
) -> LinearOperator:
    """Every operator from its own part of the input to its own part of the
    output.  Outputs are laid along ``axis`` and inputs along ``domain_axis``
    (default: the same)."""
    ops = _operators(ops, "block_diag")
    if len(ops) == 1:
        return ops[0]
    domain_axis = _axis(axis if domain_axis is None else domain_axis, len(ops[0].ishape))  # fmt: skip # noqa: E501
    axis = _axis(axis, len(ops[0].oshape))
    _agree([op.ishape for op in ops], domain_axis, "the inputs of diagonal blocks")
    _agree([op.oshape for op in ops], axis, "the outputs of diagonal blocks")
    return _Block([_unscaled(op) for op in ops], domain_axis, axis)


@noted
def block(rows: Sequence[Sequence[LinearOperator]], axis: int = 0) -> LinearOperator:
    """A matrix of operators: each row an ``hstack``, the rows concatenated.
    Use ``Zero`` for empty places."""
    rows = [list(row) for row in rows]
    if not rows or len({len(row) for row in rows}) != 1 or not rows[0]:
        raise ValueError("block needs rows of operators, all of the same length")
    return concatenate([hstack(row, axis) for row in rows], axis)


def is_number(value) -> bool:
    return isinstance(value, Number) or (
        isinstance(value, torch.Tensor) and value.dim() == 0
    )
