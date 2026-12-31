"""Operators that rearrange or restrict a tensor, and convolution.

Names, arguments, checks and boundary rules are bartorch's
(``linop/_shape.py``, ``linop/_signal.py`` and ``_slicing`` in
``linop/_base.py``); the convolution is planned as in BART's
``src/num/conv.c``.  src/tests/test_against_bartorch.py compares them.

The rearrangements run as PyTorch copies between the compiled kernels around
them, and return memory of their own, never a view of their input.  One that
leaves every entry where it is (``_view``) is no step at all inside a product:
the kernel after it reads what the one before it wrote.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._linop import FFT, Diagonal, LinearOperator, _Adjoint, _once, as_given, bare
from ._origin import noted


class _Moves(LinearOperator):
    """An operator whose entries are copied, at most added up, by PyTorch."""

    _native = True
    _any_precision = True
    adjoint = False
    _view = False  # the entries stay in the order they lie in memory

    @property
    def _label(self) -> str:
        return "the same memory" if self._view else "a copy"

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _name(self) -> str:
        return type(self).__name__ + (".H" if self.adjoint else "")


class _Rearranges(_Moves):
    """Every entry at a place of its own."""

    def _looked_at(self, w: torch.Tensor) -> torch.Tensor:
        """``w`` of the output's shape as the input has it, without a copy."""
        raise NotImplementedError

    def _under(self, count: int) -> _Rearranges:
        """The same behind an axis of ``count``."""
        raise NotImplementedError

    def _before(self, weights: LinearOperator) -> torch.Tensor | None:
        adjoint = isinstance(weights, _Adjoint)
        w = as_given(bare(weights.op if adjoint else weights)).expand(self.oshape)
        w = w.conj() if adjoint else w
        try:
            return self._looked_at(w)
        except RuntimeError:  # they vary along a part of an axis there
            return None

    def _takes(self, weights: LinearOperator) -> bool:
        return self._before(weights) is not None

    def _taken(self, weights: LinearOperator) -> LinearOperator:
        return Diagonal(_once(self._before(weights)), self.ishape)


class Permute(_Rearranges):
    """Rearrange the axes: axis ``i`` of the output is axis ``order[i]`` of
    the input, as in ``torch.permute``."""

    def __init__(self, shape: Sequence[int], order: Sequence[int]) -> None:
        self.ishape = tuple(shape)
        rank = len(self.ishape)
        self.order = tuple(int(o) for o in order)
        if any(not -rank <= o < rank for o in self.order) or sorted(
            o % rank for o in self.order
        ) != list(range(rank)):
            raise ValueError(f"{tuple(order)} is not a permutation of {rank} axes")
        self.order = tuple(o % rank for o in self.order)
        self.oshape = tuple(self.ishape[o] for o in self.order)
        long = [o for o in self.order if self.ishape[o] != 1]
        self._view = long == sorted(long)

    def _reversed(self) -> LinearOperator:
        back = sorted(range(len(self.order)), key=self.order.__getitem__)
        return Permute(self.oshape, back)

    def _unitary(self):
        back = tuple(sorted(range(len(self.order)), key=self.order.__getitem__))
        this = (Permute, self.ishape, tuple(self.order))
        return this, (Permute, self.oshape, back), True, True

    def _split(self, present: bool):
        if not present or self.order[0] != 0:
            return None
        return True, lambda n, take: Permute((n, *self.ishape[1:]), self.order)

    def _under(self, count: int) -> LinearOperator:
        return Permute((count, *self.ishape), (0, *(o + 1 for o in self.order)))

    def _looked_at(self, w: torch.Tensor) -> torch.Tensor:
        return w.permute(sorted(range(len(self.order)), key=self.order.__getitem__))

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(self.order).clone(memory_format=torch.contiguous_format)


class Reshape(_Rearranges):
    """The same entries, in C order, as a tensor of ``oshape``."""

    _view = True

    def __init__(self, oshape: Sequence[int], ishape: Sequence[int]) -> None:
        self.oshape, self.ishape = tuple(oshape), tuple(ishape)
        if math.prod(self.oshape) != math.prod(self.ishape):
            raise ValueError(
                f"cannot reshape {self.ishape} to {self.oshape}: "
                f"{math.prod(self.ishape)} elements against {math.prod(self.oshape)}"
            )

    def _reversed(self) -> LinearOperator:
        return Reshape(self.ishape, self.oshape)

    def _unitary(self):
        this = (Reshape, self.ishape, self.oshape)
        return this, (Reshape, self.oshape, self.ishape), True, True

    def _split(self, present: bool):
        if not present or self.ishape[:1] != self.oshape[:1] or not self.ishape:
            return None
        shapes = self.oshape[1:], self.ishape[1:]
        return True, lambda n, take: Reshape(*((n, *shape) for shape in shapes))

    def _under(self, count: int) -> LinearOperator:
        return Reshape((count, *self.oshape), (count, *self.ishape))

    def _looked_at(self, w: torch.Tensor) -> torch.Tensor:
        return w.view(self.ishape)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return x.clone().reshape(self.oshape)


class Extract(_Moves):
    """The block of ``oshape`` that starts at ``start``; the adjoint fills
    with zeros outside it.  ``A[key]`` builds one."""

    def __init__(
        self, start: Sequence[int], oshape: Sequence[int], ishape: Sequence[int]
    ) -> None:
        self.oshape, self.ishape = tuple(oshape), tuple(ishape)
        self.start = tuple(int(s) for s in start)
        if not len(self.start) == len(self.oshape) == len(self.ishape):
            raise ValueError(
                f"extracting keeps the axes it has: {self.ishape}, {self.oshape} and "
                f"the start {self.start} differ in rank"
            )
        for axis, (begin, width, full) in enumerate(
            zip(self.start, self.oshape, self.ishape, strict=True)
        ):
            if begin < 0 or begin + width > full:
                raise ValueError(
                    f"axis {axis}: a block of {width} from {begin} "
                    f"does not fit in {full}"
                )

    def _split(self, present: bool):
        if not present or self.ishape[0] != self.oshape[0]:
            return None
        start, small, large = self.start, self.oshape, self.ishape
        if self.adjoint:
            small, large = large, small

        def build(n, take):
            op = Extract(start, (n, *small[1:]), (n, *large[1:]))
            return op.H if self.adjoint else op

        return True, build

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        block = self.ishape if self.adjoint else self.oshape
        where = tuple(slice(s, s + n) for s, n in zip(self.start, block, strict=True))
        if not self.adjoint:
            return x[where].clone(memory_format=torch.contiguous_format)
        out = torch.zeros(self.oshape, dtype=x.dtype, device=x.device)
        out[where] = x
        return out


#: numpy's names for the ways to fill the samples a shift vacates.
_FILLS = ("wrap", "constant", "symmetric", "reflect")


class Roll(_Moves):
    """Shift by ``shift`` samples along ``axis``, towards higher indices when
    positive.

    ``mode="wrap"`` is ``torch.roll`` and unitary.  With the others the
    samples shifted out are dropped, and the vacated ones are filled with
    zeros (``"constant"``) or by mirroring, under numpy's padding names.
    """

    def __init__(
        self, shape: Sequence[int], shift: int, axis: int = -1, mode: str = "wrap"
    ) -> None:
        self.ishape = self.oshape = tuple(shape)
        rank = len(self.ishape)
        if not -rank <= axis < rank:
            raise ValueError(f"axis {axis} is out of range for {rank} axes")
        if mode not in _FILLS:
            raise ValueError(f"mode {mode!r} is not one of {_FILLS}")
        self.shift, self.axis, self.mode = int(shift), axis % rank, mode
        n = self.ishape[self.axis]
        most = n - 1 if mode == "reflect" else n
        if mode != "wrap" and abs(self.shift) > most:
            raise ValueError(
                f"a shift of {shift} is more than the {most} samples {mode!r} can fill "
                f"on an axis of {n}"
            )

    def _reversed(self) -> LinearOperator:
        if self.mode == "wrap":
            return Roll(self.ishape, -self.shift, self.axis)
        return super()._reversed()

    def _unitary(self):
        if self.mode != "wrap":
            return None
        there, n = (Roll, self.ishape, self.axis), max(self.ishape[self.axis], 1)
        return (*there, self.shift % n), (*there, -self.shift % n), True, True

    def _split(self, present: bool):
        if not present or self.axis == 0:
            return None

        def build(n, take):
            shape = (n, *self.ishape[1:])
            if self.mode == "wrap":
                return Roll(shape, self.shift, self.axis)
            op = Roll(shape, self.shift, self.axis, self.mode)
            return op.H if self.adjoint else op

        return True, build

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        n, s = self.ishape[self.axis], abs(self.shift)
        if self.mode == "wrap":
            return torch.roll(x, self.shift, self.axis)
        # What is kept, where it goes, what is vacated, and what fills it.
        edge = int(self.mode == "reflect")  # reflect leaves the edge sample out
        if self.shift >= 0:
            kept, moved, vacated, source = (0, n - s), (s, n - s), (0, s), (edge, s)
        else:
            kept, moved = (s, n - s), (0, n - s)
            vacated, source = (n - s, s), (n - s - edge, s)
        out = torch.zeros_like(x)
        if self.adjoint:
            out.narrow(self.axis, *kept).copy_(x.narrow(self.axis, *moved))
            if self.mode != "constant":
                folded = x.narrow(self.axis, *vacated).flip(self.axis)
                out.narrow(self.axis, *source).add_(folded)
            return out
        out.narrow(self.axis, *moved).copy_(x.narrow(self.axis, *kept))
        if self.mode != "constant":
            mirrored = x.narrow(self.axis, *source).flip(self.axis)
            out.narrow(self.axis, *vacated).copy_(mirrored)
        return out


def _slicing(key, shape: tuple[int, ...]):
    """Where each axis's block starts, how wide it is, and which axes go
    away, for ``A[key]``.  From bartorch's ``linop/_base.py``."""
    keys = list(key) if isinstance(key, tuple) else [key]
    if sum(1 for k in keys if k is Ellipsis) > 1:
        raise IndexError("only one ... is allowed in an index")
    if any(k is Ellipsis for k in keys):
        at = next(i for i, k in enumerate(keys) if k is Ellipsis)
        keys[at : at + 1] = [slice(None)] * (len(shape) - (len(keys) - 1))
    if len(keys) > len(shape):
        raise IndexError(f"{len(keys)} indices for an operator with {len(shape)} axes")
    keys += [slice(None)] * (len(shape) - len(keys))

    start, block, drop = [], [], set()
    for axis, (k, size) in enumerate(zip(keys, shape, strict=True)):
        if isinstance(k, int) and not isinstance(k, bool):
            index = k + size if k < 0 else k
            if not 0 <= index < size:
                raise IndexError(
                    f"index {k} is out of range for axis {axis} of size {size}"
                )
            start.append(index)
            block.append(1)
            drop.add(axis)
        elif isinstance(k, slice):
            if k.step not in (None, 1):
                raise IndexError("a slice of an operator takes no step other than one")
            begin, stop, _ = k.indices(size)
            if stop <= begin:
                raise IndexError(
                    f"axis {axis} would be empty, which is not an operator"
                )
            start.append(begin)
            block.append(stop - begin)
        else:
            raise IndexError(
                f"an operator takes integers, slices and ..., not {type(k).__name__}"
            )
    return tuple(start), tuple(block), drop


def restricted(op: LinearOperator, key) -> LinearOperator:
    """``A[key]``: the operator whose output is ``A(x)[key]``."""
    start, block, drop = _slicing(key, op.oshape)
    out = op if block == op.oshape else Extract(start, block, op.oshape) @ op
    if drop:
        kept = tuple(n for axis, n in enumerate(block) if axis not in drop)
        out = Reshape(kept or (1,), block) @ out
    return out


def _fast_size(n: int) -> int:
    """The next even size with no prime factor above 7, which FFTs like."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1 and (n % 2 == 0 or n == 1):
            return n
        n += 1


#: numpy's names for BART's CONV_CYCLIC, TRUNCATED, VALID and EXTENDED.
_CONV_MODES = ("wrap", "same", "valid", "full")
_CONV_DIRECTIONS = ("symmetric", "causal", "anticausal")


@noted
def Convolve(  # noqa: N802  (it is a constructor)
    kernel: torch.Tensor,
    shape: Sequence[int],
    axes: int | Sequence[int],
    mode: str = "same",
    direction: str | None = None,
) -> LinearOperator:
    """Convolution of tensors of ``shape`` with a fixed ``kernel`` along
    ``axes``.

    ``kernel`` has one axis per axis of ``shape``: its width along ``axes``,
    and elsewhere the size of the axis or one.  ``mode`` is the boundary,
    under numpy's names: circular (``"wrap"``), cut to the size of the input
    (``"same"``), only where the kernel fits (``"valid"``) or extended
    (``"full"``).  ``direction`` aligns the kernel: ``"symmetric"`` about its
    middle, ``"causal"`` from its first entry on, ``"anticausal"`` up to its
    last.  The default is causal for ``"valid"`` and ``"full"``, which allow
    nothing else, and symmetric otherwise.

    The result is a product of a zero-fill, an FFT, a diagonal, the inverse
    FFT and a cut, so it joins the compiled kernels like any other product.
    """
    if mode not in _CONV_MODES:
        raise ValueError(f"mode {mode!r} is not one of {_CONV_MODES}")
    if direction is None:
        direction = "causal" if mode in ("valid", "full") else "symmetric"
    if direction not in _CONV_DIRECTIONS:
        raise ValueError(f"direction {direction!r} is not one of {_CONV_DIRECTIONS}")
    if mode in ("valid", "full") and direction != "causal":
        raise ValueError(f"a {mode!r} convolution is causal, not {direction!r}")

    ishape = tuple(shape)
    rank = len(ishape)
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if any(not -rank <= a < rank for a in axes) or len({a % rank for a in axes}) != len(
        axes
    ):
        raise ValueError(f"axes {axes} are not valid for a tensor of {rank} dimensions")
    axes = tuple(sorted(a % rank for a in axes))
    widths = tuple(kernel.shape)
    if len(widths) != rank:
        raise ValueError(
            f"the kernel needs one axis per axis of the operator: "
            f"{widths} against {ishape}"
        )

    size, oshape = list(ishape), list(ishape)
    padded = kernel
    for axis, (n, w) in enumerate(zip(ishape, widths, strict=True)):
        if axis not in axes:
            if w not in (1, n):
                raise ValueError(
                    f"axis {axis} is not convolved, so the kernel's {w} entries there "
                    f"must be 1 or {n}"
                )
            continue
        if mode == "wrap" and w > n:
            raise ValueError(f"a kernel of {w} does not fit a circular axis of {n}")
        # `conv_plan`: how long the circular convolution has to be, and where
        # the kernel's first entry goes on it.  BART takes the shortest length;
        # any longer one gives the same result, so take one with a fast FFT.
        if mode == "same":
            size[axis] = _fast_size(n + w - 1)
        elif mode == "valid":
            oshape[axis], size[axis] = n - w + 1, _fast_size(n)
        elif mode == "full":
            oshape[axis] = n + w - 1
            size[axis] = _fast_size(n + w - 1)
        if oshape[axis] < 1:
            raise ValueError(
                f"a {widths} kernel leaves nothing of {ishape} in {mode!r} mode"
            )
        shift = 1 - w if mode == "valid" else 0
        shift -= {"symmetric": (w - 1) // 2, "causal": 0, "anticausal": w - 1}[
            direction
        ]
        longer = list(padded.shape)
        longer[axis] = size[axis] - w
        fill = torch.zeros(longer, dtype=kernel.dtype, device=kernel.device)
        padded = torch.cat([padded, fill], dim=axis).roll(shift, dims=axis)

    size, oshape = tuple(size), tuple(oshape)
    F = FFT(size, axes, centred=False)
    response = torch.fft.fftn(padded.to(torch.complex64), dim=axes)
    while response.dim() > len(axes) and response.shape[0] == 1:
        response = response[0]  # broadcast, which is the form the catalog holds
    out: LinearOperator = F.H @ Diagonal(response, size) @ F
    start = (0,) * rank
    if size != ishape:
        out = out @ Extract(start, ishape, size).H
    if size != oshape:
        out = Extract(start, oshape, size) @ out
    return out
