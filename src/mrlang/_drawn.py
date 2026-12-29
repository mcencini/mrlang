"""Data with a draw of their noise, made where they are read: a coil at a time.

A draw takes as much as the data, which with many coils is more than all else that a
reconstruction has in memory.  Most programs begin with ``A^H y``, and that is a sum
over the coils, each of which reads its own samples only.  So ``y`` is handed over as
``Drawn``, a tensor without values: an operator that adds up over its input's first axis
(``_stream.Split``) has them made for a few entries, one after the other
(``by_entries``).  Whatever else reads it gets all values, which are then kept for as
long as it lives, as an ordinary draw is.
"""

from __future__ import annotations

import torch

from . import _stream

#: Draws from this size on are made in parts, or from a quarter of the memory there is.
PARTS_FROM = 1 << 28
#: What a part may take, unless one entry is more; and no more than a sixteenth of the
#: memory there is.
PART = 1 << 26


def in_parts(like: torch.Tensor) -> bool:
    """Whether a draw for ``like`` is better not made at once."""
    if like.dtype != torch.complex64 or like.dim() < 2 or like.shape[0] < 2:
        return False
    size = like.numel() * like.element_size()
    return size >= PARTS_FROM or 4 * size > _stream.available(like.device)


class Drawn(torch.Tensor):
    """``onto + by draw``, or the draw alone; ``draw(first, count)`` makes the entries
    ``first`` to ``first + count`` of its first axis, a tensor that may be written to.
    """

    @staticmethod
    def __new__(cls, like: torch.Tensor, draw, onto=None, by: float = 1.0):
        return torch.Tensor._make_wrapper_subclass(
            cls, like.shape, dtype=like.dtype, device=like.device
        )

    def __init__(self, like, draw, onto=None, by: float = 1.0) -> None:
        self._draw, self._onto, self._by = draw, onto, by
        self._made = None

    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        view = func is torch.ops.aten.view.default
        if func is torch.ops.aten.detach.default or (
            view and tuple(args[1]) == tuple(args[0].shape)
        ):
            same = cls(args[0], None)  # an array that is another object
            same.__dict__ = args[0].__dict__
            return same
        args, kwargs = torch.utils._pytree.tree_map_only(
            cls, lambda t: t.values_made(), (args, kwargs or {})
        )
        return func(*args, **kwargs)

    def part(self, first: int, count: int) -> torch.Tensor:
        if self._made is not None:
            return self._made[first : first + count]
        out = self._draw(first, count)
        if self._onto is not None:
            some = self._onto[first : first + count]
            torch.add(some, out, alpha=self._by, out=out)
        elif self._by != 1.0:
            out *= self._by
        return out

    def parts(self, count: int):
        """Entry by entry, or ``count`` at a time."""
        for first in range(0, self.shape[0], count):
            yield self.part(first, min(count, self.shape[0] - first))

    def values_made(self) -> torch.Tensor:
        if self._made is None:
            self._made = self.part(0, self.shape[0])
        return self._made

    def data_ptr(self) -> int:
        """Of the values: a kernel asks for it."""
        return self.values_made().data_ptr()


def entries_at_once(x: torch.Tensor) -> int:
    """How many entries to make at a time."""
    one = x.numel() * x.element_size() // x.shape[0]
    most = min(PART, _stream.available(x.device) // 16)
    return min(max(most // one, 1), x.shape[0])


def energy(y: torch.Tensor) -> float:
    """``|y|^2``."""
    if type(y) is Drawn and y._made is None:
        return sum(map(energy, y.parts(entries_at_once(y))))
    y = y.reshape(-1)
    return float(torch.vdot(y, y).real)


def by_entries(op, x: Drawn) -> torch.Tensor:
    """``op(x)``, with the values of ``x`` made for a few entries at a time where ``op``
    is a sum over them."""
    from . import _apply
    from ._autograd import live

    learned = torch.is_grad_enabled() and live(op)
    fits = x._made is None and tuple(x.shape) == tuple(op.ishape) and not learned
    split = _stream.find_split(op) if fits and not op.__dict__.get("_whole") else None
    if (
        split is None
        or split.pre
        or not (split.sliced and split.summed)
        or split.count != x.shape[0]
        or any(w.device != x.device for w in split.weights)
    ):
        return _apply.apply(op, x.values_made())
    few, out = entries_at_once(x), None
    for k, some in enumerate(x.parts(few)):
        part = _stream.entries(split, k * few, some.shape[0])
        _stream.inflate(part, (id(split), id(x), k))
        y = _apply._run(part, some)
        out = y if out is None else out.add_(y)
        del y, some
    if split.post:
        after = _stream._cached(split, "post", lambda: _stream._product(split.post))
        out = _apply._run(after, out)
    return out.view(op.oshape)
