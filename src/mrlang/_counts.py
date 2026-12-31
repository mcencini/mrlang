"""What an operator does to memory, counted from its factors: the interface of
runtime/common/counts.h, where the passes and what they were measured on are.

There are two ways to run a chain of factors, and so two walks: *plain* kernels,
a library transform over all its axes and a loop of our own between two of them,
and *line* kernels, a pass per axis with the transform inside.  A third runs
everything inside the library's transform (*callbacks*).  Here a factor is
described to the planner; it counts.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ._call import extension

COMPLEX = 8


class Pass(NamedTuple):
    moved: float  # bytes read and written
    work: float  # points x log2(length) of transforms
    flight: float  # bytes of the volumes one call works on
    calls: int  # launches
    library: bool  # the transform is the library's
    apart: bool = False  # its lines do not lie along the innermost axis at all
    points: float = 0.0  # products between the transforms: maps, function, matrix
    folds: float = 0.0  # points a fold's kernel takes the time of at the least
    meanwhile: bool = False  # read and written while the transforms are at work
    again: float = 0.0  # bytes another block of the launch has brought into the cache
    fill: float = 1.0  # the part of the card that the launch's blocks keep busy


def _inner(f):
    """The operator under an adjoint, and whether it was one."""
    from ._linop import _Adjoint

    return (f.op, True) if isinstance(f, _Adjoint) else (f, False)


def _weights(op):
    """What a factor reads beside the data.  Maps that are made when they are
    needed (``CoilKernels``) are not made for this: only their shape counts."""
    from ._linop import as_given

    held = as_given(op) if "_spread" in vars(op) else vars(op).get("weights")
    if held is None and hasattr(type(op), "weights"):
        return _MADE_LATER.expand(op.oshape)
    return held


_MADE_LATER = torch.ones((), dtype=torch.complex64)


#: ``Kind`` of counts.h by the name of a class: what it is a subclass of may do
#: something else.
_KINDS = {
    "FFT": 1,
    "Pad": 2,
    "Mix": 3,
    "Coils": 4,
    "Multiply": 4,
    "Fold": 5,
    "Reshape": 6,
    "Permute": 6,
    "Identity": 6,
}


def _described(f, seen: list) -> tuple:
    """A factor as the planner reads it (counts.h, ``Factor``).  ``seen``: the
    arrays met so far, by which a map and its adjoint are known to be one."""
    g, adjoint = _inner(f)
    from ._linop import Coils

    # Coil maps are maps however they lie: also a solver's, with the places in front.
    kind = 4 if isinstance(g, Coils) else _KINDS.get(type(g).__name__, 0)
    axes, places, packed, many = (), getattr(g, "places", None), False, 0
    if kind == 1:
        axes = tuple(g.axes)
    elif kind == 3:
        axes = (g.axis % len(g.ishape),)
        packed = bool(g.packed)
    elif kind == 5:
        many = g.many
    weights = None if kind in (1, 6) else _weights(g)
    of, item, held = 0, 0, ()
    if weights is not None:
        at = [i for i, w in enumerate(seen) if w is weights]
        if not at:
            seen.append(weights)
        of = at[0] + 1 if at else len(seen)
        item, held = weights.element_size(), tuple(weights.shape)
        if getattr(g, "pairs", False):  # complex numbers as two halves
            item, held = 2 * item, held[:-1]
    table = (0, 0) if places is None else (places.numel(), places.element_size())
    if getattr(g, "runs", False):  # nothing to read beside the entries
        table = (places[..., 0].numel() * g.ishape[-1], 0)
    return (
        kind,
        adjoint,
        tuple(g.ishape),
        tuple(g.oshape),
        axes,
        of,
        item,
        held,
        *table,
        packed,
        many,
    )


def counted(op):
    """``op`` as the planner counts it."""
    seen: list = []
    factors = tuple(_described(f, seen) for f in reversed(op._factors()))
    return extension().counted(factors)


def way(op, name: str) -> int:
    """The number of a way to run ``op``: ``plain``, ``lines`` or ``callbacks``."""
    if name == "callbacks":
        return 3 if op._kept.get("inside", False) else 2  # ``_choices.inside``
    return ("plain", "lines").index(name)


def plain(op) -> list[Pass]:
    """The passes of the plain kernel, each one call for all there is."""
    return [Pass(*p) for p in counted(op).passes(0, 0)]


def lines(op, processors: int = 0) -> list[Pass]:
    """The passes of the generated line kernel, a volume at a time.  On a card with so
    many ``processors`` flat images may stay in its cache: one pass then
    (runtime/cuda/lines/planes.h)."""
    return [Pass(*p) for p in counted(op).passes(1, processors)]


def callbacks(op) -> list[Pass]:
    """The passes of the library's transform with everything else inside it
    (runtime/cuda/lines/callbacks.cuh)."""
    return [Pass(*p) for p in counted(op).passes(way(op, "callbacks"), 0)]


def callback_volumes(op) -> int:
    """Bytes that kernel holds."""
    return counted(op).volumes()


def host_volumes(op, coils: int) -> int:
    """Bytes the line kernel of a processor holds, of images at their own size."""
    return counted(op).host_volumes(coils, torch.get_num_threads())
