"""Whole solvers in C++ on a few places of an image after others, or on one frame
after another (``each`` in runtime/solvers.h): what ``_places.Places`` and
``_items.Items`` have found, with the loop over the parts in C++ too.  A part in
Python costs 1 to 2 ms, as much as all iterations on a small frame.

``Places.solve`` and ``Items.solve`` do the same in Python, for what the solvers in
C++ do not take, and for data that is not on the solver's device.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable

import torch

from . import _items, _layout, _native, _places, _stream


class _Turning:
    """Stands for the operator of a solver whose parts have one each."""

    def __init__(self, items: _items.Items) -> None:
        self._items, self.turns = items, None

    def program_in(self, pool: _native.Pool):
        self.turns = _items.Turns(self._items, pool)
        return self.turns.program


def _target(name: str, struct):
    """Where a solver's structure has its normal operator."""
    return struct.system if name == "admm" else struct


_KINDS = {
    "cg": _native.EACH_CG,
    "fista": _native.EACH_FISTA,
    "admm": _native.EACH_ADMM,
}


def _given(c: _native.Each, b: torch.Tensor, x: torch.Tensor, n: int) -> None:
    """Right-hand sides of ``n`` entries, one after another, and their images."""
    c.b, c.x = b.data_ptr(), x.data_ptr()
    c.images, c.n = b.numel() // n, n


def _fits(parts, solver: str) -> bool:
    """Whether the solver runs on the parts as they are: a frame may still have an
    order of its axes that suits it better, or linear solves taken apart alone."""
    if isinstance(parts, _places.Places) or parts.size > 1:
        return True
    if parts.places is not None or _layout._flat(parts.at(0)) is None:
        return True
    return parts.device.type == "cuda" and solver != "admm"


def solve(
    parts, solver: str, run: Callable, b: torch.Tensor, x0, tol: float = 0.0
) -> torch.Tensor | None:
    """The images for the right-hand sides ``b`` (images, ...), from ``run(normal, b,
    priors, x0, launch)``, which makes the arrays of a part and calls ``launch``
    with them; None where only Python can."""
    if b.device != parts.device or b.dim() - 1 > 4 or not _fits(parts, solver):
        return None
    if _native.library(b) is None:
        return None
    b = b.contiguous()
    x = torch.empty_like(b)
    if x0 is not None:
        x.copy_(x0)
    items = isinstance(parts, _items.Items)
    nested = parts.places if items else None
    few = nested or parts
    normal = _Turning(parts) if items and nested is None else few.normal

    def launch(name: str, pool: _native.Pool, struct, *args):
        turn = None
        if isinstance(normal, _Turning):
            turns, at = normal.turns, _target(name, struct)

            def turn(first: int) -> None:
                turns.turn(at, first)

        c = _native.Each(_native.parts_of(few, pool, turn), ctypes.addressof(struct))
        c.kind, c.started = _KINDS[name], int(x0 is not None)
        if name == "cg":
            *_, c.iters, c.check = args
        room = []
        if nested is not None:
            inner = c
            if parts.flat.image[1] > 1:  # a frame is not in one piece
                how = {"memory_format": torch.contiguous_format}
                room = [torch.empty_like(few.b, **how) for _ in range(2)]
                _given(inner, *room, few.b.numel())
            else:
                inner.images, inner.n = 1, few.b.numel()
            c = _native.Each(_native.parts_of(parts, pool, parts.turn))
            c.run, c.kind = ctypes.addressof(inner), _native.EACH_PARTS
            c.started = inner.started
        _given(c, b, x, b[0].numel())
        c.tol = tol
        return _native._run("each", pool, c)

    like = few.like
    with _stream.reserve(like, few.held), torch.no_grad():
        # Whatever is in ``like`` goes into arrays that are filled for every part.
        run(normal, like, few.priors, None if x0 is None else like, launch)
    return x
