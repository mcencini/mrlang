"""Whole solvers in C++ on a few places of an image after others, or on one frame
after another (``each`` in runtime/solvers.h): what ``_places.Places`` and
``_items.Items`` have found, with the loop over the parts in C++ too.  A part in
Python costs 1 to 2 ms, as much as all iterations on a small frame.

``Places.solve`` and ``Items.solve`` do the same in Python, for what the solvers in
C++ do not take, and for data that is not on the solver's device.
"""

from __future__ import annotations

import ctypes
import functools
from collections.abc import Callable

import torch

from . import _items, _layout, _native, _places, _stream
from ._call import extension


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


def _address(struct) -> int:
    return struct.address if hasattr(struct, "address") else ctypes.addressof(struct)


def _given(c: _native.Each, b: torch.Tensor, x: torch.Tensor, n: int) -> None:
    """Right-hand sides of ``n`` entries, one after another, and their images."""
    c.b, c.x = b.data_ptr(), x.data_ptr()
    c.images, c.n = b.numel() // n, n


def _fits(parts, solver: str) -> bool:
    """Whether the solver runs on the parts as they are: a frame may still have an
    order of its axes that suits it better, or linear solves taken apart alone."""
    frames = not isinstance(parts, _places.Places)
    return extension().direct_parts(
        frames,
        parts.size,
        frames and parts.places is not None,
        parts.device.type == "cuda",
        solver == "admm",
        lambda: _layout._flat(parts.at(0)) is not None,
    )


def largest(parts, iters: int, noise: Callable, most: float = 0.0) -> float | None:
    """The largest eigenvalue over the parts (``_solvers.top``), each from
    ``noise(like)``; None where only Python can."""
    if parts.b.device != parts.device or _native.library(parts.b) is None:
        return None
    items = isinstance(parts, _items.Items)
    if items and parts.places is not None:
        found = []

        def step(first, owned, index):
            parts.turn(first)
            found.append(largest(parts.places, iters, noise, most))

        _items.visit(parts, step)
        return max(found)
    if len(parts.flat.image) > 4 or not _fits(parts, "fista"):
        return None
    normal = _Turning(parts) if items else parts.normal

    def launch(pool: _native.Pool, system, r: torch.Tensor, iters: int) -> float:
        turn = None
        if items:
            turn = functools.partial(normal.turns.turn, system)
        c = _native.Each(_native.parts_of(parts, pool, turn), ctypes.addressof(system))
        c.kind, c.iters, c.b = _native.EACH_LARGEST, iters, r.data_ptr()
        c.most = most
        _native._run("each", pool, c)
        return c.tol

    held = 5 + _stream.to_come(parts.like, parts.at(0) if items else normal)
    with _stream.reserve(parts.like, held), torch.no_grad():
        r = noise(parts.like).contiguous()
        return _native.lanczos(normal, r, iters, most, launch)


def _called(prior, shape, device) -> bool:
    """Whether a prior with random shifts has no step in C++ for images of ``shape``.
    Called from there, each part would draw shifts of its own."""
    from . import priors

    if type(prior) is priors.Average:
        if _native.solver_library(device.type) is None:
            return True
        return any(_called(p, shape, device) for p in prior.priors)
    if type(prior) not in (priors.LocallyLowRank, priors.LocallySparse):
        return False
    return prior._table(tuple(shape), device.type) is None


def over(
    parts, solver: str, made, run: Callable, b: torch.Tensor, stack, x0, tol=0.0
) -> torch.Tensor:
    """The image of ``b``, or those of a ``stack``, over the parts of a plan: with
    ``made`` in one launch (``solve``), else with ``run`` part after part."""
    given, x = b[None] if stack is None else stack, None
    if made is not None:
        x = solve(parts, solver, made, given, x0, tol)
    if x is None:
        x = parts.solve(run, x0, tol, stack)
    return x.view(b.shape)


def solve(
    parts, solver: str, run: Callable, b: torch.Tensor, x0, tol: float = 0.0
) -> torch.Tensor | None:
    """The images for the right-hand sides ``b`` (images, ...), from ``run(normal, b,
    priors, x0, launch)``, which makes the arrays of a part and calls ``launch``
    with them; None where only Python can."""
    from .priors import ImplicitPrior  # made on top of the solvers

    if b.device != parts.device or b.dim() - 1 > 4 or not _fits(parts, solver):
        return None
    if any(type(p) is ImplicitPrior for p in parts.priors):
        return None  # its random shifts are those of the first part in all others
    if _native.library(b) is None:
        return None
    if any(_called(p, parts.like.shape, parts.device) for p in parts.priors):
        return None
    b = b.contiguous()
    if isinstance(x0, list):  # nobody else holds it
        x = x0.pop().view(b.shape).contiguous()
    else:
        x = torch.empty_like(b)
        if x0 is not None:
            x.copy_(x0)
    items = isinstance(parts, _items.Items)
    nested = parts.places if items else None
    few = nested or parts
    normal = _Turning(parts) if items and nested is None else few.normal

    def launch(name: str, pool: _native.Pool, struct):
        turn = None
        if isinstance(normal, _Turning):
            turn = functools.partial(normal.turns.turn, _target(name, struct))

        c = _native.Each(_native.parts_of(few, pool, turn), _address(struct))
        c.kind, c.started = _native.EACH_LIST, int(x0 is not None)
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
    N = parts.at(0) if isinstance(normal, _Turning) else normal
    held = few.held + _stream.to_come(like, N)
    with _stream.reserve(like, held), torch.no_grad():
        # Whatever is in ``like`` goes into arrays that are filled for every part.
        run(normal, like, few.priors, None if x0 is None else like, launch)
    return x
