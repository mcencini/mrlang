"""Quasi-Newton descent, for smooth objectives and few or many unknowns.

``lbfgs`` is BART's (``lbfgs``, src/iter/italgos.c); the loop, the history and the line
search are in C++ (runtime/lbfgs.h).  An objective of PyTorch's is called back; one of
mrlang's own parts (``Misfit``) runs there too.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from . import _layout, _native, _places, _stream
from ._adam import _own, both, in_the_image, unknowns
from ._misfit import Misfit
from ._runtime import solver_library


def lbfgs(
    loss: Callable,
    x0,
    *,
    iters: int = 100,
    memory: int = 6,
    step: float = 1.0,
    ftol: float = 1e-9,
    gtol: float = 1e-7,
    monitor: Callable | None = None,
):
    """Minimize ``loss(x)``, a function that returns one real number and that PyTorch
    can differentiate, from ``x0``, with a model of its curvature from the last
    ``memory`` steps::

        x = mr.lbfgs(loss, x0)
        pulse, grad = mr.lbfgs(loss, [b1, g])

    ``x0`` is a tensor, real or complex, in single or double precision, or a list of
    such tensors on one device; the result is alike, and ``x0`` is not changed.

    There is no step to choose, and near the solution it takes far fewer iterations than
    ``adam``.  The loss has to be smooth and always the same function: no noise, no
    random part of the data.  For constraints use ``adam``, for priors with a kink
    ``fista`` or ``admm``.

    - ``iters``: at most so many; each calls the loss once, rarely more often.
    - ``step``: the length of the first step to try, times the gradient.  The search
      finds the scale by itself, within a few calls of the loss.
    - ``ftol``, ``gtol``: ends when an iteration lowers the value by less than ``ftol``
      of itself, or once the gradient's size is ``gtol`` of what it was at ``x0``.
    - ``monitor(i, x, value)`` is called with every point and its value, the first and
      the last too, and ends the run by returning True.  What it wants to keep of ``x``
      it must copy.

    ``mr.Misfit(A, y, prior=)`` with a linear ``A`` is minimized in C++ altogether, by
    one ``A.N`` an iteration whatever the search does.  Without a prior that is what
    ``cg`` does, with more memory.

    The memory is that of ``x``, a direction, a gradient, and ``2 memory`` arrays of
    what is remembered. With ``MRLANG_HALVES=1``, half precision is used for
    a complex image of 32 MiB or
    more (``MRLANG_HALVES=0`` keeps them in full).  The result is not differentiable.
    """
    starts, several = unknowns(x0, "lbfgs")
    iters, memory = int(iters), int(memory)
    if memory < 1:
        raise ValueError("lbfgs remembers one step at least")
    limits = iters, memory, float(step), float(ftol), float(gtol)
    if not several and in_the_image(loss, starts[0]):
        return _fitted(loss, starts[0], limits, monitor)
    kind = starts[0].device.type
    wide = any(x.dtype in (torch.float64, torch.complex128) for x in starts)
    lib = solver_library(kind, wide)
    if lib is None:
        raise RuntimeError(f"mrlang's solvers are not built for {kind}")
    xs = [_own(x).requires_grad_() for x in starts]
    given = xs if several else xs[0]

    def slope():
        value, gradients = both(loss, given, xs, True)
        pairs = zip(gradients, xs, strict=True)
        return float(value), [torch.zeros_like(x) if g is None else g for g, x in pairs]

    def watch(i: int, value: float) -> bool:
        return monitor(i, given, torch.tensor(value, dtype=torch.float64)) is True

    with torch.no_grad():
        inside = [x.detach() for x in xs]
        _native.lbfgs(
            inside, slope, *limits, monitor=None if monitor is None else watch
        )
    return inside if several else inside[0]


def _fitted(loss: Misfit, x: torch.Tensor, limits, monitor) -> torch.Tensor:
    """All of it in C++, where the encoding and the prior leave places apart a few of
    them after others (``_places.py``)."""
    iters, memory = limits[:2]
    with torch.no_grad():
        N, b = loss.F.N, _own(loss.F.H(loss.y.detach()))
        x = torch.broadcast_to(x, b.shape)
        inside = [] if loss.prior is None else [loss.prior]
        plain = monitor is None and all(hasattr(p, "moved") for p in inside)
        pairs = memory if _native.halved_history(b) else 2 * memory

        def run(N, b, inside, x, energy=loss.energy, watch=None):
            """On ``b`` and ``x`` themselves."""
            _native.lbfgs(
                *([x], None, *limits),
                fit=(N, b, loss.lam, inside[0] if inside else None, energy),
                monitor=watch,
            )
            return x

        # x, the product, the direction and b, which becomes a gradient
        held, parts = 4 + pairs, None
        if plain:
            parts = _places.plan(N, inside, b, b.device, iters, held)
        if parts is not None:
            share = loss.energy * parts.size / parts.count
            with _stream.reserve(parts.like, held + _stream.to_come(parts.like, N)):
                return parts.solve(
                    lambda N, b, inside, x, _: run(N, _own(b), inside, _own(x), share),
                    x,
                )
        with _stream.reserve(b, held + _stream.to_come(b, N)):
            laid = _layout.plan(N, inside, b, None, iters) if plain else None
            if laid is not None:
                order, inside = laid
                there = order.there(x)
                there = _own(there) if there.data_ptr() == x.data_ptr() else there
                return order.back(run(order.normal, order.there(b), inside, there))
            x = _own(x)  # x0 is not changed

            def watch(i: int, value: float) -> bool:
                return monitor(i, x, torch.tensor(value, dtype=torch.float64)) is True

            return run(N, b, inside, x, watch=None if monitor is None else watch)
