"""Gradient descent for objectives that no other solver here fits: waveforms,
pulses, sequences, the parameters of a model.

``adam`` is BART's (``adam_update_apply``, src/iter/iter6_ops.c, inside the
loop of ``sgd``, src/iter/italgos.c, with its proximal step after every
update) with PyTorch's defaults, and PyTorch's bias correction, so that it
gives the numbers of ``torch.optim.Adam``.  The loop, its state and its
constraints are in C++ (runtime/adam.h).  An objective of PyTorch's is called
back; one of mrlang's own parts (``Misfit``) runs there too.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence

import torch

from . import _layout, _native, _stream
from ._linop import LinearOperator
from ._misfit import Misfit
from ._runtime import solver_library

_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)


def adam(
    loss: Callable,
    x0,
    *,
    iters: int = 100,
    step=1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    prior=None,
    monitor: Callable | None = None,
):
    """Minimize ``loss(x)``, a function that returns one real number and that
    PyTorch can differentiate, from ``x0``.

    ``x0`` is a tensor, real or complex, in single or double precision, or a
    list of such tensors on one device; ``loss`` and ``monitor`` are given ``x``
    alike, and the result is alike.  For a list, ``step`` and ``prior`` may be lists
    too::

        pulse, grad = mr.adam(loss, [b1, g], step=[1e-7, 1e-4],
                              prior=[mr.priors.Ball(max_b1), None])

    - ``step``: about how far an entry moves per iteration, whatever the size
      of the gradient.  A function of the iteration for a schedule.
    - ``prior``: a constraint, whose proximal step, a projection, is taken
      after every update: ``mr.priors.Ball``, ``Box``, ``NonNegative``, or a
      function ``project(v, step)``.  Adam scales every real number by itself,
      and projecting is only right along with that if the constraint treats
      them one by one too.  ``Ball`` therefore gives the numbers it ties
      together one scale.  With a function that ties numbers together the
      constraint holds, but the point reached need not be the best one inside.
      Priors that are not constraints belong to ``fista`` and ``admm``.
    - ``monitor(i, x, value)`` is called with every value before ``x`` is
      updated, and ends the run by returning True.  What it wants to keep of
      ``x`` it must copy.

    ``mr.Misfit(F, y)`` as the ``loss`` is ``1/2 ||F(x) - y||^2`` and what else it
    has.  PyTorch then records nothing, and for a linear ``F`` nothing but a
    ``monitor`` is called from C++.

    The moments of a complex image of 32 MiB or more are kept in half precision:
    with ``x`` they take half the memory they would, and the result differs by about
    1e-3 of its norm on the way and less where the descent has settled.
    ``MRLANG_HALVES=0`` keeps them in full.

    ``x`` is updated in place between calls; ``x0`` is not changed.  The result
    is not differentiable.
    """
    starts, several = unknowns(x0, "adam")
    steps = _each(step, len(starts), several, "step")
    priors = _each(prior, len(starts), several, "prior")
    iters = int(iters)
    if not several and in_the_image(loss, starts[0]):
        x = starts[0]
        return _fitted(loss, x, iters, steps[0], betas, eps, priors[0], monitor)
    xs = [_own(x).requires_grad_() for x in starts]
    given = xs if several else xs[0]

    def slope(i: int):
        """The gradients at ``x``, or None once the monitor has seen enough."""
        value, gradients = both(loss, given, xs, monitor is not None)
        if monitor is not None and monitor(i, given, value.detach()) is True:
            return None
        return gradients

    kind = xs[0].device.type
    if kind not in ("cpu", "cuda") or solver_library(kind) is None:
        _in_python(slope, xs, iters, steps, betas, eps, priors)
    else:
        _in_cpp(slope, xs, iters, steps, betas, eps, priors)
    out = [x.detach() for x in xs]
    return out if several else out[0]


def unknowns(x0, solver: str) -> tuple[list[torch.Tensor], bool]:
    """The tensors to start from, and whether they came as a list."""
    several = not isinstance(x0, torch.Tensor)
    starts = list(x0) if several else [x0]
    for x in starts:
        if x.dtype not in _DTYPES:
            raise TypeError(f"{solver} works on real or complex numbers, not {x.dtype}")
    if len({x.device for x in starts}) > 1:
        raise ValueError(f"{solver} takes unknowns on one device")
    return starts, several


def in_the_image(loss, x: torch.Tensor) -> bool:
    """Whether all of the objective can be formed in C++ from ``A.N`` and ``A.H y``."""
    if not (isinstance(loss, Misfit) and x.is_complex()):
        return False
    same = x.dtype == loss.y.dtype and x.device == loss.y.device
    return same and isinstance(loss.F, LinearOperator) and bool(_native.library(x))


def both(loss, given, xs: list[torch.Tensor], valued: bool):
    """The value of ``loss(given)``, a tensor, and the gradients for ``xs``, None where
    it does not depend on one."""
    if isinstance(loss, Misfit) and isinstance(given, torch.Tensor):
        with torch.no_grad():
            value, g = loss._slope(xs[0].detach(), valued)
        return torch.tensor(value, dtype=torch.float64), [g]
    with torch.enable_grad():
        value = loss(given)
        if value.dim() or value.is_complex():
            raise ValueError("the loss is one real number")
        # Outside of the update, which must not be recorded.
        return value, torch.autograd.grad(value, xs, allow_unused=True)


def _own(x: torch.Tensor) -> torch.Tensor:
    return x.detach().resolve_conj().clone(memory_format=torch.contiguous_format)


def _in_cpp(slope, xs, iters, steps, betas, eps, priors) -> None:
    fixed = [0.0 if callable(h) else float(h) for h in steps]
    table = [(ctypes.c_double * max(iters, 1))(*[h] * iters) for h in fixed]
    moving = [
        _native.Moving(x, p, t) for x, p, t in zip(xs, priors, table, strict=True)
    ]
    held: list[torch.Tensor] = []

    def slopes(i: int) -> bool:
        held.clear()  # those of the last update, before the loss needs memory
        gradients = slope(i)
        if gradients is None:
            return True
        for u, g, h in zip(moving, gradients, steps, strict=True):
            held.extend(u.along(g))
            if callable(h):
                u.steps[i] = float(h(i))
        return False

    _native.descent(moving, slopes, iters, betas, eps)


def _fitted(loss: Misfit, x, iters, step, betas, eps, prior, monitor) -> torch.Tensor:
    """All of it in C++: a linear operator, and complex numbers."""
    with torch.no_grad():
        N, b = loss.F.N, loss.F.H(loss.y.detach()).contiguous()
        x = torch.broadcast_to(x, b.shape)
        inside = [p for p in (prior, loss.prior) if p is not None]
        plain = all(hasattr(p, "moved") for p in inside)
        # x, the product, two moments and b
        with _stream.reserve(b, 5 + _stream.to_come(b, N)):
            laid = None
            if monitor is None and plain:
                laid = _layout.plan(N, inside, b, None, iters, True)
            energy = loss.prior
            given, back = x, None
            if laid is not None:
                order, inside = laid
                N, b, x, back = order.normal, order.there(b), order.there(x), order.back
                prior = None if prior is None else inside[0]
                energy = None if energy is None else inside[-1]
            if x.data_ptr() == given.data_ptr():  # x0 is not changed
                x = _own(x)
            table = [float(step(i) if callable(step) else step) for i in range(iters)]
            moving = _native.Moving(x, prior, (ctypes.c_double * max(iters, 1))(*table))

            def watch(i: int, value: float) -> bool:
                value = torch.tensor(value + loss.energy, dtype=torch.float64)
                return monitor(i, x, value) is True

            _native.descent(
                *([moving], None, iters, betas, eps),
                fit=(N, b, loss.lam, energy),
                monitor=None if monitor is None else watch,
            )
        return x if back is None else back(x)


def _each(value, count: int, several: bool, name: str) -> list:
    if not (several and isinstance(value, Sequence)):
        return [value] * count
    if len(value) != count:
        raise ValueError(f"{len(value)} values of {name} for {count} tensors")
    return list(value)


def _in_python(slope, xs, iters, steps, betas, eps, priors) -> None:
    """The reference, and for devices without the module."""
    parts = [
        torch.view_as_real(x.detach()) if x.is_complex() else x.detach() for x in xs
    ]
    first = [torch.zeros_like(x) for x in parts]
    second, count = [torch.zeros_like(x) for x in parts], [0] * len(xs)
    b1, b2 = betas
    for i in range(iters):
        gradients = slope(i)
        if gradients is None:
            return
        for k, (g, h, p) in enumerate(zip(gradients, steps, priors, strict=True)):
            if g is None:
                continue
            count[k] += 1
            t, h = count[k], float(h(i) if callable(h) else h)
            size = p.together(g) if hasattr(p, "together") else None
            g = torch.view_as_real(g.resolve_conj()) if g.is_complex() else g
            if size is None:
                size = g
            elif g.dim() > size.dim():
                size = size[..., None]
            x, m, v = parts[k], first[k], second[k]
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(size, size, value=1 - b2)
            below = v.sqrt().div_((1 - b2**t) ** 0.5).add_(eps)
            x.addcdiv_(m, below, value=-h / (1 - b1**t))
            if p is not None:
                whole = xs[k].detach()
                whole.copy_((p.prox if hasattr(p, "prox") else p)(whole, h))
