"""Gradient descent for objectives that no other solver here fits: waveforms,
pulses, sequences, the parameters of a model.

``adam`` is BART's (``adam_update_apply``, src/iter/iter6_ops.c, inside the
loop of ``sgd``, src/iter/italgos.c, with its proximal step after every
update) with PyTorch's defaults, and PyTorch's bias correction, so that it
gives the numbers of ``torch.optim.Adam``.  The update is one pass of the
solvers' C++ module.  The objective is the caller's, in PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from . import _call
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
    list of such tensors; ``loss`` and ``monitor`` are given ``x`` alike, and
    the result is alike.  For a list, ``step`` and ``prior`` may be lists too::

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

    ``x`` is updated in place between calls; ``x0`` is not changed.  The result
    is not differentiable.
    """
    several = not isinstance(x0, torch.Tensor)
    starts = list(x0) if several else [x0]
    for x in starts:
        if x.dtype not in _DTYPES:
            raise TypeError(f"adam works on real or complex numbers, not {x.dtype}")
    steps = _each(step, len(starts), several, "step")
    priors = _each(prior, len(starts), several, "prior")
    states = [_State(x, betas, eps) for x in starts]
    xs = [s.x for s in states]
    given = xs if several else xs[0]
    for i in range(int(iters)):
        with torch.enable_grad():
            value = loss(given)
            if value.dim() or value.is_complex():
                raise ValueError("the loss is one real number")
            # Outside of the update, which must not be recorded.
            gradients = torch.autograd.grad(value, xs, allow_unused=True)
        with torch.no_grad():
            if monitor is not None and monitor(i, given, value.detach()) is True:
                break
            for state, g, h, p in zip(states, gradients, steps, priors, strict=True):
                if g is None:
                    continue
                h = float(h(i) if callable(h) else h)
                state.update(g, h, getattr(p, "together", None))
                if p is not None:
                    prox = p.prox if hasattr(p, "prox") else p
                    new = prox(state.x.detach(), h)
                    if new.data_ptr() != state.x.data_ptr():
                        state.x.copy_(new)
        del value, gradients
    out = [x.detach() for x in xs]
    return out if several else out[0]


def _each(value, count: int, several: bool, name: str) -> list:
    if not (several and isinstance(value, Sequence)):
        return [value] * count
    if len(value) != count:
        raise ValueError(f"{len(value)} values of {name} for {count} tensors")
    return list(value)


class _State:
    """One unknown and its moments."""

    def __init__(self, x: torch.Tensor, betas, eps: float) -> None:
        self.x = x.detach().clone(memory_format=torch.contiguous_format)
        self.x = self.x.resolve_conj().requires_grad_()
        self.betas, self.eps, self.t = betas, eps, 0
        self.m = torch.zeros_like(self.x, requires_grad=False)
        self.v = torch.zeros_like(self.m)
        self.call = None

    def update(self, g: torch.Tensor, step: float, together=None) -> None:
        self.t += 1
        kind = self.x.device.type
        library = solver_library(kind)
        g = g.resolve_conj().resolve_neg().contiguous()
        size = g
        if together is not None:  # the same number for all that are tied
            size = together(g)
            size = torch.complex(size, size) if g.is_complex() else size
            size = size.contiguous()
        if library is None:
            return self._in_python(g, size, step)
        if self.call is None:
            name = f"{kind}_adam"
            self.call = _call.function(name, getattr(library, f"mrlang_{name}"))
            self.numbers = self.x.numel() * (2 if self.x.is_complex() else 1)
            self.wide = int(self.x.dtype in (torch.float64, torch.complex128))
        args = (self.x, self.m, self.v, g, size, self.numbers, self.wide)
        args += (*self.betas, step, self.eps, self.t)
        if kind == "cpu":
            self.call(*args, torch.get_num_threads())
        else:
            with torch.cuda.device(self.x.device):
                stream = torch.cuda.current_stream()
                self.call(*args, None, stream.cuda_stream)
            g.record_stream(stream)
            size.record_stream(stream)

    def _in_python(self, g: torch.Tensor, size: torch.Tensor, step: float) -> None:
        (b1, b2), t = self.betas, self.t
        x, m, v, g, size = (
            torch.view_as_real(a) if a.is_complex() else a
            for a in (self.x.detach(), self.m, self.v, g, size)
        )
        m.lerp_(g, 1 - b1)
        v.mul_(b2).addcmul_(size, size, value=1 - b2)
        below = v.sqrt().div_((1 - b2**t) ** 0.5).add_(self.eps)
        x.addcdiv_(m, below, value=-step / (1 - b1**t))
