"""Unrolled networks: an iteration block applied a fixed number of times.

bartorch's ``Unrolled`` (``src/bartorch/learning/_unrolled.py``) on the blocks of
this package.  Different here: a step that is run again for its gradient draws
the same random shifts, for the priors that draw them from a generator of their
own (wavelets, low rank, ``mr.Denoiser``); there the gradient may be wrong.
"""

from __future__ import annotations

import contextlib
import dataclasses

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._autograd import apart

__all__ = ["Unrolled"]


def _fields(state) -> list[str]:
    """The fields of a state that are tensors, or tuples of them."""

    def tensors(v):
        if isinstance(v, tuple):
            return bool(v) and all(isinstance(t, torch.Tensor) for t in v)
        return isinstance(v, torch.Tensor)

    return [f.name for f in dataclasses.fields(state) if tensors(getattr(state, f.name))]  # fmt: skip # noqa: E501


def _tensors(state, names) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for name in names:
        value = getattr(state, name)
        out.extend([value] if isinstance(value, torch.Tensor) else value)
    return out


def _with(state, names, values):
    """``state`` with its tensors replaced, in the order of ``_tensors``."""
    values, new = list(values), {}
    for name in names:
        old = getattr(state, name)
        if isinstance(old, torch.Tensor):
            new[name] = values.pop(0)
        else:
            new[name] = tuple(values[: len(old)])
            del values[: len(old)]
    return dataclasses.replace(state, **new)


def _generators(block: nn.Module) -> list[torch.Generator]:
    priors = [*getattr(block, "priors", ()), getattr(block, "prior", None)]
    found = [getattr(o, "_generator", None) for o in (*priors, *block.modules())]
    return list({id(g): g for g in found if isinstance(g, torch.Generator)}.values())


@contextlib.contextmanager
def _replayed(generators, states):
    """Random numbers as they were at ``states``, and afterwards as now."""
    now = [g.get_state() for g in generators]
    for g, s in zip(generators, states, strict=True):
        g.set_state(s)
    try:
        yield
    finally:
        for g, s in zip(generators, now, strict=True):
            g.set_state(s)


class Unrolled(nn.Module):
    """``iterations`` steps of a solver as one network, trained end to end::

        prior = mr.priors.ImplicitPrior(mr.Denoiser(net), sigma=0.05)
        model = mr.Unrolled(mr.ADMMBlock(prior), iterations=8)
        x = model(A.N, A.H(y))

    That is MoDL.  ``block`` is ``mr.ISTBlock``, ``mr.FISTABlock`` or
    ``mr.ADMMBlock``: one, whose parameters all iterations share, or a sequence
    with one for each.  Train it as any PyTorch module.  Networks learn; step sizes
    and penalties do after ``requires_grad_()``.

    By default everything is recorded, and memory grows with the iterations.
    ``checkpoint=True`` keeps the images between the steps and runs each step
    again for the gradient, which stays the same.  ``detach=True`` cuts the
    gradient between steps, for a loss on every image ``steps`` yields.
    """

    def __init__(
        self,
        block: nn.Module,
        iterations: int | None = None,
        *,
        detach: bool = False,
        checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if hasattr(block, "start"):
            if iterations is None:
                raise ValueError("one block for every iteration: say how many")
            self.blocks = nn.ModuleList([block])
            self.iterations = int(iterations)
        else:
            self.blocks = nn.ModuleList(block)
            self.iterations = len(self.blocks)
            if iterations not in (None, self.iterations):
                raise ValueError(
                    f"{self.iterations} blocks for {iterations} iterations"
                )
        if self.iterations < 1:
            raise ValueError("an unrolled network has at least one iteration")
        self.detach, self.checkpoint = bool(detach), bool(checkpoint)

    def block(self, k: int) -> nn.Module:
        """The block of iteration ``k``."""
        return self.blocks[k % len(self.blocks)]

    def steps(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None):
        """The image after every iteration, one after another."""
        state = self.blocks[0].start(normal, b, x0)
        names = _fields(state)
        for k in range(self.iterations):
            if self.detach:
                state = _with(state, names, [t.detach() for t in _tensors(state, names)])  # fmt: skip # noqa: E501
            block = self.block(k)
            state = self._step(block, state, normal, names)
            yield block.output(state)

    @apart
    def forward(
        self, normal, b: torch.Tensor, x0: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The image after the last iteration, for ``normal = A.N`` and ``b =
        A.H(y)``, from zero or from ``x0``."""
        state = self.blocks[0].start(normal, b, x0)
        names = _fields(state)
        for k in range(self.iterations):
            if self.detach:
                state = _with(state, names, [t.detach() for t in _tensors(state, names)])  # fmt: skip # noqa: E501
            block = self.block(k)
            state = self._step(block, state, normal, names)
        return block.output(state)

    def _step(self, block, state, normal, names):
        tensors = _tensors(state, names)
        learns = any(p.requires_grad for p in block.parameters())
        wanted = learns or any(t.requires_grad for t in tensors)
        if not (self.checkpoint and torch.is_grad_enabled() and wanted):
            return block(state, normal)
        generators = _generators(block)
        before = [g.get_state() for g in generators]
        made: dict = {}

        def run(*values):
            again = "state" in made
            with _replayed(generators, before) if again else contextlib.nullcontext():
                new = block(_with(state, names, values), normal)
            made.setdefault("state", dataclasses.replace(new))
            return tuple(_tensors(new, names))

        out = checkpoint(run, *tensors, use_reentrant=False)
        new = made["state"]
        # What the closure keeps must not hold the step's graph.
        made["state"] = None
        return _with(new, names, out)
