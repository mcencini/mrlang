"""Unrolled networks: an iteration block applied a fixed number of times.

bartorch's ``Unrolled`` (``src/bartorch/learning/_unrolled.py``) on the blocks of
this package.  Different here: a step that is run again for its gradient draws
the same random shifts, for the priors that draw them from a generator of their
own (wavelets, low rank, ``mr.Denoiser``); there the gradient may be wrong.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import _items, _parts, _stream, _turns
from ._autograd import apart
from ._batch import Batch, together
from ._blocks import ADMMBlock, ProximalBlock, _silent, read_once
from ._denoiser import Denoiser
from ._keeping import Keeping, current
from ._solvers import square
from ._stream import _bytes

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


def _scans(normal, b) -> Batch | None:
    """The scans of a batch, or None for a single one."""
    if isinstance(normal, Batch):
        return normal
    square(normal)
    own = getattr(normal, "ishape", None)
    if own is None or not isinstance(b, torch.Tensor):
        return None
    if tuple(b.shape)[-len(own) :] != tuple(own):
        raise ValueError(f"an operator on {tuple(own)}, and images of {tuple(b.shape)}")
    if b.dim() == len(own):
        return None
    if b.dim() > len(own) + 1:
        raise ValueError(f"one axis of scans before {tuple(own)}, not {tuple(b.shape)}")
    return Batch([normal] * len(b))


def _each(solve, scans: Batch, b, x0):
    """``solve(normal, b, x0)`` for every scan, together."""
    starts = [None] * len(scans) if x0 is None else x0
    if len(starts) != len(scans):
        raise ValueError(f"{len(starts)} starting images, {len(scans)} scans")
    pairs = zip(scans.with_each(b), starts, strict=True)
    return together([solve(op, v, x) for (op, v), x in pairs])


def _indented(text: str) -> list[str]:
    return ["    " + line for line in text.splitlines()]


def _describe(block: nn.Module, b: torch.Tensor) -> list[str]:
    """What one iteration of a block runs besides the normal operator."""
    if hasattr(block, "cg_iters"):
        how = ", preconditioned" if block.precond is not None else ""
        how = ", preconditioned off the grid" if block._auto else how
        lines = [f"  linear solve: at most {block.cg_iters} steps of CG{how}"]
    else:
        lines = ["  gradient step: one product with the normal operator"]
    for prior in getattr(block, "priors", None) or [block.prior]:
        lines.append(f"  proximal step: {type(prior).__name__}")
        denoiser = getattr(prior, "denoiser", None)
        if hasattr(denoiser, "plan"):
            lines += _indented(denoiser.plan(b))
    return lines


class Unrolled(nn.Module):
    """``iterations`` steps of a solver as one network, trained end to end::

        prior = mr.priors.ImplicitPrior(mr.Denoiser(net), sigma=0.05)
        model = mr.Unrolled(mr.ADMMBlock(prior), iterations=8)
        x = model(A.N, A.H(y))

    That is MoDL.  ``block`` is ``mr.ISTBlock``, ``mr.FISTABlock`` or
    ``mr.ADMMBlock``: one, whose parameters all iterations share, or a sequence
    with one for each.  Train it as any PyTorch module.  Networks learn; step sizes
    and penalties do after ``requires_grad_()``.

    For the gradient an iteration keeps an image or two, and a ``mr.Denoiser`` runs
    again.  ``memory="8G"`` lets a training step take that much, beside what is there
    before it: what the network computed inside then stays where it fits, over all
    iterations, instead of being computed twice.  The gradient is the same.

    ``checkpoint=True`` keeps the images between the steps and runs each step again,
    which pays for priors that are other modules.  ``detach=True`` cuts the gradient
    between steps, for a loss on every image ``steps`` yields.

    A batch is solved scan by scan, each with step lengths of its own: ``normal``
    is an ``mr.Batch``, or one operator for all when ``b`` has an axis in front of
    the operator's.  ``print(model.plan(A.N, A.H(y)))`` says what will run.
    """

    def __init__(
        self,
        block: nn.Module,
        iterations: int | None = None,
        *,
        detach: bool = False,
        checkpoint: bool = False,
        memory: int | str | None = None,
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
        self.memory = _bytes(memory)

    def block(self, k: int) -> nn.Module:
        """The block of iteration ``k``."""
        return self.blocks[k % len(self.blocks)]

    def plan(self, normal, b: torch.Tensor) -> str:
        """What the network runs for ``normal = A.N`` and ``b = A.H(y)``: the
        kernels of the normal operator, and the steps around it."""
        scans = _scans(normal, b)
        if scans is not None:
            normal, b = next(iter(scans.with_each(b)))
        shared = len(self.blocks) == 1
        how = "the same parameters" if shared else "parameters of their own"
        lines = [] if scans is None else [f"{len(scans)} scans, one after another"]
        lines.append(f"{self.iterations} iterations with {how}")
        if self.checkpoint:
            lines[-1] += ", each run again for the gradient"
        last = None
        for k, block in enumerate(self.blocks):
            text = [type(block).__name__, *_describe(block, b)]
            if text != last:  # not as the one before
                where = "" if shared else f", from iteration {k + 1}"
                lines += [text[0] + where, *text[1:]]
            last = text
        lines.append("normal operator")
        plan = getattr(normal, "plan", None)
        given = f"{type(normal).__name__}, as given"
        lines += _indented(plan(b.device.type) if plan else given)
        return "\n".join(lines)

    def steps(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None):
        """The image after every iteration, one after another; of one scan."""
        if _scans(normal, b) is not None:
            raise ValueError("steps takes one scan: call it for each of the batch")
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
        scans = _scans(normal, b)
        if scans is not None:
            with self._keeping(len(scans)):
                return _each(self.forward, scans, b, x0)
        whole = self._whole(normal, b, x0)
        return self._run(normal, b, x0) if whole is None else whole

    def _with(self, priors, divisor, tol=0.0) -> Unrolled:
        """This network with other ``priors``, those of its blocks one after
        another, and the largest eigenvalue that is known already."""
        return self._made_of(_parts.others(self.blocks, priors, divisor))

    def _made_of(self, blocks) -> Unrolled:
        """This network of other blocks."""
        other = copy.copy(self)
        other._modules = dict(self._modules)
        other.blocks = nn.ModuleList(blocks)
        return other

    def _whole(self, normal, b, x0) -> torch.Tensor | None:
        """The image, from all iterations a few places after others, or with the axes
        in another order (``_parts.py``); None where that is not possible."""
        if self.checkpoint or self.detach:
            return None
        return _parts.solved(self, self.blocks, normal, b, x0, self.iterations)

    _solves = False  # so many steps, of the size they were trained with

    #: Images an iteration keeps for its gradient, with a linear solve or without, and
    #: the part of the budget they may take where nobody says how much.
    _HELD, _MODEST = {True: 7, False: 4}, 8

    def _keeps(self, parts, few: Unrolled) -> bool:
        """Whether the graphs of all ``parts`` wait for the gradient, and are not made
        by a second run, which costs up to a half more time.  ``few`` is this network
        for one part."""
        held, keeps = self._waiting(parts)
        # What a network may keep inside, of which there is one part at a time or all.
        if keeps and self.memory is not None:
            few.memory = (self.memory - held) // len(parts.starts())
        elif not keeps and self.memory is None:
            few.memory = self.iterations * parts.b.numel() * parts.b.element_size()
        return keeps

    def _waiting(self, parts) -> tuple[int, bool]:
        """Bytes that the graphs of all ``parts`` hold, and whether they may."""
        room = self.memory
        if room is None:
            room = _stream.budget(parts.like.device) // self._MODEST
        solves = any(isinstance(block, ADMMBlock) for block in self.blocks)
        image = parts.b.numel() * parts.b.element_size()
        held = self._HELD[solves] * self.iterations * image
        return held, held <= room

    def _rather_whole(self, parts) -> bool:
        """Whether a gradient is better taken of the whole image: on a card, where there
        is no linear solve whose arrays the parts would save, or a network whose records
        are more than those, and all graphs may wait. A40, 256^3, 8 coils, 6 steps of
        FISTA with wavelets in plane, an iteration: whole 123 ms and 3155 MiB, parts
        whose graphs wait 142 and 3755, parts run twice 177 and 874. ADMM with total
        variation: 336 and 2499, 331 and 2145, 480 and 816. ADMM with a network over
        planes: 472 and 1578, 540 and 5276, 733 and 1145."""
        priors = [p for block in self.blocks for p in getattr(block, "priors", ())]
        solves = any(isinstance(block, ADMMBlock) for block in self.blocks)
        solves = solves and not any(hasattr(p, "denoiser") for p in priors)
        card = parts.like.device.type == "cuda"
        frames = type(parts) is _items.Items  # whose products need more for all
        return card and not solves and not frames and self._waiting(parts)[1]

    def _seen(self, few: Unrolled) -> None:
        """``few`` has run."""

    def _run(self, normal, b, x0) -> torch.Tensor:
        if not (self.checkpoint or self.detach):
            near = read_once(self.blocks)
            if any(one is not own for one, own in zip(near, self.blocks, strict=True)):
                return self._made_of(near)._iterated(normal, b, x0)
        return self._iterated(normal, b, x0)

    def _iterated(self, normal, b, x0) -> torch.Tensor:
        with self._keeping():
            state = self.blocks[0].start(normal, b, x0)
            names = _fields(state)
            done = 0
            # One step alone would have no product, and no gradient for what is in it.
            zeros = x0 is None and self.iterations > 1 and not self.detach
            zeros = self.blocks[0].zeros(state) if zeros else []
            if not _turns.learns(self, normal, b, x0):
                # The last step may be less than the others.
                less = type(self.blocks[-1]).finish is not ProximalBlock.finish
                state, done, _ = _turns.run(
                    *(self.block, state, normal, self.iterations),
                    theirs=(b, x0),
                    less=less,
                    zero=x0 is None,
                    zeros=zeros,
                )
            elif not self.checkpoint and not self.detach:
                blocks = all(isinstance(b, ProximalBlock) for b in self.blocks)
                count = self.iterations if blocks else 0
                x = None
                if count:
                    x = _turns.joined(self.block, state, normal, count, zeros)
                if x is not None:
                    return x
            for k in range(done, self.iterations):
                if self.detach:
                    state = _with(state, names, [t.detach() for t in _tensors(state, names)])  # fmt: skip # noqa: E501
                block = self.block(k)
                last = k == self.iterations - 1
                plain = isinstance(block, ProximalBlock) and _silent(block)
                if plain and not self.checkpoint and not self.detach:
                    state = block._advance(
                        state, normal, last, theirs=(b, x0), zeros=zeros
                    )
                else:
                    state = self._step(block, state, normal, names, last)
            return self.block(self.iterations - 1).output(state)

    def _keeping(self, scans: int = 1):
        """Within, denoisers keep what the plan of all iterations gives them."""
        found = getattr(self.blocks[0], "priors", ())
        calls = sum(isinstance(getattr(p, "denoiser", None), Denoiser) for p in found)
        off = self.memory is None or self.checkpoint or self.detach
        if off or not calls or not torch.is_grad_enabled() or current() is not None:
            return contextlib.nullcontext()  # or one scan of a batch
        # A proximal gradient block ends with one more call, ADMM with one less.
        kind = type(self.blocks[-1])
        more = kind.output is not ProximalBlock.output
        less = kind.finish is not ProximalBlock.finish
        calls *= scans * (self.iterations + more - less)
        return Keeping(calls, self.memory).active()

    def _step(self, block, state, normal, names, last=False):
        tensors = _tensors(state, names)
        learns = any(p.requires_grad for p in block.parameters())
        wanted = learns or any(t.requires_grad for t in tensors)
        if not (self.checkpoint and torch.is_grad_enabled() and wanted):
            return block(state, normal, last)
        generators = _generators(block)
        before = [g.get_state() for g in generators]
        made: dict = {}

        def run(*values):
            again = "state" in made
            with _replayed(generators, before) if again else contextlib.nullcontext():
                new = block(_with(state, names, values), normal, last)
            made.setdefault("state", dataclasses.replace(new))
            return tuple(_tensors(new, names))

        out = checkpoint(run, *tensors, use_reentrant=False)
        new = made["state"]
        # What the closure keeps must not hold the step's graph.
        made["state"] = None
        return _with(new, names, out)
