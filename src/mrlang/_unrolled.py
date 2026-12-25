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

from . import _items, _layout, _places, _stream, _turns
from ._autograd import Once, apart, constant, live
from ._batch import Batch, together
from ._blocks import ADMMBlock, FISTABlock, ISTBlock, ProximalBlock, _silent
from ._denoiser import Denoiser
from ._keeping import Keeping, current
from ._linop import LinearOperator
from ._solvers import max_eig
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
    own = getattr(normal, "ishape", None)
    if own is None or not isinstance(b, torch.Tensor) or b.dim() <= len(own):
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

    def _with(self, priors, divisor) -> Unrolled:
        """This network with other ``priors``, those of its blocks one after
        another, and the largest eigenvalue that is known already."""
        other, left = copy.copy(self), iter(priors)
        other._modules = dict(self._modules)
        blocks = []
        for block in self.blocks:
            blocks.append(copy.copy(block))
            blocks[-1].priors = [next(left) for _ in block.priors]
            blocks[-1].divisor = divisor
        other.blocks = nn.ModuleList(blocks)
        return other

    def _whole(self, normal, b, x0) -> torch.Tensor | None:
        """The image, from all iterations as the solvers run theirs: on a few places
        of the readout, or a few frames, after others (``_places.py``), or with the
        axes in the order that suits the products (``_layout.py``).  None where an
        iteration, or a prior, has to see the image as it is, and for a gradient that
        no axis leaves apart: the order alone gains nothing there."""
        blocks = list(self.blocks)
        if not all(type(p) in (ISTBlock, FISTABlock, ADMMBlock) for p in blocks):
            return None
        plain = all(p.native and p._separate() and p._spends() for p in blocks)
        if self.checkpoint or self.detach or not plain:
            return None
        learns = _turns.learns(self, normal, b, x0)
        if learns and (not isinstance(normal, LinearOperator) or live(normal)):
            return None
        priors = [q for p in blocks for q in p.priors]
        times = self.iterations * max(getattr(p, "cg_iters", 1) for p in blocks)
        vectors = 4 + len(blocks[0].priors)
        parts = _places.plan(normal, priors, b, b.device, times, vectors)
        laid = None
        if parts is None and learns:
            return None
        if parts is None:
            laid = _layout.plan(normal, priors, b, None, times, True)
            if laid is None:
                return None
        with torch.no_grad():
            divisor = None
            if any(getattr(p, "eigen", False) for p in blocks):
                divisor = max_eig(normal, b)
            if laid is not None:
                order, priors = laid
                given = order.normal, order.there(b), order.there(x0)
                return order.back(self._with(priors, divisor)._run(*given))

            def run(N, c, priors, start, _):
                few = self._with(priors, divisor)
                apart = type(parts) is _items.Items  # maybe further
                return (few.forward if apart else few._run)(N, c, start)

            if not learns:
                with _stream.reserve(parts.like, vectors):
                    return parts.solve(run, x0)
        inputs = b, x0, *self.parameters()
        needs = [x is not None and x.requires_grad for x in inputs]
        given = _Parts(self, parts, divisor, run, vectors, needs)
        return _InParts.apply(given, *inputs)

    def _run(self, normal, b, x0) -> torch.Tensor:
        with self._keeping():
            state = self.blocks[0].start(normal, b, x0)
            names = _fields(state)
            done = 0
            if not _turns.learns(self, normal, b, x0):
                # The last step may be less than the others.
                less = type(self.blocks[-1]).finish is not ProximalBlock.finish
                state, done, _ = _turns.run(
                    *(self.block, state, normal, self.iterations),
                    theirs=(b, x0),
                    less=less,
                )
            for k in range(done, self.iterations):
                if self.detach:
                    state = _with(state, names, [t.detach() for t in _tensors(state, names)])  # fmt: skip # noqa: E501
                block = self.block(k)
                last = k == self.iterations - 1
                plain = isinstance(block, ProximalBlock) and _silent(block)
                if plain and not self.checkpoint and not self.detach:
                    state = block._advance(state, normal, last, theirs=(b, x0))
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


class _Parts:
    """An unrolled network taken apart, for ``_InParts``: iterations on a few places,
    or frames, recorded for a gradient."""

    #: Images an iteration keeps for its gradient, with a linear solve or without, and
    #: the part of the budget they may take where nobody says how much.
    HELD, MODEST = {True: 7, False: 4}, 8

    def __init__(self, network, parts, divisor, run, vectors, needs) -> None:
        self.parts, self.run, self.vectors = parts, run, vectors
        self.given = list(network.parameters())
        self.needs = needs
        self.few = few = network._with(parts.priors, divisor)
        image = parts.b.numel() * parts.b.element_size()
        blocks = list(network.blocks)
        learned = any(hasattr(p, "denoiser") for p in parts.priors)
        solves = any(isinstance(block, ADMMBlock) for block in blocks)
        room = few.memory
        if room is None:
            room = _stream.budget(parts.like.device) // self.MODEST
        #: Whether the graphs of all parts wait for the gradient.  A second run costs
        #: a third more time, and nothing with a network, which runs again anyway.
        held = self.HELD[solves] * few.iterations * image
        self.keeps = not learned and held <= room
        if few.memory is None:  # what all iterations would keep of the whole image
            few.memory = few.iterations * image
        self.graphs: dict = {}

    def recorded(self, at: int, b, x0):
        """The image of the part from ``at`` on, and what it is a function of."""
        self.parts._replay()
        leaves = [self.parts._bring(x, at) for x in (b, x0)]
        for x, need in zip(leaves, self.needs, strict=False):
            if need:
                x.requires_grad_()
        normal = self.parts.at(at)
        with torch.enable_grad():
            return self.few._run(normal, *leaves), leaves + self.given

    def solve(self, b, x0) -> torch.Tensor:
        parts = self.parts
        with _stream.reserve(parts.like, self.vectors):
            if not self.keeps:
                return parts.solve(self.run, x0)
            out = torch.empty_like(b, memory_format=torch.contiguous_format)
            for at in parts.starts():
                x, leaves = self.recorded(at, b, x0)
                place = parts.of(out, at)
                place.copy_(x.detach().reshape(place.shape))
                self.graphs[at] = torch.autograd.graph.get_gradient_edge(x), leaves
            return out

    def pull(self, g, b, x0) -> list:
        """The gradients by ``b``, ``x0`` and the parameters for ``g`` of the image,
        from one part after another."""
        parts, found = self.parts, [None] * len(self.needs)
        wanted = [i for i, need in enumerate(self.needs) if need]
        starts = parts.starts()
        now = [(p, p.get_state()) for p in _own_generators(parts.priors)]
        for at, after in zip(starts, [*starts[1:], None], strict=True):
            back = parts._bring(g, at)
            if after is not None and after < at + parts.size:  # the next one's
                back = back.clone()
                back.narrow(0, after - at, at + parts.size - after).zero_()
            again = torch._C._autograd._get_current_graph_task_keep_graph()
            kept = self.graphs.get(at) if again else self.graphs.pop(at, None)
            if kept is None:
                kept = self.recorded(at, b, x0)
            else:
                parts.at(at)  # its graph has the operator, not what fills it
            (x, leaves), kept = kept, None
            some = [leaves[i] for i in wanted]
            how = {"allow_unused": True, "retain_graph": at in self.graphs}
            back = back.reshape(parts.like.shape)
            made = torch.autograd.grad([x], some, [back], **how)
            del x, leaves, some
            for i, d in zip(wanted, made, strict=True):
                if d is None:
                    continue
                if i >= 2:
                    found[i] = d if found[i] is None else found[i] + d
                    continue
                if found[i] is None:
                    how = {"memory_format": torch.contiguous_format}
                    found[i] = torch.zeros_like(b, **how)
                place = parts.of(found[i], at)
                place += d.reshape(place.shape).to(place.device)
        for generator, state in now:
            generator.set_state(state)
        return found


def _own_generators(priors) -> list[torch.Generator]:
    found = (getattr(getattr(p, "denoiser", p), "_generator", None) for p in priors)
    return list({id(g): g for g in found if g is not None}.values())


class _InParts(Once):
    """All iterations on a few places after others, and their gradient alike: a part
    runs once for the image and again for its gradient, unless its graph was kept.
    Then nothing of the iterations waits in between, neither their images nor what a
    network computes."""

    @staticmethod
    def forward(ctx, given, b, x0, *parameters):
        ctx.given = given
        ctx.save_for_backward(b, x0, *parameters)
        return given.solve(constant(b), x0 if x0 is None else constant(x0))

    @staticmethod
    def backward(ctx, g):
        b, x0, *_ = ctx.saved_tensors
        return None, *ctx.given.pull(g, b, x0)
