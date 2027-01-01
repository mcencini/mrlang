"""Solver iterations as modules, taken apart as the solvers are: all iterations on a
few places of the readout, or on a few frames, after others (``_places.py``,
``_items.py``), with their gradients, or with the axes in the order that suits the
products (``_layout.py``).

The module (``mr.Unrolled``, ``mr.FixedPoint``) has

- ``_with(priors, divisor, tol)``: itself for a part of the image;
- ``_run(normal, b, x0)``: the image, recorded where a gradient is wanted;
- ``_keeps(parts, few)``: whether what all parts record waits for the gradient;
- ``_rather_whole(parts)``: whether a gradient is better taken of the whole image;
- ``_solves``: whether it goes to the solution, whatever its steps.  Then their size is
  estimated on the parts too; a network of so many steps has that of the whole image, or
  what it makes would depend on the memory;
- ``_seen(few)``, called when ``_with``'s has run, for what it counted.
"""

from __future__ import annotations

import copy

import torch

from . import _items, _layout, _places, _stream, _turns
from ._autograd import Once, constant, live, transposing
from ._blocks import ADMMBlock, FISTABlock, ISTBlock, _inside, given
from ._linop import LinearOperator
from ._norms import above
from ._pridu import PRIDUBlock
from ._solvers import kept

#: The blocks whose steps look at the image through their priors alone.
KNOWN = ISTBlock, FISTABlock, ADMMBlock, PRIDUBlock


def others(blocks, priors, divisor) -> list:
    """The ``blocks`` with other ``priors``, those of one after those of another, and
    the largest eigenvalue that is known already.  Their parameters are the same."""
    left, out = iter(priors), []
    for block in blocks:
        out.append(copy.copy(block))
        out[-1].priors = [next(left) for _ in block.priors]
        out[-1].divisor = divisor
    return out


def solved(module, blocks, normal, b, x0, iterations: int, tol=0.0):
    """The image of ``module``, whose steps are ``blocks``.  None where an iteration,
    or a prior, has to see the image as it is, and for a gradient that no axis
    leaves apart: the order alone gains nothing there."""
    if not all(type(p) in KNOWN for p in blocks):
        return None
    if not all(p.native and p._separate() and p._spends() for p in blocks):
        return None
    learns = _turns.learns(module, normal, b, x0)
    if learns and (not isinstance(normal, LinearOperator) or live(normal)):
        return None
    inputs = b, x0, *given(module)
    priors = [q for p in blocks for q in p.priors]
    times = iterations * max(getattr(p, "cg_iters", 1) for p in blocks)
    vectors = blocks[0].held(b)
    parts, laid = _places.plan(normal, priors, b, b.device, times, vectors), None
    if learns and parts is not None and module._rather_whole(parts):
        return None
    if parts is None:
        laid = None if learns else _layout.plan(normal, priors, b, None, times)
        if laid is None:
            return None
    with torch.no_grad():
        divisor = None  # what the first step begins with: of the whole image
        if getattr(blocks[0], "eigen", False):
            if parts is None or not module._solves:
                divisor = blocks[0].largest(normal, b)
            else:  # the largest of all parts, which nothing joins
                (one,) = others(blocks[:1], parts.priors, None)

                def make():
                    if isinstance(parts, _places.Places):
                        parts.normal._above = above(normal)
                    with _stream.reserve(parts.like, vectors):
                        return parts.largest(one.largest)

                beside = blocks[0]._measures(b)
                key = type(parts).__name__, parts.size, beside, tuple(b.shape), b.device
                divisor = make() if beside is None else kept(normal, key, make)
        if laid is not None:

            def turned(normal, priors, b, x0):
                few = module._with(priors, divisor, tol)
                x = few._run(normal, b, x0)
                module._seen(few)
                return x

            return _layout.solved(laid, turned, b, x0)
    needs = [x is not None and x.requires_grad for x in inputs]
    run = Parts(module, parts, divisor, vectors, needs, tol, inputs[2:])
    if learns:
        # A network moves to its device at its first run: before its parameters are
        # recorded, so that the gradients fit them.
        for net in map(_inside, priors):
            trained = isinstance(net, torch.nn.Module) and any(
                p.requires_grad for p in net.parameters()
            )
            if trained and hasattr(net, "_on_device"):
                net._on_device(training=True)
    return InParts.apply(run, *inputs) if learns else run.once(x0)


class Parts:
    """The iterations of a ``module`` on one part of the image after another."""

    def __init__(self, module, parts, divisor, vectors, needs, tol, inputs) -> None:
        self.module, self.parts, self.divisor = module, parts, divisor
        self.vectors, self.needs, self.tol = vectors, needs, tol
        self.given = list(inputs)
        self.size = _items.size(parts.b, tol)
        self.graphs: dict = {}

    def once(self, x0) -> torch.Tensor:
        """The image, and nothing recorded."""

        def run(normal, b, priors, start, tol):
            few = self.module._with(priors, self.divisor, tol)
            further = type(self.parts) is _items.Items  # may be taken apart itself
            x = (few.forward if further else few._run)(normal, b, start)
            self.module._seen(few)
            return x

        with torch.no_grad(), _stream.reserve(self.parts.like, self.vectors):
            return self.parts.solve(run, x0, self.tol)

    def solve(self, b, x0) -> torch.Tensor:
        """The image, with the graphs of the parts if they are to wait."""
        parts = self.parts
        self.few = self.module._with(parts.priors, self.divisor, self.tol)
        if not self.module._keeps(parts, self.few):
            return self.once(x0)
        out = torch.empty_like(b, memory_format=torch.contiguous_format)
        with _stream.reserve(parts.like, self.vectors):

            def step(at, owned, index):
                x, leaves = self.recorded(at, b, x0, owned)
                place = parts.of(out, at)
                place.copy_(x.detach().reshape(place.shape))
                self.graphs[at] = torch.autograd.graph.get_gradient_edge(x), leaves

            _items.visit(parts, step)
        return out

    def recorded(self, at: int, b, x0, owned):
        """The image of the part from ``at`` on, and what it is a function of."""
        parts, few = self.parts, self.few
        parts._replay()
        leaves = [parts._bring(x, at) for x in (b, x0)]
        few.tol = _items.limit(parts, at, self.tol, self.size, leaves[0], owned)
        for x, need in zip(leaves, self.needs, strict=False):
            if need:
                x.requires_grad_()
        normal = parts.at(at)
        with torch.enable_grad():
            x = few._run(normal, *leaves)
        self.module._seen(few)
        return x, leaves + self.given

    def pull(self, g, b, x0) -> list:
        """The gradients by ``b``, ``x0`` and the parameters for ``g`` of the image,
        from one part after another."""
        parts, found = self.parts, [None] * len(self.needs)
        wanted = [i for i, need in enumerate(self.needs) if need]
        whole = _items.size(g, 1.0)
        now = [(g, g.get_state()) for g in _places.generators(parts.priors)]
        again = torch._C._autograd._get_current_graph_task_keep_graph()

        def step(at, owned, index):
            back = parts._bring(g, at)
            if owned < parts.size:  # the next one's
                back = back.clone()
                back.narrow(
                    getattr(parts, "axis", 0), owned, parts.size - owned
                ).zero_()
            kept = self.graphs.get(at) if again else self.graphs.pop(at, None)
            if kept is None:
                kept = self.recorded(at, b, x0, owned)
            else:
                parts.at(at)  # its graph has the operator, not what fills it
            (x, leaves), kept = kept, None
            some = [leaves[i] for i in wanted]
            how = {"allow_unused": True, "retain_graph": at in self.graphs}
            back = back.reshape(parts.like.shape)
            if (tol := getattr(self.module, "backward_tol", None)) is not None:
                self.few.backward_tol = _items.limit(parts, at, tol, whole, back, owned)
            made = torch.autograd.grad([x], some, [back], **how)
            self.module._seen(self.few)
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

        try:
            _items.visit(parts, step)
        finally:
            for generator, state in now:
                generator.set_state(state)
        return found

    def push(self, b, x0, moved) -> torch.Tensor:
        """The change of the image for those of ``b`` and ``x0``, from one part after
        another."""
        parts, how = self.parts, {"memory_format": torch.contiguous_format}
        out = torch.empty_like(b, **how)
        some = [i for i, d in enumerate(moved) if d is not None]
        whole = _items.size(moved[some[0]], 1.0)
        now = [(g, g.get_state()) for g in _places.generators(parts.priors)]

        def step(at, owned, index):
            kept = self.graphs.get(at)
            if kept is None:
                kept = self.recorded(at, b, x0, owned)
            else:
                parts.at(at)  # its graph has the operator, not what fills it
            (x, leaves), kept = kept, None
            along = torch.zeros_like(parts.like, requires_grad=True)
            with transposing(), torch.enable_grad():
                back = torch.autograd.grad(
                    *([x], [leaves[i] for i in some], [along]),
                    create_graph=True,
                    allow_unused=True,
                )
            here = [parts._bring(moved[i], at) for i in some]
            if (tol := getattr(self.module, "backward_tol", None)) is not None:
                self.few.backward_tol = _items.limit(
                    parts, at, tol, whole, here[0], owned
                )
            pairs = [
                (g, d.reshape(g.shape))
                for g, d in zip(back, here, strict=True)
                if g is not None and g.requires_grad
            ]
            place = parts.of(out, at)
            if pairs:
                back, d = zip(*pairs, strict=True)
                (made,) = torch.autograd.grad(back, [along], d)
                place.copy_(made.reshape(place.shape))
            else:
                place.zero_()
            self.module._seen(self.few)

        try:
            _items.visit(parts, step)
        finally:
            for generator, state in now:
                generator.set_state(state)
        return out


class InParts(Once):
    """All iterations on a few places after others, and their gradient alike: a part
    runs once for the image and again for its gradient, unless its graph was kept.
    Then nothing of the iterations waits in between, neither their images nor what a
    network computes."""

    @staticmethod
    def forward(ctx, given, b, x0, *parameters):
        ctx.given = given
        ctx.save_for_backward(b, x0, *parameters)
        ctx.save_for_forward(b, x0)
        return given.solve(constant(b), x0 if x0 is None else constant(x0))

    @staticmethod
    def backward(ctx, g):
        b, x0, *_ = ctx.saved_tensors
        return None, *ctx.given.pull(g, b, x0)

    absent = True

    @staticmethod
    def jvp(ctx, _given, b, x0, *parameters):
        if any(p is not None and p.any() for p in parameters):
            raise NotImplementedError("along what is learned")
        if b is None and x0 is None:
            return None
        return ctx.given.push(*ctx.saved_tensors[:2], (b, x0))
