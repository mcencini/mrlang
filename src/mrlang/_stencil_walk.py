"""Several stencils in one launch on a card (runtime/common/walks.h).

A block owns a tile of the answer, walks along the first axis and keeps the halos
between the steps in its shared memory, so that no array lies between them.  Fixed
weights only: a derivative by weights needs what lies in between.
"""

import contextlib
import re
from typing import NamedTuple

import torch

from . import _choices
from ._call import call, extension
from ._stencil import _Apply, _form, _kernel, _Spec


def _chain_form(steps, tile=None, threads=256):
    """One function for (form, whether it is transposed) after each other.

    With a tile a card takes them as one launch (WalkStencils.cpp): a block owns
    the tile, walks along the first axis and keeps the halos between the steps in
    its shared memory.  Each step's weights are an argument of their own.
    """
    given, tensors, body, before = [], [], [], "%x"
    for k, (spec, transposed) in enumerate(steps):
        lines = _form(spec, 0 if transposed else 2).splitlines()
        head = re.match(r".*\(%a: (.*), %b: (.*), %out: (.*)\) \{", lines[0])
        if not k:
            given.append(f"%a: {head[1]}")
            tensors.append(lines[1])
        given.append(f"%b{k}: {head[2]}")
        tensors.append(lines[2].replace("%v ", f"%v{k} ").replace("%b ", f"%b{k} "))
        end = next(i for i, t in enumerate(lines) if "materialize_in" in t)
        last = re.search(r"in_destination %(\w+) ", lines[end])[1]
        source = before
        before = f"%s{k}_{last}"

        def named(m, k=k, source=source):
            name = m[1]
            return {"x": source, "v": f"%v{k}"}.get(name, f"%s{k}_{name}")

        body += [re.sub(r"%(\w+)", named, line) for line in lines[3:end]]
    out = head[3]
    how = ""
    if tile is not None:
        sizes = ", ".join(map(str, tile))
        how = f"attributes {{mri.tile = array<i64: {sizes}>, mri.threads = {threads}}} "
    kind = out.replace("memref", "tensor")
    return "\n".join(
        [
            f"func.func @mrlang_kernel({', '.join(given)}, %out: {out}) {how}{{",
            *tensors,
            *body,
            f"  bufferization.materialize_in_destination {before} in restrict writable "
            f"%out : ({kind}, {out}) -> ()",
            "  return",
            "}",
            "",
        ]
    )


class Walk(NamedTuple):
    steps: tuple[tuple[_Spec, bool], ...]  # and whether each is transposed
    tile: tuple[int, ...]
    threads: int

    @property
    def kind(self):
        return self.steps[0][0].kind

    @property
    def dtype(self):
        return self.steps[0][0].dtype

    @property
    def ends(self):
        """The shapes of what goes in and out."""
        (first, back), (last, turned) = self.steps[0], self.steps[-1]
        return (
            first.output_shape if back else first.shape,
            last.shape if turned else last.output_shape,
        )

    def form(self):
        return _chain_form(self.steps, self.tile, self.threads)

    def transposed(self):
        """The way back in one launch, or None if it takes several."""
        if any(spec.response is not None for spec, _ in self.steps):
            return None
        steps = tuple((spec, not back) for spec, back in reversed(self.steps))
        found = best(steps, torch.device("cpu"), self.tile)
        return found and found.walk


class Launch(NamedTuple):
    """A walk, and what the formula expects of it."""

    walk: Walk
    seconds: float
    shared: int  # bytes of a block's shared memory
    evaluated: int  # places worked out, those of the halos included


def _machine(device):
    if device.type == "cuda":
        return _choices.machine(device)
    known = next(iter(_choices._known()["MACHINES"].values()))
    return _choices._reached(known, "cuda")


def _described(spec, back):
    grid = spec.shape[bool(spec.routes) :]
    size = spec.weight_dtype.itemsize
    a, b = (spec.shape[0], spec.output_shape[0]) if spec.routes else (1, 1)
    return (
        tuple(d for row in spec.offsets for d in row),
        spec.periodic,
        spec.clamp,
        back,
        float(len(spec.offsets) * size if len(spec.weight_shape) > 1 else 0),
        *((b, a) if back else (a, b)),
    ), grid


def best(steps, device, tile=()):
    """The launch that takes ``steps`` at once, with this tile or the one that the
    formula finds fastest; None if they cannot share one."""
    given, grids = zip(*(_described(*step) for step in steps), strict=True)
    fast = extension()
    if fast is None or not 2 <= len(grids[0]) <= 3:
        return None
    if any(s.factor_offsets or s.strides or s.active_terms for s, _ in steps):
        return None
    numbers = _choices._numbers(_machine(device))
    size = float(steps[0][0].dtype.itemsize)
    found = fast.stencil_walk(grids[0], given, size, numbers, tuple(tile))
    if found is None:
        return None
    seconds, threads, shared, evaluated, tile = found
    return Launch(Walk(tuple(steps), tuple(tile), threads), seconds, shared, evaluated)


def alone(spec, device):
    """The seconds of one stencil as a launch of its own, by the same formula."""
    given, grid = _described(spec, False)
    numbers = _choices._numbers(_machine(device))
    return extension().stencil_alone(grid, given, float(spec.dtype.itemsize), numbers)


def walked(walk, x, weights):
    """The steps of ``x``; each has weights of its own."""
    return _Walk.apply(walk, x, *weights)


def back(walk, y, weights):
    """The transpose of ``walked``, in one launch if it can be."""
    weights = tuple(reversed(weights))
    turned = walk.transposed()
    if turned is not None:
        return walked(turned, y, weights)
    for (spec, transposed), w in zip(reversed(walk.steps), weights, strict=True):
        slots = (y, w, None) if transposed else (None, w, y)
        y = _Apply.apply(spec, *slots)
    return y


class _Walk(torch.autograd.Function):
    @staticmethod
    def forward(walk, x, *weights):
        fn = _kernel(walk, None)
        args = []
        for v in (x, *weights):
            v = v.resolve_conj().resolve_neg().contiguous()
            args.append(v.clone() if args and torch._C._overlaps(v, args[0]) else v)
        out = torch.empty(walk.ends[1], dtype=walk.dtype, device=x.device)
        card = x.device.type == "cuda"
        with torch.cuda.device(x.device) if card else contextlib.nullcontext():
            call(fn, *args, out, kind=walk.kind)
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.walk, _, *weights = inputs
        ctx.save_for_backward(*weights)
        ctx.save_for_forward(*weights)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, grad):
        if any(ctx.needs_input_grad[2:]) or any(
            spec.response is not None for spec, _ in ctx.walk.steps
        ):
            raise RuntimeError("steps of one launch are differentiated by their field")
        rest = (None,) * len(ctx.saved_tensors)
        if grad is None:
            return None, None, *rest
        return None, back(ctx.walk, grad, ctx.saved_tensors), *rest

    @staticmethod
    def jvp(ctx, _, tangent, *weights):
        if any(w is not None for w in weights) or any(
            spec.response is not None for spec, _ in ctx.walk.steps
        ):
            raise RuntimeError("steps of one launch are differentiated by their field")
        return None if tangent is None else walked(ctx.walk, tangent, ctx.saved_tensors)

    @staticmethod
    def vmap(info, in_dims, walk, *given):
        results = [
            _Walk.apply(
                walk,
                *(
                    v if axis is None else v.select(axis, i)
                    for v, axis in zip(given, in_dims[1:], strict=True)
                ),
            )
            for i in range(info.batch_size)
        ]
        return torch.stack(results), 0
