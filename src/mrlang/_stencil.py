"""Internal frontend for the compiler's fixed-grid finite offsets, on a processor
and on a card."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import itertools
import math
import operator
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

import torch
import torch.autograd.forward_ad as fw

from . import _compile, _runtime
from ._call import call
from ._stencil_response import Pointwise

_ELEMENT = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.complex64: "complex<f32>",
    torch.complex128: "complex<f64>",
}


_REAL = {torch.complex64: torch.float32, torch.complex128: torch.float64}


class _Spec(NamedTuple):
    shape: tuple[int, ...]
    dtype: torch.dtype
    weight_shape: tuple[int, ...]
    weight_dtype: torch.dtype
    offsets: tuple[tuple[int, ...], ...]
    periodic: tuple[bool, ...]
    clamp: tuple[bool, ...]
    output_shape: tuple[int, ...]
    routes: tuple[tuple[int, int, int], ...]
    factor_offsets: tuple[tuple[tuple[int, ...], ...], ...]
    strides: tuple[int, ...]
    response: str | Pointwise | None = None
    factor_shapes: tuple[tuple[int, ...], ...] = ()
    factor_channels: tuple[tuple[int, ...], ...] = ()
    active_terms: tuple[bool, ...] = ()
    kind: str = "cpu"


def _offset(d):
    if isinstance(d, bool):
        raise TypeError("an offset must be an integer")
    d = operator.index(d)
    if not -(2**63) <= d < 2**63:
        raise ValueError("offset outside signed 64-bit range")
    return d


#: Devices with a lowering.  A card counts the places of an array in 32 bits.
_KINDS = ("cpu", "cuda")
_ON_CARD = 2**32


def on_one(*tensors) -> bool:
    """Whether these are strided and lie on one processor or card with a lowering."""
    device = tensors[0].device
    return device.type in _KINDS and all(
        t.device == device and t.layout == torch.strided for t in tensors
    )


def _for_card(spec):
    """Refuse what a card's kernel of this form could not do."""
    shapes = spec.shape, spec.weight_shape, *spec.factor_shapes
    if max(map(math.prod, shapes)) >= _ON_CARD:
        raise ValueError("a card's stencil takes fewer than 2**32 numbers")
    _written_out(spec.response)


def _written_out(response):
    if isinstance(response, Pointwise) and response.needs_library():
        raise NotImplementedError(
            "exponentials, logarithms and sines of a stencil response run on a card "
            "in single precision only"
        )


def stencil(
    field: torch.Tensor,
    weights: torch.Tensor,
    offsets: Sequence[Sequence[int]],
    periodic: Sequence[bool],
    *,
    clamp: Sequence[bool] | None = None,
    channels: tuple[int, int] | None = None,
    routes: Sequence[tuple[int, int, int]] | None = None,
    factor: torch.Tensor | None = None,
    factor_offsets: Sequence[Sequence[int]] | None = None,
    factors: Sequence[tuple[torch.Tensor, Sequence[Sequence[int]]]] = (),
    factor_channels: Sequence[Sequence[int | None]] | None = None,
    strides: Sequence[int] | None = None,
    input_spatial: Sequence[int] | None = None,
    adjoint: bool = False,
    response: str | Pointwise | None = None,
) -> torch.Tensor:
    """Sum weights[t,p] * field[p + offsets[t]], or apply the field adjoint.

    Nonperiodic axes use zero exterior unless their clamp flag is true.
    Give one weight per term, or one per term and output point.
    For leading channel axes give channels=(inputs, outputs) and one
    (output, input, weight slot) route per offset. Slots may repeat and
    weights have shape (slots,) or (slots, *spatial). The adjoint uses
    the same forward routes and channel counts.
    Optional factor and factor_offsets multiply each term by a second
    sample on the same input channel. Pass field as factor to express
    a quadratic rule. Each (tensor, offsets) in factors multiplies
    every term by another shifted sample, supporting higher powers
    and cross terms. Optional factor_channels gives one row per
    factor (starting with factor, if supplied) and one channel per
    term. None omits the factor in that term. With explicit rows,
    routed factors may have different numbers of channels. Scalar
    grids have just channel 0. adjoint transposes only the first
    field with the factors fixed. Autograd differentiates all inputs.
    With positive spatial strides, sample at strides*p + offset.
    Sitewise weights use the decimated grid. The decimated adjoint
    needs the original input_spatial extents without channels.
    response="pseudo_huber" applies sqrt(1 + abs(u)**2) - 1 to each
    output sum u. "influence" gives its gradient in the real pairing.
    Use automatic differentiation for the resulting nonlinear map.
    All arrays lie on the processor or on one card. Uses a prebuilt
    bundle for it or the compiler with MRLANG_JIT=1.
    """
    if not on_one(field, weights):
        raise ValueError("stencil needs strided tensors on one processor or card")
    kind = field.device.type
    if not field.ndim or not field.numel():
        raise ValueError("stencil needs a nonempty grid")
    if field.dtype not in _ELEMENT or weights.dtype not in (
        field.dtype,
        _REAL.get(field.dtype, field.dtype),
    ):
        raise TypeError("use real or complex f32/f64 and matching or real weights")
    if response is not None:
        if isinstance(response, Pointwise):
            if response.dtype != field.dtype:
                raise ValueError("response dtype must match the field")
        elif response not in ("pseudo_huber", "influence"):
            raise ValueError("use pseudo_huber or influence for a stencil response")
        if adjoint:
            raise ValueError(
                "a nonlinear stencil needs a linearization for its adjoint"
            )
    shifts = tuple(tuple(_offset(d) for d in row) for row in offsets)
    spatial = tuple(field.shape)
    incoming = outgoing = ()
    mapping = ()
    nslots = len(shifts)
    if channels is not None or routes is not None:
        if channels is None or routes is None or len(channels) != 2:
            raise ValueError("supply (inputs, outputs) and channel routes together")
        inputs, outputs = map(_offset, channels)
        if min(inputs, outputs) <= 0 or field.ndim < 2:
            raise ValueError("need positive channel counts and a spatial grid")
        spatial = tuple(field.shape[1:])
        incoming, outgoing = (inputs,), (outputs,)
        if field.shape[0] != (outputs if adjoint else inputs):
            raise ValueError("field channel count does not match the stencil")
        mapping = tuple(tuple(_offset(i) for i in row) for row in routes)
        if len(mapping) != len(shifts) or any(len(row) != 3 for row in mapping):
            raise ValueError("give one (output, input, slot) route per offset")
        nslots = weights.shape[0] if weights.ndim else 0
        for o, i, s in mapping:
            if not (0 <= o < outputs and 0 <= i < inputs and 0 <= s < nslots):
                raise ValueError("channel or slot outside its declared extent")
    rank = len(spatial)
    steps = (1,) * rank if strides is None else tuple(map(_offset, strides))
    if len(steps) != rank or any(s <= 0 for s in steps):
        raise ValueError("give one positive stride per spatial axis")
    if adjoint and input_spatial is None and any(s != 1 for s in steps):
        raise ValueError("decimated adjoint needs input_spatial")
    fine = spatial if input_spatial is None else tuple(map(_offset, input_spatial))
    if len(fine) != rank or any(n <= 0 for n in fine):
        raise ValueError("need positive input_spatial extents")
    coarse = tuple(1 + (n - 1) // s for n, s in zip(fine, steps, strict=True))
    if spatial != (coarse if adjoint else fine):
        raise ValueError("field shape is inconsistent with input_spatial and strides")
    shape, output_shape = (*incoming, *fine), (*outgoing, *coarse)
    flags = tuple(periodic)
    if not shifts or any(len(row) != len(spatial) for row in shifts):
        raise ValueError("give one or more full-rank offsets")
    if len(flags) != len(spatial) or any(not isinstance(p, bool) for p in flags):
        raise ValueError("give one boolean periodic flag per grid axis")
    edges = tuple(clamp) if clamp is not None else (False,) * len(spatial)
    if len(edges) != len(spatial) or any(not isinstance(p, bool) for p in edges):
        raise ValueError("give one boolean clamp flag per grid axis")
    if any(wrap and edge for wrap, edge in zip(flags, edges, strict=True)):
        raise ValueError("an axis cannot be both periodic and clamped")
    if weights.shape not in ((nslots,), (nslots, *coarse)):
        raise ValueError("weights must have shape (slots,) or (slots, *output_spatial)")
    if factor is not None or factor_offsets is not None:
        if factor is None or factor_offsets is None:
            raise ValueError("supply factor and factor_offsets together")
        factors = ((factor, factor_offsets), *factors)
    if factor_channels is not None and (
        not factors or len(factor_channels) != len(factors)
    ):
        raise ValueError("give one factor_channels row per factor")
    fields, blocks, channels_by_factor = [], [], []
    for j, (z, displacements) in enumerate(factors):
        if (
            not isinstance(z, torch.Tensor)
            or not on_one(field, z)
            or z.dtype != field.dtype
            or z.ndim != len(shape)
            or not z.numel()
            or z.shape[-rank:] != fine
            or (factor_channels is None and z.shape != shape)
        ):
            raise ValueError("factor must match the forward input grid and dtype")
        if factor_channels is not None:
            row = factor_channels[j]
            if len(row) != len(shifts):
                raise ValueError("give one factor channel per term")
            extent = z.shape[0] if mapping else 1
            selected = []
            for c in row:
                if c is None:
                    selected.append(-1)
                else:
                    c = _offset(c)
                    if not 0 <= c < extent:
                        raise ValueError("factor channel outside its declared extent")
                    selected.append(c)
            channels_by_factor.append(tuple(selected))
        extra = tuple(tuple(_offset(d) for d in row) for row in displacements)
        if len(extra) != len(shifts) or any(len(row) != rank for row in extra):
            raise ValueError("give one spatial factor offset per term")
        fields.append(z)
        blocks.append(extra)
    spec = _Spec(
        shape,
        field.dtype,
        tuple(weights.shape),
        weights.dtype,
        shifts,
        flags,
        edges,
        output_shape,
        mapping,
        tuple(blocks),
        steps if any(s != 1 for s in steps) else (),
        response,
        tuple(tuple(z.shape) for z in fields),
        tuple(channels_by_factor),
        kind=kind,
    )
    if kind == "cuda":
        _for_card(spec)
    slots = (None, weights, field) if adjoint else (field, weights, None)
    slots = (*slots, *fields)
    if fw._current_level >= 0:
        ft = torch._C._functorch
        transforms = [t.key() for t in ft.get_interpreter_stack() or ()]
        levels = transforms.count(ft.TransformType.Jvp)
        if levels > 2:
            raise NotImplementedError("stencil supports up to two nested JVPs")
        if levels == 2:
            # The inner dual is visible only when the innermost AD
            # transform is forward. A grad inside both JVPs hides it.
            if ft.TransformType.Grad in transforms and (
                transforms.count(ft.TransformType.Grad) != 1
                or transforms[-1] != ft.TransformType.Jvp
            ):
                raise NotImplementedError(
                    "two stencil JVPs combined with grad require one reverse "
                    "pass and an innermost JVP"
                )
            return _nested(spec, slots)
    return _Apply.apply(spec, *slots)


def _nested(spec, slots):
    # Saving primals inside a custom Function's JVP strips the outer
    # tangent. Split the inner dual first so each product still carries it.
    pairs = [fw.unpack_dual(v) if v is not None else (None, None) for v in slots]
    primals, tangents = zip(*pairs, strict=True)
    value = _Apply.apply(spec, *primals)
    tangent = _tangent(spec, primals, tangents)
    return value if tangent is None else fw.make_dual(value, tangent)


def _response_action(spec, slots, d, *, transpose):
    # Recompute the sum inside the slope kernel to avoid saving an extra
    # grid in the forward pass. Complex pullbacks use the real pairing.
    if isinstance(spec.response, Pointwise):

        def column(i):
            return _Apply.apply(
                spec._replace(response=spec.response.partial(i)), *slots
            )

        a = column(0)
        if not d.is_complex():
            return d * a
        b = column(1)
        if transpose:
            return torch.complex((a.conj() * d).real, (b.conj() * d).real)
        return d.real * a + d.imag * b
    if spec.response == "pseudo_huber":
        slope = _Apply.apply(spec._replace(response="influence"), *slots)
        if slope.is_complex() and not transpose:
            return (slope.conj() * d).real
        return slope * d
    if spec.response == "influence" and spec.dtype not in _REAL:
        return _Apply.apply(spec._replace(response="curvature"), *slots) * d
    u = _Apply.apply(spec._replace(response=None), *slots)
    if u.is_complex():
        # The influence Jacobian is symmetric. Write it as h^-3 I plus
        # an outer product along i*u to avoid radial cancellation.
        # The arbitrary common scale cancels, including in derivatives.
        scale = torch.maximum(u.real.abs(), u.imag.abs()).clamp_min(1).detach()
        r, a, b = scale.reciprocal(), u.real / scale, u.imag / scale
        root = (r.square() + a.square() + b.square()).sqrt()
        inv = r / root
        unit = torch.complex(a / root, b / root)
        return inv * (inv.square() * d + 1j * unit * (unit.conj() * d).imag)
    # Third scalar derivative of the real penalty.
    inv = torch.hypot(u, torch.ones_like(u)).reciprocal()
    return (-3 * (u * inv) * inv.pow(4)) * d


def _partial(spec, slot):
    # A missing factor has value one and derivative zero. Preserve the
    # intersection across repeated partials, even when the next call
    # transposes a different field or the coefficient slots.
    if slot < 3 or not spec.factor_channels:
        return spec
    channels = spec.factor_channels[slot - 3]
    active = spec.active_terms or (True,) * len(channels)
    keep = tuple(a and c >= 0 for a, c in zip(active, channels, strict=True))
    return spec if keep == active else spec._replace(active_terms=keep)


def _tangent(spec, slots, tangents):
    if spec.response is not None:
        direction = _tangent(spec._replace(response=None), slots, tangents)
        if direction is None:
            return None
        return _response_action(spec, slots, direction, transpose=False)
    result = None
    for i, d in enumerate(tangents):
        if d is not None:
            args = list(slots)
            args[i] = d
            term = _Apply.apply(_partial(spec, i), *args)
            result = term if result is None else result + term
    return result


def _type(shape, dtype):
    return "tensor<" + "".join(f"{n}x" for n in shape) + _ELEMENT[dtype] + ">"


def _response_dtype(spec):
    if spec.response == "pseudo_huber":
        return _REAL.get(spec.dtype, spec.dtype)
    return spec.dtype


def _response(spec, grid, output):
    """Emit a pointwise consumer of the completed sum for Linalg fusion."""
    elem = _ELEMENT[_REAL.get(spec.dtype, spec.dtype)]
    kind = _ELEMENT[spec.dtype]
    result = _ELEMENT[_response_dtype(spec)]
    rank = len(spec.output_shape)
    dims = ", ".join(f"d{i}" for i in range(rank))
    identity = f"affine_map<({dims}) -> ({dims})>"
    loops = ", ".join(['"parallel"'] * rank)
    # Scale the hypotenuse before squaring. Rationalize h - 1 as
    # sum_i u_i * (u_i / (h + 1)) to preserve small differences.
    lines = [
        f"  %init = tensor.empty() : {output}",
        f"  %value = linalg.generic {{indexing_maps = [{identity}, {identity}], "
        f"iterator_types = [{loops}]}} ins(%y : {grid}) outs(%init : {output}) {{",
        f"  ^bb0(%u: {kind}, %unused: {result}):",
        f"    %one = arith.constant 1.0 : {elem}",
    ]
    if isinstance(spec.response, Pointwise):
        value = spec.response.emit(lines, elem, kind)
        return [*lines, f"    linalg.yield {value} : {result}", f"  }} -> {output}"]
    parts = ("re", "im") if spec.dtype in _REAL else ("u",)
    scale = "%one"
    for p in parts:
        if p != "u":
            lines.append(f"    %{p} = complex.{p} %u : {kind}")
        lines += [
            f"    %abs_{p} = math.absf %{p} : {elem}",
            f"    %large_{p} = arith.cmpf ogt, %abs_{p}, {scale} : {elem}",
            f"    %scale_{p} = arith.select %large_{p}, %abs_{p}, {scale} : {elem}",
        ]
        scale = f"%scale_{p}"
    lines += [
        f"    %r = arith.divf %one, {scale} : {elem}",
        f"    %rr = arith.mulf %r, %r : {elem}",
    ]
    total = "%rr"
    for p in parts:
        lines += [
            f"    %v_{p} = arith.divf %{p}, {scale} : {elem}",
            f"    %sq_{p} = arith.mulf %v_{p}, %v_{p} : {elem}",
            f"    %q_{p} = arith.addf {total}, %sq_{p} : {elem}",
        ]
        total = f"%q_{p}"
    lines.append(f"    %root = math.sqrt {total} : {elem}")
    value = "%result"
    if spec.response == "pseudo_huber":
        lines.append(f"    %den = arith.addf %root, %r : {elem}")
        for p in parts:
            lines += [
                f"    %ratio_{p} = arith.divf %v_{p}, %den : {elem}",
                f"    %term_{p} = arith.mulf %{p}, %ratio_{p} : {elem}",
            ]
        if len(parts) == 1:
            value = "%term_u"
        else:
            lines.append(f"    %result = arith.addf %term_re, %term_im : {elem}")
    elif spec.response == "influence":
        for p in parts:
            lines.append(f"    %out_{p} = arith.divf %v_{p}, %root : {elem}")
        if len(parts) == 1:
            value = "%out_u"
        else:
            lines.append(f"    %result = complex.create %out_re, %out_im : {kind}")
    else:
        lines += [
            f"    %inv = arith.divf %r, %root : {elem}",
            f"    %square = arith.mulf %inv, %inv : {elem}",
            f"    %result = arith.mulf %square, %inv : {elem}",
        ]
    return [*lines, f"    linalg.yield {value} : {result}", f"  }} -> {output}"]


@functools.lru_cache(maxsize=256)
def _form(spec, missing):
    # A factor transpose exchanges its buffer, shape, offsets and
    # channel choices with the primary field. Omitted terms have already
    # been disabled by _partial and get a valid dummy route.
    shape, shapes = spec.shape, list(spec.factor_shapes)
    offsets, extra = spec.offsets, list(spec.factor_offsets)
    mapping, selected = spec.routes, list(spec.factor_channels)
    if missing >= 3:
        j = missing - 3
        offsets, extra[j] = extra[j], offsets
        shape, shapes[j] = shapes[j], shape
        if selected:
            selected[j], channels = (
                (
                    tuple(route[1] for route in mapping)
                    if mapping
                    else (0,) * len(offsets)
                ),
                selected[j],
            )
            if mapping:
                mapping = tuple(
                    (o, max(0, c), s)
                    for (o, _, s), c in zip(mapping, channels, strict=True)
                )
    field = _type(shape, spec.dtype)
    grid = _type(spec.output_shape, spec.dtype)
    weights = _type(spec.weight_shape, spec.weight_dtype)
    domain, fixed = (weights, field) if missing == 1 else (field, weights)
    by = "by_weights, " if missing == 1 else ""
    shifts = ", ".join(str(d) for row in offsets for d in row)
    flags = ", ".join(str(p).lower() for p in spec.periodic)
    clamp = ""
    if any(spec.clamp):
        edges = ", ".join(str(p).lower() for p in spec.clamp)
        clamp = f", clamp = array<i1: {edges}>"
    routes = ""
    if mapping:
        entries = ", ".join(str(i) for route in mapping for i in route)
        routes = f", routes = array<i64: {entries}>"
    strides = ""
    if spec.strides:
        entries = ", ".join(map(str, spec.strides))
        strides = f", strides = array<i64: {entries}>"
    op = f"!mri.linop<{domain} -> {grid}>"
    before, after = (domain, grid) if missing == 2 else (grid, domain)
    tin, given, out = (t.replace("tensor", "memref") for t in (before, fixed, after))
    output = after
    if spec.response is not None:
        output = _type(spec.output_shape, _response_dtype(spec))
        out = output.replace("tensor", "memref")
    operand = factor = attr = ""
    if extra:
        types = [_type(dims, spec.dtype) for dims in shapes]
        memrefs = [t.replace("tensor", "memref") for t in types]
        # Keep the original symbol for a single factor.
        suffixes = [""] + [str(i) for i in range(1, len(extra))]
        operand = "".join(
            f", %c{i}: {memref}" for i, memref in zip(suffixes, memrefs, strict=True)
        )
        tensors = ", ".join(f"%z{i}" for i in suffixes)
        factor = f" factor {tensors} : {', '.join(types)}"
        entries = ", ".join(str(d) for block in extra for row in block for d in row)
        attr = f", factor_offsets = array<i64: {entries}>"
        if selected:
            entries = ", ".join(str(c) for row in selected for c in row)
            attr += f", factor_channels = array<i64: {entries}>"
        if spec.active_terms:
            entries = ", ".join(str(a).lower() for a in spec.active_terms)
            attr += f", active_terms = array<i1: {entries}>"
    lines = [
        f"func.func @mrlang_kernel(%a: {tin}, %b: {given}{operand}, %out: {out}) {{",
        f"  %x = bufferization.to_tensor %a restrict : {tin}",
        f"  %v = bufferization.to_tensor %b restrict : {given}",
    ]
    if extra:
        for i, memref in zip(suffixes, memrefs, strict=True):
            lines.append(f"  %z{i} = bufferization.to_tensor %c{i} restrict : {memref}")
    lines += [
        f"  %s = mri.stencil %v{factor} {{{by}offsets = array<i64: {shifts}>, "
        f"periodic = array<i1: {flags}>{clamp}{routes}{attr}{strides}}} "
        f": {fixed} as {op}",
    ]
    name = "%s"
    if missing != 2:
        lines.append(f"  %h = mri.adjoint %s : {op}")
        name = "%h"
    lines.append(
        f"  %y = mri.apply {name}, %x : !mri.linop<{before} -> {after}>, {before}"
    )
    result = "%y"
    if spec.response is not None:
        lines.extend(_response(spec, grid, output))
        result = "%value"
    lines += [
        f"  bufferization.materialize_in_destination {result} in restrict writable "
        f"%out : ({output}, {out}) -> ()",
        "  return",
        "}",
        "",
    ]
    return "\n".join(lines)


# Restrict the override to stencil calls in the current execution context.
_bundle: ContextVar[Callable | set[_Spec] | None] = ContextVar(
    "stencil_bundle", default=None
)


def _path(directory, kind="cpu"):
    target = _compile.host_target()
    if target.suffix == ".dll":
        raise NotImplementedError("stencil bundles need dynamic runtime binding")
    return Path(directory).resolve() / f"stencils_{kind}{target.suffix}"


def _bits(flags):
    return sum(int(flag) << t for t, flag in enumerate(flags))


def _masked(spec, mask):
    active = tuple(bool(mask & (1 << t)) for t in range(len(spec.offsets)))
    return spec._replace(active_terms=() if all(active) else active)


def _runs(spec):
    """Contiguous terms with the same factor presence stay together."""
    start = 0
    previous = None
    for t, channels in enumerate(zip(*spec.factor_channels, strict=True)):
        signature = tuple(c >= 0 for c in channels)
        if previous is not None and signature != previous:
            yield (1 << t) - (1 << start)
            start = t
        previous = signature
    if previous is not None:
        yield (1 << len(spec.offsets)) - (1 << start)


def _bundle_masks(spec):
    """Enumerate exact partials only while cheaper than disjoint runs."""
    full = (1 << len(spec.offsets)) - 1
    supports = tuple(_bits(c >= 0 for c in row) for row in spec.factor_channels)
    rows = set(supports) - {0, full}
    direct = {full, *rows}
    if len(rows) < 2:
        return direct
    # Every mixed partial outside direct is a subset of a pairwise
    # intersection outside direct. Take the first intersection in its
    # construction that leaves direct. Only those terms need split forms.
    required = 0
    for left, right in itertools.combinations(rows, 2):
        meet = left & right
        if meet not in direct:
            required |= meet
    if not required:
        return direct
    split = direct | {run for run in _runs(spec) if run & required}

    def cost(mask):
        # Three base slots and the factor transposes valid on every term.
        return 3 + sum(mask & row == mask for row in supports)

    budget = sum(cost(mask) for mask in split)
    exact = {full}
    spent = cost(full)
    for row in rows:
        for mask in tuple(exact):
            meet = row & mask
            if meet and meet not in exact:
                spent += cost(meet)
                if spent > budget:
                    return split
                exact.add(meet)
    return exact


def _text(spec, missing):
    """The form of a stencil, or of several in one launch (``_stencil_walk.Walk``)."""
    return _form(spec, missing) if isinstance(spec, _Spec) else spec.form()


def _bundle_forms(specs, limit):
    forms = set()
    walks = {s for s in specs if not isinstance(s, _Spec)}
    # Where its transpose cannot share a launch, a walk goes back a step at a time.
    specs = specs - walks | {spec for walk in walks for spec, _ in walk.steps}

    def add(spec, slot):
        forms.add((_text(spec, slot), False))
        if limit is not None and len(forms) > limit:
            raise ValueError(f"stencil bundle exceeds max_forms={limit}")

    for walk in walks:
        for one in (walk, walk.transposed()):
            if one is not None:
                add(one, None)
    # Traced derivative calls are already covered by the original sum.
    for base in {s._replace(response=None, active_terms=()) for s in specs}:
        for mask in _bundle_masks(base):
            variant = _masked(base, mask)
            for slot in range(3 + len(base.factor_offsets)):
                # A transpose in an omitted factor already belongs to a
                # smaller intersection, or is zero.
                if _partial(variant, slot) is variant:
                    add(variant, slot)
    for spec in specs:
        if isinstance(spec.response, Pointwise):
            for response in spec.response.variants():
                add(spec._replace(response=response), 2)
        elif spec.response is not None:
            responses = {spec.response, "influence"}
            if spec.dtype not in _REAL:
                responses.add("curvature")
            for response in responses:
                add(spec._replace(response=response), 2)
    return sorted(forms)


@contextlib.contextmanager
def build_stencils(directory, *, max_forms=None, kinds=None):
    """Run representative calls and compile a bundle into a new directory.

    Use on the build host with JIT enabled. ``kinds`` names the devices to
    compile for, "cpu" and "cuda", and is by default where the calls ran.
    A bundle for a card needs no card: calls on a processor show its forms.
    Each observed form includes
    all adjoints even if the example only evaluates the forward map.
    Mixed partials may replay as sums of contiguous term groups.
    Set max_forms to reject an oversized library before creating its
    directory. This limit excludes JIT calls during example evaluation.
    """
    if _bundle.get() is not None:
        raise RuntimeError("cannot nest stencil bundles")
    if max_forms is not None:
        limit = operator.index(max_forms)
        if isinstance(max_forms, bool) or limit < 1:
            raise ValueError("max_forms must be a positive integer")
        max_forms = limit
    if kinds is not None:
        kinds = (kinds,) if isinstance(kinds, str) else tuple(dict.fromkeys(kinds))
        if not kinds or any(kind not in _KINDS for kind in kinds):
            raise ValueError('kinds are "cpu" and "cuda"')
    path = _path(directory)
    specs = set()
    token = _bundle.set(specs)
    try:
        yield
    finally:
        _bundle.reset(token)
    if not specs:
        raise ValueError("no stencils observed")
    if kinds is not None and "cuda" in kinds:
        for spec in specs:
            for one in (
                [spec] if isinstance(spec, _Spec) else [s for s, _ in spec.steps]
            ):
                _written_out(one.response)
    # A form is the same text on every device.
    forms = {
        kind: _bundle_forms(
            {s for s in specs if kinds is not None or s.kind == kind}, max_forms
        )
        for kind in kinds or sorted({s.kind for s in specs})
    }
    path.parent.mkdir(parents=True, exist_ok=False)
    for kind, made in forms.items():
        levels = (_runtime.cpu_level(),) if kind == "cpu" else None
        _compile.build_library(made, kind, _path(directory, kind), levels=levels)


@contextlib.contextmanager
def use_stencils(directory):
    """Load a trusted matching bundle. Enclose backward calls as well.

    No stencil may fall back to JIT or the normal kernel catalog here.
    """
    if _bundle.get() is not None:
        raise RuntimeError("cannot nest stencil bundles")
    paths = {
        "cpu": _compile.leveled(_path(directory), _runtime.cpu_level()),
        "cuda": _path(directory, "cuda"),
    }
    paths = {kind: path for kind, path in paths.items() if path.is_file()}
    if not paths:
        raise FileNotFoundError(f"no stencil bundle for this machine in {directory}")

    @functools.cache
    def library(kind):
        if kind not in paths:
            raise RuntimeError(f"the stencil bundle was not built for {kind}")
        _runtime.runtime(kind)
        return ctypes.CDLL(str(paths[kind]))

    # Keep resolved split plans local to these libraries and their lifetime.
    def lookup(spec, missing):
        return _resolve(library(spec.kind), spec, missing)

    token = _bundle.set(functools.lru_cache(maxsize=256)(lookup))
    try:
        yield
    finally:
        _bundle.reset(token)


def _resolve(library, spec, missing):
    name = _compile.symbol(_text(spec, missing), False)
    fn = getattr(library, name, None)
    if fn is None and isinstance(spec, _Spec) and spec.active_terms:
        # Partial masks are intersections of whole runs. Resolve all
        # symbols before executing. No part may fall through to JIT.
        mask = _bits(spec.active_terms)
        runs = [r for r in _runs(spec) if mask & r]
        if len(runs) > 1 and sum(runs) == mask:
            return tuple(_resolve(library, _masked(spec, r), missing) for r in runs)
    if fn is None:
        raise RuntimeError(f"stencil bundle has no {name} for {spec}")
    fn.restype = None
    return fn


def _kernel(spec, missing):
    bundle = _bundle.get()
    if callable(bundle):
        return bundle(spec, missing)
    text = _text(spec, missing)
    fn = _runtime.kernel(
        text, False, spec.kind, spec.dtype in (torch.float64, torch.complex128)
    )
    if fn is None:
        raise RuntimeError(
            "stencil needs a bundle or MRLANG_JIT=1 and a built compiler"
        )
    if bundle is not None:
        bundle.add(spec)
    return fn


class _Apply(torch.autograd.Function):
    """Fill a missing multilinear slot, optionally transforming the forward sum."""

    @staticmethod
    def forward(spec, x, w, y, *factor):
        missing = (x, w, y, *factor).index(None)
        device = (x if x is not None else y).device
        shape, dtype = (
            (spec.weight_shape, spec.weight_dtype)
            if w is None
            else (spec.output_shape if y is None else spec.shape, spec.dtype)
        )
        if missing >= 3:
            shape = spec.factor_shapes[missing - 3]
        if spec.response is not None:
            dtype = _response_dtype(spec)
        if spec.active_terms and not any(spec.active_terms):
            return torch.zeros(shape, dtype=dtype, device=device)
        fn = _kernel(spec, missing)
        source = x if y is None else y
        fixed = x if w is None else w
        source = source.resolve_conj().resolve_neg().contiguous()
        fixed = fixed.resolve_conj().resolve_neg().contiguous()
        # All to_tensor operations promise distinct buffers (restrict).
        if torch._C._overlaps(source, fixed):
            fixed = fixed.clone()
        args = [source, fixed]
        for z in factor:
            if z is None:
                z = x
            z = z.resolve_conj().resolve_neg().contiguous()
            if any(torch._C._overlaps(z, v) for v in args):
                z = z.clone()
            args.append(z)
        out = torch.empty(shape, dtype=dtype, device=device)
        card = device.type == "cuda"
        with torch.cuda.device(device) if card else contextlib.nullcontext():
            parts = fn if isinstance(fn, tuple) else (fn,)
            call(parts[0], *args, out, kind=spec.kind)
            scratch = torch.empty_like(out) if len(parts) > 1 else None
            for part in parts[1:]:
                call(part, *args, scratch, kind=spec.kind)
                out.add_(scratch)
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.spec, *slots = inputs
        ctx.missing = slots.index(None)
        ctx.save_for_backward(*slots)
        ctx.save_for_forward(*slots)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return (None,) * len(ctx.needs_input_grad)
        spec = ctx.spec
        slots = list(ctx.saved_tensors)
        if spec.response is not None:
            grad = _response_action(spec, slots, grad, transpose=True)
            spec = spec._replace(response=None)
        slots[ctx.missing] = grad
        result = [None] * len(ctx.needs_input_grad)
        for i, needed in enumerate(ctx.needs_input_grad[1:]):
            if needed:
                args = slots.copy()
                args[i] = None
                result[i + 1] = _Apply.apply(_partial(spec, i), *args)
        return tuple(result)

    @staticmethod
    def jvp(ctx, _, *tangents):
        return _tangent(ctx.spec, ctx.saved_tensors, tangents)

    @staticmethod
    def vmap(info, in_dims, spec, *slots):
        # A mapped axis indexes independent calls, never stencil neighbours.
        # Re-enter the same multilinear rule so outer transforms see each call.
        if not info.batch_size:
            raise ValueError("stencil needs a nonempty mapped batch")
        results = []
        for i in range(info.batch_size):
            args = [
                value if axis is None else value.select(axis, i)
                for value, axis in zip(slots, in_dims[1:], strict=True)
            ]
            results.append(_Apply.apply(spec, *args))
        return torch.stack(results), 0
