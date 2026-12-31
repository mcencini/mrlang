"""Internal CPU frontend for the compiler's fixed-grid finite offsets."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import operator
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

import torch
import torch.autograd.forward_ad as fw

from . import _compile, _runtime
from ._call import call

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


def _offset(d):
    if isinstance(d, bool):
        raise TypeError("an offset must be an integer")
    d = operator.index(d)
    if not -(2**63) <= d < 2**63:
        raise ValueError("offset outside signed 64-bit range")
    return d


def stencil(
    field: torch.Tensor,
    weights: torch.Tensor,
    offsets: Sequence[Sequence[int]],
    periodic: Sequence[bool],
    *,
    clamp: Sequence[bool] | None = None,
    channels: tuple[int, int] | None = None,
    routes: Sequence[tuple[int, int, int]] | None = None,
    adjoint: bool = False,
) -> torch.Tensor:
    """Sum weights[t,p] * field[p + offsets[t]], or apply the field adjoint.

    Nonperiodic axes use zero exterior unless their clamp flag is true.
    Give one weight per term, or one per term and output point.
    For leading channel axes give channels=(inputs, outputs) and one
    (output, input, weight slot) route per offset. Slots may repeat and
    weights have shape (slots,) or (slots, *spatial). The adjoint uses
    the same forward routes and channel counts.
    Uses a prebuilt CPU bundle or the CPU compiler with MRLANG_JIT=1.
    Both arguments support PyTorch derivatives.
    """
    for x in (field, weights):
        if x.device.type != "cpu" or x.layout != torch.strided:
            raise ValueError("stencil needs strided CPU tensors")
    if not field.ndim or not field.numel():
        raise ValueError("stencil needs a nonempty grid")
    if field.dtype not in _ELEMENT or weights.dtype not in (
        field.dtype,
        _REAL.get(field.dtype, field.dtype),
    ):
        raise TypeError("use real or complex f32/f64 and matching or real weights")
    shifts = tuple(tuple(_offset(d) for d in row) for row in offsets)
    shape = output_shape = spatial = tuple(field.shape)
    mapping = ()
    nslots = len(shifts)
    if channels is not None or routes is not None:
        if channels is None or routes is None or len(channels) != 2:
            raise ValueError("supply (inputs, outputs) and channel routes together")
        inputs, outputs = map(_offset, channels)
        if min(inputs, outputs) <= 0 or field.ndim < 2:
            raise ValueError("need positive channel counts and a spatial grid")
        spatial = tuple(field.shape[1:])
        shape, output_shape = (inputs, *spatial), (outputs, *spatial)
        if field.shape != (output_shape if adjoint else shape):
            raise ValueError("field channel count does not match the stencil")
        mapping = tuple(tuple(_offset(i) for i in row) for row in routes)
        if len(mapping) != len(shifts) or any(len(row) != 3 for row in mapping):
            raise ValueError("give one (output, input, slot) route per offset")
        nslots = weights.shape[0] if weights.ndim else 0
        for o, i, s in mapping:
            if not (0 <= o < outputs and 0 <= i < inputs and 0 <= s < nslots):
                raise ValueError("channel or slot outside its declared extent")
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
    if weights.shape not in ((nslots,), (nslots, *spatial)):
        raise ValueError("weights must have shape (slots,) or (slots, *spatial)")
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
    )
    slots = (None, weights, field) if adjoint else (field, weights, None)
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


def _tangent(spec, slots, tangents):
    result = None
    for i, d in enumerate(tangents):
        if d is not None:
            args = list(slots)
            args[i] = d
            term = _Apply.apply(spec, *args)
            result = term if result is None else result + term
    return result


def _type(shape, dtype):
    return "tensor<" + "".join(f"{n}x" for n in shape) + _ELEMENT[dtype] + ">"


@functools.lru_cache(maxsize=256)
def _form(spec, missing):
    field = _type(spec.shape, spec.dtype)
    grid = _type(spec.output_shape, spec.dtype)
    weights = _type(spec.weight_shape, spec.weight_dtype)
    domain, fixed = (weights, field) if missing == 1 else (field, weights)
    by = "by_weights, " if missing == 1 else ""
    shifts = ", ".join(str(d) for row in spec.offsets for d in row)
    flags = ", ".join(str(p).lower() for p in spec.periodic)
    clamp = ""
    if any(spec.clamp):
        edges = ", ".join(str(p).lower() for p in spec.clamp)
        clamp = f", clamp = array<i1: {edges}>"
    routes = ""
    if spec.routes:
        entries = ", ".join(str(i) for route in spec.routes for i in route)
        routes = f", routes = array<i64: {entries}>"
    op = f"!mri.linop<{domain} -> {grid}>"
    before, after = (domain, grid) if missing == 2 else (grid, domain)
    tin, given, out = (t.replace("tensor", "memref") for t in (before, fixed, after))
    lines = [
        f"func.func @mrlang_kernel(%a: {tin}, %b: {given}, %out: {out}) {{",
        f"  %x = bufferization.to_tensor %a restrict : {tin}",
        f"  %v = bufferization.to_tensor %b restrict : {given}",
        f"  %s = mri.stencil %v {{{by}offsets = array<i64: {shifts}>, "
        f"periodic = array<i1: {flags}>{clamp}{routes}}} : {fixed} as {op}",
    ]
    name = "%s"
    if missing != 2:
        lines.append(f"  %h = mri.adjoint %s : {op}")
        name = "%h"
    lines += [
        f"  %y = mri.apply {name}, %x : !mri.linop<{before} -> {after}>, {before}",
        "  bufferization.materialize_in_destination %y in restrict writable "
        f"%out : ({after}, {out}) -> ()",
        "  return",
        "}",
        "",
    ]
    return "\n".join(lines)


# Restrict the override to stencil calls in the current execution context.
_bundle: ContextVar[ctypes.CDLL | set[_Spec] | None] = ContextVar(
    "stencil_bundle", default=None
)


def _path(directory):
    target = _compile.host_target()
    if target.suffix == ".dll":
        raise NotImplementedError("stencil bundles need dynamic runtime binding")
    return Path(directory).resolve() / f"stencils_cpu{target.suffix}"


@contextlib.contextmanager
def build_stencils(directory):
    """Run representative CPU calls and compile a bundle into a new directory.

    Use on the build host with JIT enabled. Each observed form includes
    both adjoints even if the example only evaluates the forward map.
    """
    if _bundle.get() is not None:
        raise RuntimeError("cannot nest stencil bundles")
    path = _path(directory)
    specs = set()
    token = _bundle.set(specs)
    try:
        yield
    finally:
        _bundle.reset(token)
    if not specs:
        raise ValueError("no CPU stencils observed")
    forms = sorted((_form(spec, slot), False) for spec in specs for slot in range(3))
    path.parent.mkdir(parents=True, exist_ok=False)
    _compile.build_library(forms, "cpu", path, levels=(_runtime.cpu_level(),))


@contextlib.contextmanager
def use_stencils(directory):
    """Load a trusted matching CPU bundle. Enclose backward calls as well.

    No stencil may fall back to JIT or the normal kernel catalog here.
    """
    if _bundle.get() is not None:
        raise RuntimeError("cannot nest stencil bundles")
    path = _compile.leveled(_path(directory), _runtime.cpu_level())
    _runtime.runtime("cpu")
    token = _bundle.set(ctypes.CDLL(str(path)))
    try:
        yield
    finally:
        _bundle.reset(token)


def _kernel(spec, missing):
    text = _form(spec, missing)
    bundle = _bundle.get()
    if isinstance(bundle, ctypes.CDLL):
        name = _compile.symbol(text, False)
        fn = getattr(bundle, name, None)
        if fn is None:
            raise RuntimeError(f"stencil bundle has no {name} for {spec}")
        fn.restype = None
        return fn
    fn = _runtime.kernel(
        text, False, "cpu", spec.dtype in (torch.float64, torch.complex128)
    )
    if fn is None:
        raise RuntimeError(
            "stencil needs a bundle or MRLANG_JIT=1 and a built compiler"
        )
    if bundle is not None:
        bundle.add(spec)
    return fn


class _Apply(torch.autograd.Function):
    """Fill the missing slot of Re <y, A(w)x>. Its three partial gradients
    are the field adjoint, coefficient adjoint and forward map respectively.
    """

    @staticmethod
    def forward(spec, x, w, y):
        missing = (x, w, y).index(None)
        fn = _kernel(spec, missing)
        source = x if y is None else y
        fixed = x if w is None else w
        source = source.resolve_conj().resolve_neg().contiguous()
        fixed = fixed.resolve_conj().resolve_neg().contiguous()
        # The two to_tensor operations promise distinct buffers (restrict).
        if torch._C._overlaps(source, fixed):
            fixed = fixed.clone()
        shape, dtype = (
            (spec.weight_shape, spec.weight_dtype)
            if w is None
            else (spec.output_shape if y is None else spec.shape, spec.dtype)
        )
        out = torch.empty(shape, dtype=dtype, device="cpu")
        call(fn, source, fixed, out, kind="cpu")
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
            return (None,) * 4
        slots = list(ctx.saved_tensors)
        slots[ctx.missing] = grad
        result = [None] * 4
        for i, needed in enumerate(ctx.needs_input_grad[1:]):
            if needed:
                args = slots.copy()
                args[i] = None
                result[i + 1] = _Apply.apply(ctx.spec, *args)
        return tuple(result)

    @staticmethod
    def jvp(ctx, _, dx, dw, dy):
        return _tangent(ctx.spec, ctx.saved_tensors, (dx, dw, dy))

    @staticmethod
    def vmap(info, in_dims, spec, *slots):
        # A mapped axis indexes independent calls, never stencil neighbours.
        # Re-enter the same three-slot rule so outer transforms see each call.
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
