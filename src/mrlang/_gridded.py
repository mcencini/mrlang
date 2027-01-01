"""Non-uniform transforms of a volume as the compiler sees them: everything around the
spreading of the samples is factors it knows, and one kernel of its own
(``mri.grid``, compiler/lib/Dialect/MRI/EmitLines.cpp, ``emitGridded``)."""

from __future__ import annotations

import copy
import ctypes
import math
from collections.abc import Sequence

import torch

from ._linop import (
    FFT,
    Coils,
    Emitter,
    LinearOperator,
    Multiply,
    Pad,
    _Adjoint,
    _product,
    _simplest,
    _tensor_type,
    adjoint_pair,
    as_given,
    same,
)


class Samples(ctypes.Structure):
    """``MrlangSamples`` (runtime/cuda/lines/samples.h)."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("self", "gather", "spread")),
        ("count", ctypes.c_int64),
        ("size", ctypes.c_int64 * 3),
        *((n, ctypes.c_void_p) for n in ("touched", "grid", "between")),
    ]


class Grid(LinearOperator):
    """Samples read off a fine grid, ``(coils, z, y, x)`` to ``(coils, count)``, each
    times its weight; with ``rows``, ``(coefficients, parts)``, the sum over
    ``(coils, coefficients, z, y, x)``, each times its row, which has a value for
    ``count / parts`` consecutive samples.  Where the samples lie is said when a kernel
    runs, not here."""

    def __init__(
        self,
        ishape: Sequence[int],
        count: int,
        weights: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        self.ishape, self.oshape = tuple(ishape), (ishape[0], count)
        if len(self.ishape) != 4 + (rows is not None):
            raise ValueError(f"a fine grid of three axes, not {self.ishape}")
        if weights.shape != (count,):
            raise ValueError(f"{tuple(weights.shape)} weights of {count} samples")
        if rows is not None and (
            rows.dim() != 2 or rows.shape[0] != self.ishape[1] or count % rows.shape[1]
        ):
            raise ValueError(f"rows of {tuple(rows.shape)} for {self.ishape}, {count}")
        self.weights, self.rows = weights, rows

    def _emit(self, e: Emitter) -> str:
        w = _tensor_type(1)
        text, types = f"mri.grid {e.weight(self.weights, w)}", w
        if self.rows is not None:
            r = _tensor_type(2)
            text += f" rows {e.weight(self.rows, r)}"
            types += f", {r}"
        return e.emit(f"{text} : {types} to {self.type}")


class _Along(Multiply):
    """Real weights along one axis, broadcast by the kernel over those after it."""

    def __init__(self, line: torch.Tensor, shape: Sequence[int], axis: int) -> None:
        after = len(shape) - 1 - axis
        self._shared = tuple(range(1, after + 1))
        super().__init__(line.reshape(-1, *(1,) * after), shape)


def transform(
    lead: Sequence[int],
    spatial: Sequence[int],
    fine: Sequence[int],
    correction: Sequence[torch.Tensor],
    count: int,
    weights: torch.Tensor | None = None,
    rows: torch.Tensor | None = None,
) -> list[LinearOperator]:
    """The factors of the transform of the images ``(*lead, *spatial)``, the last to be
    applied first: divided by the kernel's (``correction``, an axis each, with all
    scaling), zero-filled to ``fine``, transformed and read at the samples."""
    small, big = (*lead, *spatial), (*lead, *fine)
    axes = tuple(range(len(lead), len(big)))
    if weights is None:  # one number for all of them stands for one
        one = torch.ones(1, dtype=torch.complex64, device=correction[0].device)
        weights = one.expand(count)
    lines = zip(correction, axes, strict=True)
    return [
        Grid(big, count, weights, rows),
        FFT(big, axes=axes, centred=False),
        Pad(small, big, wraps=True),
        *(_Along(line, small, axis) for line, axis in lines),
    ]


def product(factors: Sequence[LinearOperator]) -> LinearOperator:
    """As it is: no rule but the kernel's own (``emitGridded``) looks at it."""

    def dynamic(f):
        # The grid pass chooses coil and coefficient offsets from the
        # memref extents and strides. Describe a shared coefficient as
        # dynamic there too, keeping the original compact allocation and
        # the static singleton type used by other passes untouched.
        op = f.op if isinstance(f, _Adjoint) else f
        if type(op) is Coils and len(op.oshape) == 5 and op._ones == (1,):
            bank = copy.copy(op)
            bank._ones = ()
            return bank.H if isinstance(f, _Adjoint) else bank
        return f

    return _simplest([dynamic(f) for f in factors], simple=True)


def correction(
    kernel: Sequence[torch.Tensor],
    spatial: Sequence[int],
    fine: Sequence[int],
    scale: float = 1.0,
) -> list[torch.Tensor]:
    """What an image is multiplied with along every axis, from the kernel's transform at
    0, 1, ... steps from the middle: the transform of the fine grid is a unitary one,
    ``scale`` is that of one without a factor."""
    lines = []
    for values, n, wide in zip(kernel, spatial, fine, strict=True):
        away = (torch.arange(n, device=values.device) - n // 2).abs()
        lines.append((math.sqrt(wide) / values[away]).to(torch.float32))
    lines[0] = lines[0] * scale
    return lines


class Gridded(LinearOperator):
    """A non-uniform transform of a volume with the weights at its image, its adjoint,
    or the two one after the other, in one kernel of the compiler's: one coil and one
    coefficient in the fine grid at a time, and between the two one coil's samples."""

    _native = True
    _into = True  # writes where it is told to
    _adds = True  # or adds to what is there

    def __init__(self, nufft, parts: list[LinearOperator], both: bool) -> None:
        """``parts``: what it is the product of, in order of application, ``nufft`` one
        of them (with ``both`` the first of the two)."""
        self.nufft, self.parts, self.both = nufft, parts, both
        self.ishape, self.oshape = parts[0].ishape, parts[-1].oshape
        self.kernel = None

    @property
    def _label(self) -> str:
        held = ", the samples of one coil between" if self.both else ""
        return f"one kernel around the spreading of the samples{held}"

    def _name(self) -> str:
        return " @ ".join(p._name() for p in reversed(self.parts))

    def _reversed(self) -> LinearOperator:
        parts = [p.H for p in reversed(self.parts)]
        first = next(p for p in parts if isinstance(p, type(self.nufft)))
        return Gridded(first, parts, self.both)

    def _whole(self) -> LinearOperator:
        """The product that the kernel computes."""
        n = self.nufft
        fine, kernel = n._points.grid()
        scale = n._scale if n.weights is None else 1.0
        lines = correction(kernel, n.spatial, fine, scale)
        weights = rows = None
        if n.weights is not None:
            weights = torch.broadcast_to(n.weights, n.samples).reshape(-1)
        if n.basis is not None:
            rows = n.basis.detach().reshape(n.basis.shape[0], -1)
            rows = rows.to(torch.complex64).resolve_conj().contiguous()
        lead = (*(n.batch or (1,)), *(() if rows is None else rows.shape[:1]))
        core = transform(lead, n.spatial, fine, lines, n._points.count, weights, rows)
        whole: list[LinearOperator] = []
        for p in self.parts:
            if not isinstance(p, type(n)):
                whole.append(p)
            elif p.adjoint:
                whole += [f.H for f in core]
            else:
                whole += reversed(core)
        return product(whole[::-1])

    def _apply_native(self, x: torch.Tensor, into=None, add=False) -> torch.Tensor:
        """``add``: to what ``into`` holds, which must then be fit to take it."""
        n = self.nufft
        if x.device != n.traj.device:
            raise ValueError(
                f"the input is on {x.device}, the trajectory of {n!r} "
                f"on {n.traj.device}"
            )
        fits = into is not None and into.device == x.device
        if fits and into.dtype == torch.complex64 and into.is_contiguous():
            out = into.view(self.oshape)
        elif add:
            raise ValueError("coils can only be added to complex64 without gaps")
        else:
            out = torch.empty(self.oshape, dtype=torch.complex64, device=x.device)
        n._take_turn()
        if self.kernel is None:
            self.kernel = _Kernel(self._whole(), n.traj.device)
        self.kernel(n._points, x.resolve_conj().contiguous(), out, add, self.both)
        return out


class _Kernel:
    """The kernel of a product, and its arguments but for the arrays of a call."""

    def __init__(self, op: LinearOperator, device: torch.device) -> None:
        from ._apply import Step
        from ._linop import form
        from ._runtime import gridded_kernel

        weights = form(op, device=device)[1]
        held: list = []
        words, self.at = Step(op, None, weights).words(device, held)
        self.op, self.run, self.words = op, gridded_kernel(op), list(words)
        self.kept = weights, held

    def __call__(self, points, x, out, add=False, both=False) -> None:
        import contextlib

        from ._runtime import adding

        # Another caller can bind this same kernel while we prepare the grid.
        words, at = self.words.copy(), self.at
        words[0] = words[1] = x.data_ptr()
        words[at] = words[at + 1] = out.data_ptr()
        with torch.cuda.device(x.device):
            told = points.between(both)
            with adding(x.device) if add else contextlib.nullcontext():
                if told is None or not self.run or not self.run(told[0], *words):
                    raise RuntimeError(f"no card kernel took {self.op!r}")


def once(
    points,
    adjoint,
    coils,
    image,
    samples,
    maps=None,
    weights=None,
    scale=1.0,
    add=False,
    kept: dict | None = None,
) -> None:
    """The transforms of the first images, one a coil of ``samples``, or with ``maps``
    of one image times each, or their adjoint: a derivative's, with its own arrays.
    ``kept``: where the kernel stays for the next call, which has other images and
    samples only.  Made anew it took 1.2 ms a coil on an A40, as the correction went
    over to the card each time and waited for what ran there."""
    x, out = (samples, image) if adjoint else (image, samples)
    if kept and kept["coils"] == coils:
        return kept["kernel"](points, x, out, add)
    spatial, count = points.given[1], points.count
    fine, kernel = points.grid()
    lines = correction(kernel, spatial, fine, scale)
    if weights is not None:
        weights = weights.resolve_conj().reshape(-1)
    whole = transform((coils,), spatial, fine, lines, count, weights)
    if maps is not None:
        whole.append(Coils(maps, spatial))
    if adjoint:
        whole = [f.H for f in reversed(whole)]
    run = _Kernel(product(whole), points.device)
    if kept is not None:
        kept.update(coils=coils, kernel=run)
    run(points, x, out, add)


def joined(order: list[LinearOperator], device: torch.device) -> list[LinearOperator]:
    """``order``, factors in order of application, with every transform of a volume, its
    adjoint behind it if there is one, and the weights around them as one step."""
    from ._nufft import NUFFT

    if device.type != "cuda":
        return order
    out: list[LinearOperator] = []
    rest = list(order)
    while rest:
        f = rest.pop(0)
        if type(f) is not NUFFT or len(f.batch) > 1 or f._points.grid() is None:
            out.append(f)
            continue
        after: list[LinearOperator] = []
        two = rest[0] if rest and not f.adjoint else None
        both = type(two) is NUFFT and (adjoint_pair(two, f) or same(two.H, f))
        if both:
            rest.pop(0)
        before = []
        if not f.adjoint:
            before = _around(out[::-1])[::-1]
        if f.adjoint or both:
            after = _around(rest)
        found = _longest(f, before, [two] if both else [], after)
        if found is None and both:  # the one, and then the other
            both, after, rest = False, [], [two, *rest]
            found = _longest(f, before, [], [])
        if found is None:
            out.append(f)
            continue
        step, taken_before, taken_after = found
        del out[len(out) - taken_before :], rest[:taken_after]
        out.append(step)
    return out


def _around(order: list[LinearOperator]) -> list[LinearOperator]:
    """The multiplications ``order`` begins with."""
    from ._coils import Made

    run = []
    for f in order:
        if not isinstance(f.op if isinstance(f, _Adjoint) else f, Multiply | Made):
            break
        run.append(f)
    return run


def whole(op: LinearOperator, device: torch.device) -> LinearOperator | None:
    """What runs on a card in place of ``op`` where ``Gridded`` holds one image of one
    coil, whatever the number of coils: ``op`` itself without slabs of coils, and maps
    that are kept as k-space kernels made inside its passes
    (runtime/cuda/lines/half_made.cuh), so that no coil's map is ever written.  None
    where that is not possible, or a part of it is not on the card."""
    from ._coils import CoilKernels, Made
    from ._linop import Diagonal
    from ._nufft import NUFFT

    given = [f.op if isinstance(f, _Adjoint) else f for f in op._factors()]
    if device.type != "cuda" or NUFFT not in map(type, given):
        return None
    # emitGridded and pointwiseOrMade (EmitLines.cpp), Grid, and half_made.cuh
    # take a volume. Decline an unsupported map geometry before transferring
    # or synthesizing anything: the native/slab path can use 2-D coil kernels.
    if any(type(f) is CoilKernels and len(f.spatial) != 3 for f in given):
        return None
    factors, made_of = [], []
    for f, C in zip(op._factors(), given, strict=True):
        if type(C) is not CoilKernels:
            factors.append(f)
            continue
        # There and back one operand, as in the kernels.
        here = next((made for of, made in made_of if same(of, C)), None)
        if here is None:
            on = C.on(device)
            here = [Made(on)]
            if here[0].thin:
                return None
            if on.scale is not None:
                here.append(Diagonal(on.scale, C.ishape))
            made_of.append((C, here))
        factors += [g.H for g in here[::-1]] if isinstance(f, _Adjoint) else here
    steps = joined(factors[::-1], device)
    if made_of:
        if any(isinstance(s.op if isinstance(s, _Adjoint) else s, Made) for s in steps):
            return None
    elif len(steps) > 1 or type(steps[0]) is not Gridded:
        return None
    elif any(as_given(f).device != device for f in given if isinstance(f, Multiply)):
        return None
    made = _product(factors)
    made._whole = True
    return made


def _longest(f, before, two, after):
    """The step with the most multiplications that there is a kernel for."""
    from ._runtime import gridded_kernel

    for i in range(len(before) + 1):
        for j in range(len(after), -1, -1):
            parts = [*before[i:], f, *two, *after[:j]]
            step = Gridded(f, parts, bool(two))
            if (f.batch or len(parts) == 1 + len(two)) and gridded_kernel(
                step._whole()
            ):
                return step, len(before) - i, j
    return None


__all__ = ["Grid", "Gridded", "Samples", "correction", "joined", "product", "transform"]
