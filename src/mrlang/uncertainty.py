"""How uncertain the images and maps of a whole program are, from the noise in its data.

    from mrlang import uncertainty

    def program(y):                                    # any program, solvers included
        images = mr.cg(A.N, A.H(y), lam=1e-3)
        fit, amplitude = mr.varpro(model, images, start)
        return fit[..., 0], fit[..., 1]                # T1 and T2

    y = uncertainty.Noisy(y, std=0.02, coils=psi)      # per real and imaginary part
    found = uncertainty.covariance(program, y, joint=True)
    found.std(0), found.correlation(0, 1)              # maps

The program is any function of the data in PyTorch and mrlang.  With ``J`` its
derivative at the data given, and ``C`` the covariance of the noise, the maps are
entries of ``J C J^T``: exact where the program is linear, else right for noise so small
that the program is nearly linear over it, which ``Covariance.linearity`` measures.
``replicas`` runs the whole program again for every draw instead, whatever it does.

Data that the program uses twice, for coil maps and for the image say, are one source,
and what both make of the same noise is counted together.  What the program does not get
as an argument is taken to be known exactly.

This interface is not settled yet.  docs/design/uncertainty.md has the definitions, what
is supported, and what is proved about it.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import itertools
import math
import operator
import warnings
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from . import _drawn, _stream
from ._autograd import transposing
from ._call import extension
from ._carried import within
from ._drawn import Drawn, entries_at_once, in_parts
from ._real import norm
from ._runtime import card_hint, moments_library
from ._stream import within_budget

__all__ = ["Covariance", "Noisy", "covariance", "replicas"]

OUTPUTS = 32  # as in runtime/moments.h
PRODUCTS, CENTRED, MERGE = range(3)  # Way, in the same place
SMALLER = 1 / 8  # than the noise: the step that tells a derivative from a bend
#: `Covariance.linearity` up to which nothing more is looked at, and what is left of it
#: with the smaller step from which on the derivative counts as another program's.
NEAR, WRONG = 0.05, 0.1
ROUNDING = 1e-5  # of an output: less is no change of one that has no derivative
DRAWS = 1 << 44  # of a source: runtime/moments.h has 20 bits of the counter for places
REPLICAS = 1 << 32  # added to a source's number, so that replicas are other draws


def _counter(value: int, name: str, limit: int = 1 << 64) -> int:
    """Check before a conversion to the native unsigned counter can wrap."""
    value = operator.index(value)
    if not 0 <= value < limit:
        raise ValueError(f"{name}: from 0 to {limit - 1}")
    return value


class _Draw(ctypes.Structure):
    """Mirrors ``Draw`` in runtime/moments.h."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("out", "scale", "factor")),
        *((n, ctypes.c_int64) for n in ("outer", "inner")),
        ("step", ctypes.c_int64 * 3),
        ("from", ctypes.c_int64),
        *((n, ctypes.c_uint64) for n in ("seed", "source", "number")),
        ("by", ctypes.c_float),
        *((n, ctypes.c_int32) for n in ("C", "parts", "first", "channels")),
    ]


class _Sums(ctypes.Structure):
    """Mirrors ``Sums`` in runtime/moments.h."""

    _fields_ = [
        ("v", ctypes.c_void_p * OUTPUTS),
        ("step", ctypes.c_int64 * OUTPUTS),
        *((n, ctypes.c_void_p) for n in ("mean", "sum", "other", "pairs")),
        ("voxels", ctypes.c_int64),
        *((n, ctypes.c_double) for n in ("before", "more")),
        *((n, ctypes.c_int32) for n in ("outputs", "count")),
    ]


class _Group(ctypes.Structure):
    """Mirrors Group in runtime/moments.h. Strides are in real elements."""

    _fields_ = [("sums", _Sums), ("stride", ctypes.c_int64 * OUTPUTS)]


def _launch(entry: str, device: torch.device, problem, how: int) -> None:
    lib = moments_library(device.type)
    if lib is None:
        hint = card_hint(device.type)
        raise NotImplementedError(f"no covariances on {device.type}{hint}")
    run = getattr(lib, f"mrlang_{device.type}_{entry}")
    given = ctypes.byref(problem), how
    if device.type == "cpu":
        failed = run(*given, torch.get_num_threads())
    else:
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            # A native launch receives raw pointers. The caller establishes
            # producer ordering, and the allocator must also know the stream
            # using each borrowed allocation before the last owner goes away.
            for tensor in problem.owners:
                if tensor is not None:
                    tensor.record_stream(stream)
            failed = run(*given, stream.cuda_stream)
    if failed:
        raise RuntimeError(f"covariances: {entry} did not start on {device}")


class Noisy:
    """Data with the noise that they have: normal, of mean zero, independent from place
    to place, and among the entries of ``axis`` as ``coils`` says.

    Parameters
    ----------
    data : tensor, float32 or complex64
    std : float or tensor
        The standard deviation of ONE real number: of the real part, and of the
        imaginary part.  For complex noise ``n`` that is ``sqrt(E|n|^2 / 2)``.  A tensor
        broadcasts to the data.  Weights for the sampling density are no standard
        deviations.
    coils : ``(C, C)``, optional
        The covariance of the entries along ``axis``, again per real number:
        ``E[n n^H] / 2`` for complex noise.  ``std`` multiplies it.
    axis : int
        The one of the coils.
    """

    def __init__(
        self,
        data: torch.Tensor,
        std: float | torch.Tensor = 1.0,
        coils: torch.Tensor | None = None,
        axis: int = 0,
    ) -> None:
        if data.dtype not in (torch.float32, torch.complex64):
            raise TypeError(f"noise in {data.dtype}: only in float32 and complex64")
        self.data = data.detach().resolve_conj().resolve_neg().contiguous()
        shape, self._factor, axis = tuple(data.shape), None, axis % max(data.dim(), 1)
        self.axis = axis
        if coils is None:
            # No channels to mix: all axes are alike.
            self._lay = 1, 1, data.numel()
        else:
            self._lay = (
                math.prod(shape[:axis]),
                shape[axis],
                math.prod(shape[axis + 1 :]),
            )
            self._factor = _factor(coils, shape[axis], data)
        self._scale, self._step, self._by = None, (0, 0, 0), 1.0
        std = (
            std.detach()
            if isinstance(std, torch.Tensor)
            else torch.tensor(float(std), dtype=torch.float64)
        )
        if std.is_complex() or not bool(((std >= 0) & std.isfinite()).all()):
            raise ValueError("std: real numbers, none below zero")
        if std.dtype != torch.float32:
            std = std.to(torch.float32)
            if not bool(std.isfinite().all()):
                raise ValueError("std: must be finite in float32")
        if std.numel() == 1:
            self._by = float(std)
            return
        # The native draw reads physical storage, not PyTorch's lazy sign bit.
        s = std.to(data.device, torch.float32).resolve_neg()
        s = s.reshape((1,) * (data.dim() - s.dim()) + tuple(s.shape))
        if any(n not in (1, m) for n, m in zip(s.shape, shape, strict=True)):
            raise ValueError(f"std {tuple(std.shape)} does not broadcast to {shape}")
        if coils is not None:
            # As it was given where a step each along the three says it all.
            groups = (0, axis), (axis, axis + 1), (axis + 1, len(shape))
            few = [math.prod(s.shape[a:b]) for a, b in groups]
            if all(n in (1, m) for n, m in zip(few, self._lay, strict=True)):
                steps = few[1] * few[2], few[2], 1
                self._step = tuple(
                    0 if n == 1 else k for n, k in zip(few, steps, strict=True)
                )
                self._scale = s.contiguous()
                return
        self._scale = s.expand(shape).contiguous()
        self._step = self._lay[1] * self._lay[2], self._lay[2], 1

    def _run(
        self, into: torch.Tensor, seed: int, source: int, number: int, back: bool, at=0
    ):
        """``into``: all, or the entries from ``at`` on of the first axis."""
        seed, source = _counter(seed, "seed"), _counter(source, "source")
        number = _counter(number, "number", DRAWS)
        outer, C, inner = self._lay
        first, channels, place = 0, C, 0
        if (
            into.device != self.data.device
            or into.dtype != self.data.dtype
            or not into.is_contiguous()
            or into.is_conj()
            or into.is_neg()
        ):
            raise ValueError("invalid noise buffer")
        at = operator.index(at)
        whole = into.shape == self.data.shape
        if (whole and at != 0) or (
            not whole
            and (
                not into.ndim
                or into.ndim != self.data.ndim
                or into.shape[1:] != self.data.shape[1:]
                or at < 0
                or at + into.shape[0] > self.data.shape[0]
                or (back and self._factor is not None and self.axis == 0)
            )
        ):
            raise ValueError("invalid noise source partition")
        if not whole and self._factor is not None and self.axis == 0:
            first, channels = at, into.shape[0]
        elif not whole and self._factor is not None:
            each = outer // self.data.shape[0]
            outer, place = into.shape[0] * each, at * each * inner
        elif not whole:  # all axes are alike, so the first may be ``outer``
            outer, inner = into.shape[0], inner // self.data.shape[0]
            place = at * inner
        problem = _Draw(outer=outer, inner=inner, C=C, by=self._by)
        problem.out, problem.parts = into.data_ptr(), 1 + into.is_complex()
        problem.seed, problem.source, problem.number = seed, source, number
        problem.first, problem.channels = first, channels
        setattr(problem, "from", place)
        problem.step = self._step
        if not whole and self._factor is None and self._scale is not None:
            problem.step = inner, inner, 1
        if self._scale is not None:
            problem.scale = self._scale.data_ptr()
        if self._factor is not None:
            problem.factor = self._factor.data_ptr()
        if into.is_cuda:
            problem.owners = (into, self._scale, self._factor)
        _launch("draws", into.device, problem, int(back))
        return into

    def _drawn(self, seed, source, number, onto: bool = False, by: float = 1.0):
        """A draw, or the data with ``by`` times it, made where it is read."""

        def draw(first: int, count: int) -> torch.Tensor:
            size = self.data.shape[0] if self.data.dim() else 1
            if first < 0 or count < 0 or first + count > size:
                raise ValueError("invalid noise source partition")
            shape = (count, *self.data.shape[1:]) if self.data.dim() else ()
            into = self.data.new_empty(shape)
            return self._run(into, seed, source, number, False, first)

        return Drawn(self.data, draw, self.data if onto else None, by)

    def draw(
        self, seed: int, source: int, number: int, into: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Draw ``number`` of the noise alone.  The same three numbers give the same
        noise, on every device.  An optional ``into`` must be a contiguous tensor
        of the same shape, dtype and device as the data, without unresolved
        conjugate or negative views. It must not require gradients: use a
        detached destination to reuse storage. It must not overlap the stored
        noise scale or covariance factor. Its PyTorch mutation counter is
        notified before the native write. Seed and source are unsigned 64-bit
        integers. The draw number has 44 bits.

        For a different additive law, override this method in a subclass for
        use with ``replicas``. Fill and return ``into`` with the whole noise
        tensor, including its scale and all channel dependencies. The same
        (seed, source, number) must always give the same draw. Do not retain
        the destination or mutate the source. See ``replicas``."""
        if into is None:
            into = torch.empty_like(self.data)
        elif (
            into.shape != self.data.shape
            or into.dtype != self.data.dtype
            or into.device != self.data.device
        ):
            raise ValueError("into: same shape, dtype and device as the data")
        elif not into.is_contiguous() or into.is_conj() or into.is_neg():
            raise ValueError(
                "into: contiguous, with conjugate and negative views resolved"
            )
        else:
            if into.requires_grad:
                raise ValueError("into: use a destination without gradients")
            if into.is_inference() and not torch.is_inference_mode_enabled():
                raise ValueError("into: inference tensor outside inference mode")
            # Inference mode hides a normal tensor's existing forward tangent.
            with torch.inference_mode(False):
                if torch.autograd.forward_ad.unpack_dual(into).tangent is not None:
                    raise ValueError("into: detach the forward-mode tangent")
            if into.numel() and (self._scale is not None or self._factor is not None):
                first = into.data_ptr()
                last = first + into.numel() * into.element_size()
                for read in (self._scale, self._factor):
                    if read is None or not read.numel():
                        continue
                    start = read.data_ptr()
                    end = start + read.numel() * read.element_size()
                    if first < end and start < last:
                        raise ValueError(
                            "into: overlaps noise scale or covariance factor"
                        )
            torch.autograd.graph.increment_version(into)
        return self._run(into, seed, source, number, False)

    def _back(self, g: torch.Tensor, at: int = 0) -> torch.Tensor:
        """``L^T g``, so that ``|L^T g|^2`` is the variance of ``<g, noise>``; of the
        entries from ``at`` on, for a part."""
        into = torch.empty_like(g, memory_format=torch.contiguous_format).copy_(g)
        return self._run(into, 0, 0, 0, True, at)

    def _pieces(self) -> list[slice]:
        """The data in a few parts where they are large; one where coils are mixed that
        would fall into two."""
        shape = self.data.shape
        if (self._factor is not None and self.axis == 0) or not in_parts(self.data):
            return [slice(0, shape[0])] if shape else [slice(0, 1)]
        few = entries_at_once(self.data)
        return [slice(a, min(a + few, shape[0])) for a in range(0, shape[0], few)]

    def _locally(self, space: tuple[int, ...]) -> bool:
        """Whether its last axes are ``space``, and no channel is one of them."""
        n = len(space)
        if (
            self.data.dim() < n
            or tuple(self.data.shape[self.data.dim() - n :]) != space
        ):
            return False
        return self._factor is None or self.axis < self.data.dim() - n


def _factor(coils: torch.Tensor, C: int, data: torch.Tensor) -> torch.Tensor:
    """L of ``coils = L L^H`` as pairs."""
    # The common factor reader addresses float pairs by 2*(row*C+col)
    # in signed 32-bit arithmetic. Check before constructing the factor.
    if C < 1 or 2 * C * C > 2**31:
        raise ValueError("coils: factor needs from 1 to 32768 channels")
    psi = torch.as_tensor(coils).detach().to(torch.complex128)
    if tuple(psi.shape) != (C, C):
        raise ValueError(f"coils: ({C}, {C}), not {tuple(psi.shape)}")
    if not data.is_complex() and bool((psi.imag != 0).any()):
        raise ValueError("coils: real, as the data are")
    size = psi.abs().max()
    if not bool((psi - psi.mH).abs().max() <= 1e-5 * size):
        raise ValueError("coils: a covariance is its own conjugate transpose")
    L, failed = torch.linalg.cholesky_ex((psi + psi.mH) / 2)
    if int(failed):
        raise ValueError("coils: a covariance has no eigenvalue at or below zero")
    L = L.to(torch.complex64)
    if not bool(L.isfinite().all()):
        raise ValueError("coils: factor must be finite in complex64")
    return torch.view_as_real(L).contiguous().to(data.device)


@dataclasses.dataclass
class Covariance:
    """Of a program's outputs, voxel by voxel.

    An output is named by its place in what the program returns, followed by the axes
    that are not space, and for complex ones by ``"re"`` or ``"im"``: ``0``, ``(1, 3)``,
    ``(0, "im")``.
    """

    value: tuple[torch.Tensor, ...]  #: What the program made; of replicas, their mean.
    names: list[tuple]  #: Of the outputs, in the order that ``maps`` has them.
    pairs: list[tuple[int, int]]  #: Which two outputs each of ``maps`` is of.
    maps: torch.Tensor  #: ``(pairs, *space)``
    method: str  #: "gradients", "probes" or "replicas"
    draws: int  #: Of noise; 0 for gradients, which need none.
    #: How far the standard deviations are off for the number of draws, relative and as
    #: one standard deviation, of one voxel, where an output is normally distributed.
    #: Probes always are.  Replicas need not be: of a threshold that one draw in a
    #: hundred passes, 100 runs show no noise at all in a third of the cases, and this
    #: says 0.07.
    #: Custom replica laws report nan. It says nothing about linearity.
    error: float
    #: For every output, how far the program is from its derivative over noise of this
    #: size, relative to the noise that it makes; None if it was not measured.
    linearity: list[float] | None = None
    #: The same for noise an eighth of this size, where ``linearity`` is above 0.05.
    #: What a smaller noise does not take away is a derivative of another program.
    derivative: list[float] | None = None

    def _at(self, name) -> int:
        name = name if isinstance(name, tuple) else (name,)
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"no output {name}: there are {self.names}") from None

    def between(self, a, b) -> torch.Tensor:
        """The covariance of two outputs in every voxel."""
        i, j = self._at(a), self._at(b)
        pair = (min(i, j), max(i, j))
        if pair not in self.pairs:
            raise KeyError("covariances of two outputs need joint=True")
        return self.maps[self.pairs.index(pair)]

    def variance(self, name) -> torch.Tensor:
        return self.between(name, name)

    def std(self, name) -> torch.Tensor:
        return self.variance(name).clamp(min=0).sqrt()

    def correlation(self, a, b) -> torch.Tensor:
        """Zero for finite zero noise; NaN for undefined covariance or variance."""
        va, vb, cov = self.variance(a), self.variance(b), self.between(a, b)
        size = va.clamp(min=0).sqrt() * vb.clamp(min=0).sqrt()
        valid = va.isfinite() & vb.isfinite() & cov.isfinite()
        return torch.where(valid, torch.where(size > 0, cov / size, 0), torch.nan)


class _Outputs:
    """The real numbers of a voxel, among the tensors that a program returns."""

    def __init__(self, made: Sequence[torch.Tensor], space: int | None, joint: bool):
        for t in made:
            if t.dtype not in (torch.float32, torch.complex64):
                raise TypeError(f"an output in {t.dtype}: only float32 and complex64")
        space = min(t.dim() for t in made) if space is None else space
        if any(t.dim() < space for t in made):
            raise ValueError(f"space={space}, but an output has fewer axes")
        shapes = {tuple(t.shape[t.dim() - space :]) for t in made}
        if len(shapes) > 1:
            raise ValueError(
                f"outputs of different voxels, {sorted(shapes)}: space= says how many "
                "of the last axes are voxels, 0 for numbers"
            )
        (self.space,) = shapes
        self.voxels = math.prod(self.space)
        self.like = [(t.shape, t.dtype) for t in made]
        self.names, self.places = [], []
        for k, t in enumerate(made):
            lead = tuple(t.shape[: t.dim() - space])
            for at, index in enumerate(itertools.product(*map(range, lead))):
                for part in range(1 + t.is_complex()):
                    self.names.append(
                        (k, *index, *((("re", "im")[part],) if t.is_complex() else ()))
                    )
                    self.places.append((k, at, part))
        n = len(self.names)
        if not n or not self.voxels:
            raise ValueError("the program returns nothing")
        if joint and n > OUTPUTS:
            raise ValueError(f"joint covariances of {n} outputs, more than {OUTPUTS}")
        every = itertools.combinations_with_replacement(range(n), 2)
        self.pairs = list(every) if joint else [(i, i) for i in range(n)]

    def alike(self, made: Sequence[torch.Tensor]) -> Sequence[torch.Tensor]:
        if [(t.shape, t.dtype) for t in made] != self.like:
            raise ValueError("the program returns other shapes for other data")
        return made

    def ones(self, i: int, value, device) -> list[torch.Tensor]:
        """Weights that ask for output i in every voxel, times ``value``."""
        out = [torch.zeros(s, dtype=d, device=device) for s, d in self.like]
        self.view(out, i)[...] = value
        return out

    def view(self, made: Sequence[torch.Tensor], i: int) -> torch.Tensor:
        """Output i of all voxels, as real numbers."""
        k, at, part = self.places[i]
        t = made[k].reshape(-1, self.voxels)[at]
        return (t.real if part == 0 else t.imag) if t.is_complex() else t


class _Moments:
    """Sums over draws, one ordered update per draw."""

    def __init__(self, outputs: _Outputs, device: torch.device, centred: bool) -> None:
        self.outputs, self.count = outputs, 0
        single = {"dtype": torch.float32, "device": device}  # as in `_Sums`
        self.sum = torch.zeros(len(outputs.pairs), outputs.voxels, **single)
        self.mean = None
        if centred:
            self.mean = torch.zeros(len(outputs.names), outputs.voxels, **single)
        # Only variances: as many calls as the outputs need.
        n = len(outputs.names)
        self.groups = []
        for first in range(0, n, OUTPUTS):
            last = min(first + OUTPUTS, n)
            inside = [p for p, (i, _) in enumerate(outputs.pairs) if first <= i < last]
            pairs = [[v - first for v in outputs.pairs[p]] for p in inside]
            # A CUDA pair table cannot be read back by the host at launch.
            if any(not (0 <= i <= j < last - first) for i, j in pairs):
                raise ValueError("moment pair outside its output group")
            pairs = torch.tensor(pairs, dtype=torch.int32, device=device)
            self.groups.append((first, last, inside[0], pairs))

    def _run(self, way: int, views, more: int, other=None, strides=None) -> None:
        voxels = self.outputs.voxels
        for first, last, pair, pairs in self.groups:
            s = _Sums(voxels=voxels, before=self.count, more=more, count=len(pairs))
            s.outputs = last - first
            for i, v in enumerate(views[first:last]):
                s.v[i], s.step[i] = v.data_ptr(), v.stride(0) if voxels > 1 else 1
            if self.mean is not None:
                s.mean = self.mean[first].data_ptr()
            if other is not None:
                s.other = other.sum[pair].data_ptr()
            s.sum, s.pairs = self.sum[pair].data_ptr(), pairs.data_ptr()
            problem, entry, how = s, "moments", way
            if strides is not None:
                problem, entry, how = _Group(sums=s), "probe_group", more
                for i, stride in enumerate(strides[first:last]):
                    problem.stride[i] = stride
            if self.sum.is_cuda:
                problem.owners = (
                    *views[first:last],
                    self.sum,
                    self.mean,
                    pairs,
                    other.sum if other is not None else None,
                )
            _launch(entry, self.sum.device, problem, how)
        self.count += more

    def add(self, made: Sequence[torch.Tensor]) -> None:
        if any(t.device != self.sum.device for t in made):
            raise ValueError(
                "covariance outputs must all be on the same device as the moments"
            )
        self.outputs.alike(made)
        made = [t.resolve_conj().resolve_neg().contiguous() for t in made]
        views = [self.outputs.view(made, i) for i in range(len(self.outputs.names))]
        self._run(PRODUCTS if self.mean is None else CENTRED, views, 1)

    def add_group(self, made):
        """One ordered product update per lane with one native submission."""
        if self.mean is not None or not made or any(t.ndim == 0 for t in made):
            raise ValueError("expected grouped tangent probes")
        width = len(made[0])
        if not 2 <= width <= 8 or any(
            t.device != self.sum.device or len(t) != width for t in made
        ):
            raise ValueError("inconsistent probe groups")
        kind = self.sum.device.type
        if not hasattr(moments_library(kind), f"mrlang_{kind}_probe_group"):
            # Earlier AOT packages know only the original Sums ABI.
            for lane in range(width):
                self.add([t[lane] for t in made])
            return
        self.outputs.alike([t[0] for t in made])
        # Normalize the entire group before taking first-lane views. A
        # reshape of an individual lane could copy just that one lane.
        packed = [t.contiguous().resolve_conj().resolve_neg() for t in made]
        first = [t[0] for t in packed]
        views = [self.outputs.view(first, i) for i in range(len(self.outputs.names))]
        strides = [
            packed[k].stride(0) * (1 + packed[k].is_complex())
            for k, _, _ in self.outputs.places
        ]
        self._run(PRODUCTS, views, width, strides=strides)

    def merge(self, other: _Moments) -> None:
        """The sums of draws made elsewhere, as if they had been made here."""
        if not other.count:
            return
        if (
            other is self
            or self.sum.device != other.sum.device
            or (self.mean is None) != (other.mean is None)
            or self.outputs.like != other.outputs.like
            or self.outputs.space != other.outputs.space
            or self.outputs.pairs != other.outputs.pairs
        ):
            raise ValueError("moments need distinct, compatible partitions to merge")
        if self.mean is None:
            self.sum += other.sum
            self.count += other.count
        else:
            self._run(MERGE, list(other.mean), other.count, other)

    def maps(self) -> torch.Tensor:
        """The covariance.  The mean of probes is known to be zero; that of replicas
        is not, which takes one of them."""
        freedom = self.count - (self.mean is not None)
        out = self.sum.div_(freedom)
        return out.reshape(-1, *self.outputs.space)


def _tuple(made) -> tuple[torch.Tensor, ...]:
    return (made,) if isinstance(made, torch.Tensor) else tuple(made)


class _Along(torch.autograd.Function):
    """Nothing, made from gradients ``g``, with ``along``, a list that is filled later,
    as the gradient by them: the recorded ``J^T w`` is asked for along ``v`` without
    being kept, which would take as much as the data."""

    @staticmethod
    def forward(ctx, along, *g):
        ctx.along = along
        return g[0].new_zeros((), dtype=torch.float32)

    @staticmethod
    def backward(ctx, _):
        return None, *ctx.along


# Restrict vectorization to ordinary, deterministic PyTorch arithmetic and
# views. In particular a solver transpose can overwrite its direction or
# read one slab at a time. Unknown nodes keep their original scalar path.
_BATCHABLE = {
    "torch::autograd::AccumulateGrad",
    "ViewBackward0",
    "ViewAsRealBackward0",
    "ViewAsComplexBackward0",
    "CloneBackward0",
    "ConjBackward0",
    "NegBackward0",
    "AddBackward0",
    "SubBackward0",
    "MulBackward0",
    "DivBackward0",
    "RollBackward0",
    "PermuteBackward0",
    "TransposeBackward0",
    "SelectBackwardBackward0",
    "SliceBackwardBackward0",
    "SqueezeBackward1",
    "UnsqueezeBackward0",
    "ExpandBackward0",
}


def _probe_graph(edges):
    """Logical bytes at recorded edges. Opaque or unavailable implies serial."""
    nodes, seen, cost = [e.node for e in edges], set(), 0
    while nodes:
        node = nodes.pop()
        if node is None or node in seen:
            continue
        if type(node).__module__ != "builtins" or node.name() not in _BATCHABLE:
            return 0
        metadata = getattr(node, "_input_metadata", ())
        if not metadata:
            return 0
        for spec in metadata:
            if getattr(spec, "is_nested_tensor", True) or spec.dtype not in (
                torch.float32,
                torch.complex64,
            ):
                return 0
            cost += math.prod(spec.shape) * spec.dtype.itemsize
        seen.add(node)
        nodes.extend(n for n, _ in node.next_functions)
    return cost if cost < (1 << 63) else 0


class _Sensitivity:
    """The derivative of a program at its data, after one run of it.

    ``back(w)`` is ``J^T w``.  That is linear in ``w``, so the gradient of
    ``<J^T w, v>`` for ``w`` is ``J v``: the graph of one gradient, recorded with ``w``
    zero, gives ``J v`` for any number of ``v`` without another run
    (``_autograd.transposing``).  A solver in the program solves its tangent equation
    once for each, from what its solution was."""

    def __init__(self, program: Callable, sources: Sequence[Noisy]) -> None:
        self.at = [s.data.detach().requires_grad_() for s in sources]
        with torch.enable_grad():
            try:
                self.made = _tuple(program(*(t.view_as(t) for t in self.at)))
            except RuntimeError as e:
                # PyTorch stops it, and has to: these are the data that were given.
                if "view of a leaf Variable" not in str(e):
                    raise
                raise RuntimeError(
                    "the program writes into its data, which a derivative by them does "
                    "not allow: y = y * w in place of y *= w, or y = y.clone() before. "
                    "uncertainty.replicas gives it a copy to write into"
                ) from e
        if not any(t.requires_grad for t in self.made):
            raise ValueError("no output of the program depends on its data")
        self._moves = [k for k, t in enumerate(self.made) if t.requires_grad]
        self._along, self._moved = None, []

    def _gradient(self, weights: Sequence[torch.Tensor], **how) -> list[torch.Tensor]:
        made = [self.made[k] for k in self._moves]
        found = torch.autograd.grad(made, self.at, weights, allow_unused=True, **how)
        for i, g in enumerate(found):
            if g is None:
                raise ValueError(
                    f"no output depends on source {i} in a way that has a derivative: "
                    "leave it out if it is to be known exactly, or use replicas"
                )
        return list(found)

    def back(self, weights: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return self._gradient([weights[k] for k in self._moves], retain_graph=True)

    def record(self) -> None:
        """What ``forth`` transposes.  Its zeros take as much as the data for a moment:
        best before there is a draw."""
        if self._along is not None:
            return
        along = [
            torch.zeros_like(self.made[k], requires_grad=True) for k in self._moves
        ]
        with transposing(), torch.enable_grad():
            pulled = self._gradient(along, create_graph=True)
            for k, g in enumerate(pulled):
                if not g.requires_grad:
                    raise NotImplementedError(
                        f"source {k}: the backward pass cannot be transposed for "
                        "probes. Use gradients for numbers, or uncertainty.replicas"
                    )
            # Only publish a reusable plan once every source can contribute.
            # Edges carry no gradient payload. The scalar path still accepts
            # lazy indexed sources without materializing a batch.
            self._edges = [torch.autograd.graph.get_gradient_edge(g) for g in pulled]
            self._pulled = _Along.apply(self._moved, *pulled)
            self._along = along

    def batch(self, moved):
        """Apply independent whole directions through the same recorded edges."""
        found = torch.autograd.grad(
            self._edges,
            self._along,
            moved,
            is_grads_batched=True,
            retain_graph=True,
            allow_unused=True,
        )
        out = dict(zip(self._moves, found, strict=True))
        return [
            (
                torch.zeros_like(t).expand(len(moved[0]), *t.shape)
                if out.get(k) is None
                else out[k].to(t.dtype)
            )
            for k, t in enumerate(self.made)
        ]

    def forth(self, moved: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """``J moved``.  The arrays may be written over: a step of a solver uses the
        memory of what nobody else holds."""
        self.record()
        self._moved[:] = moved
        try:
            found = torch.autograd.grad(
                self._pulled, self._along, retain_graph=True, allow_unused=True
            )
        except NotImplementedError as e:
            raise NotImplementedError(
                f"{e}. uncertainty.replicas needs none, and neither do numbers "
                "(space=0) in place of maps"
            ) from e
        finally:
            self._moved.clear()
        out = [None] * len(self.made)
        for k, t in zip(self._moves, found, strict=True):
            out[k] = t
        return [
            torch.zeros_like(m) if t is None else t.to(m.dtype)
            for t, m in zip(out, self.made, strict=True)
        ]


def _sources(given) -> tuple[Noisy, ...]:
    if not given or not all(isinstance(s, Noisy) for s in given):
        raise TypeError("the data of the program, each as uncertainty.Noisy")
    if len(given) > REPLICAS:
        raise ValueError("too many uncertainty sources for independent positions")
    return given


def _part(t: torch.Tensor, some: slice) -> torch.Tensor:
    return t[some] if t.dim() else t


def _total(a: torch.Tensor, b: torch.Tensor) -> float:
    """``<a, b>`` of real numbers in bounded double-precision chunks.

    Widen before multiplying: finite float32 factors can have products that
    underflow or overflow even when their sum is representable.
    """
    a, b = (
        torch.view_as_real(t.resolve_conj()) if t.is_complex() else t for t in (a, b)
    )
    parts = zip(a.reshape(-1).split(1 << 18), b.reshape(-1).split(1 << 18), strict=True)
    return float(sum(torch.dot(x.double(), y.double()) for x, y in parts))


def _sum_voxel_products(into, a, b) -> None:
    """Sum local gradient products, rounding only the completed voxel covariance."""
    rows = []
    for x, y in zip(a, b, strict=True):
        x, y = (
            torch.view_as_real(t.resolve_conj()) if t.is_complex() else t[..., None]
            for t in (x, y)
        )
        shape = -1, into.numel(), x.shape[-1]
        rows.append((x.reshape(shape), y.reshape(shape)))
    # Batch rows and reduce one real component at a time. This avoids
    # a vecdot launch for each row and bounds all widened temporaries.
    for start in range(0, into.numel(), 1 << 15):
        stop = min(start + (1 << 15), into.numel())
        total = torch.zeros(stop - start, device=into.device, dtype=torch.float64)
        for x, y in rows:
            for i in range(0, x.shape[0], 8):
                for c in range(x.shape[-1]):
                    v = x[i : i + 8, start:stop, c].double()
                    w = y[i : i + 8, start:stop, c].double()
                    total += (v * w).sum(0)
        into[start:stop].copy_(total)


_METHODS = ("auto", "gradients", "probes", "replicas")


class _Estimate(NamedTuple):
    method: str
    checks: int
    pulls: int
    live: int
    moments: int
    working: int | None
    panels: tuple[tuple[int, int], ...]


def _planner():
    compiled = extension()
    if compiled is not None and (
        not hasattr(compiled, "uncertainty_plan") or not hasattr(compiled, "draw_parts")
    ):
        warnings.warn(
            "Older mrlang call module. Using the legacy uncertainty crossover. "
            "Install matching modules or run python tools/build_modules.py --only call "
            "in a source checkout, then restart Python.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return compiled


def _estimate(method, sources, outputs, draws, check):
    """Plan first-order products or a locked nonlinear replica estimator."""
    n, v = len(outputs.names), outputs.voxels
    joint = len(outputs.pairs) > n
    local = 0
    if v != 1 and method in ("auto", "gradients"):
        local = _sets(v) + 1
        if method == "auto" and not all(s._locally(outputs.space) for s in sources):
            local = -1
    sizes = [s.data.numel() * s.data.element_size() for s in sources]
    plan = getattr(_planner(), "uncertainty_plan", None)
    if plan is not None:
        room = _stream.budget(sources[0].data.device)
        kind, *record = plan(
            _METHODS.index(method),
            n,
            v,
            joint,
            min(draws, DRAWS),
            local,
            sum(sizes),
            max(sizes),
            bool(check),
            room,
        )
        return _Estimate(_METHODS[kind], *record)
    # Free-threaded Python without the call module. Preserve the earlier
    # crossover and use at most two gradients when memory is constrained.
    if method == "auto":
        method = "gradients" if 0 <= local <= draws - n else "probes"
    moments = 4 * v * (len(outputs.pairs) + (n if method == "replicas" else 0))
    if method != "gradients":
        return _Estimate(method, 0, int(method == "probes"), 0, moments, None, ())
    live = n if joint else 1
    room = _stream.given_budget()
    if joint and room is not None and moments + n * sum(sizes) > room:
        live = 2
    panels = (
        (*((a, a + 1) for a in range(n - 2)), (n - 2, n))
        if live < n and joint
        else ((0, n),) if joint else ()
    )
    pulls = sum(n - a for a, _ in panels) if joint else n
    return _Estimate(method, local, pulls, live, moments, None, panels)


def _by_gradients(
    J: _Sensitivity,
    sources: Sequence[Noisy],
    outputs: _Outputs,
    plan: _Estimate,
    test=None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """``sum (L^T J^T w_i) (L^T J^T w_j)``, with ``w_i`` output i of all voxels: exact
    for one voxel, and for more where a voxel depends on its own data only
    (``_local``).  And the derivative along the draw ``test``, its seed and number."""
    device, n = J.made[0].device, len(outputs.names)
    out = torch.zeros(len(outputs.pairs), outputs.voxels, dtype=torch.float32)
    out = out.to(device)
    single = {"dtype": torch.float32, "device": device}
    along = [torch.zeros(outputs.voxels, **single) for _ in range(n if test else 0)]

    def summed(into, a, b) -> None:
        """Diagnostic products along one source draw over what belongs to a voxel."""
        for x, y in zip(a, b, strict=True):
            x, y = (
                torch.view_as_real(t.resolve_conj()) if t.is_complex() else t[..., None]
                for t in (x, y)
            )
            shape = -1, outputs.voxels, x.shape[-1]
            for v, w in zip(x.reshape(shape), y.reshape(shape), strict=True):
                into += torch.linalg.vecdot(v, w)

    def numbers(into, a, b) -> None:
        """The same for one voxel, from gradients that are as large as the data."""
        total = 0.0
        for s, x, y in zip(sources, a, b, strict=True):
            for some in s._pieces():
                p = s._back(_part(x, some), some.start)
                q = p if x is y else s._back(_part(y, some), some.start)
                total += _total(p, q)
                del p, q
        # Convert to the output precision only after all pieces and sources.
        into += total

    one = outputs.voxels == 1

    def gradient(j, diagnose):
        g = J.back(outputs.ones(j, 1.0, device))
        direction = 0.0
        for i, (s, v) in enumerate(zip(sources, g, strict=True)):
            if diagnose and one:
                drawn = s._drawn(test[0], i, test[1])
                for some in s._pieces():
                    more = drawn.part(some.start, some.stop - some.start)
                    direction += _total(_part(v, some), more)
                    del more
            elif diagnose:  # for each output: beside two gradients it would be a third
                summed(along[j], [v], [s.draw(test[0], i, test[1])])
            del v
        if diagnose and one:
            along[j] += direction
        return g if one else [s._back(g.pop(0)) for s in sources]

    product = numbers if one else _sum_voxel_products
    if not plan.panels:  # diagonal only
        for j in range(n):
            g = gradient(j, test)
            product(out[j], g, g)
            del g
    else:
        index = {p: i for i, p in enumerate(outputs.pairs)}
        for first, end in plan.panels:
            waits = {}
            for j in range(first, n):
                # Only one diagnostic contribution per row even where a
                # later column is recomputed for several panels.
                current = gradient(j, test and j < end)
                if j < end:
                    waits[j] = current
                for i in waits:
                    product(out[index[i, j]], waits[i], current)
                del current
            del waits
    return out.reshape(-1, *outputs.space), along


def _local(J: _Sensitivity, sources, outputs: _Outputs, seed: int, most: int) -> bool:
    """Whether a voxel of the outputs depends on the data of that voxel alone, found out
    with at most ``most`` gradients; without an answer it is not.

    A gradient of random weights on some voxels is zero in all others then, exactly.
    One such set, half of the voxels, sends images away.  Its linear solves may end
    early: where voxels are apart, so are they after every step.  It overlooks a single
    coupling in three of four cases, so a fit has to pass with sets of which one has the
    first and not the second voxel of every pair (``_apart``)."""
    if not all(s._locally(outputs.space) for s in sources):
        return False
    count = _sets(outputs.voxels)
    if count >= most:
        return False
    device, host = J.made[0].device, torch.Generator().manual_seed(seed)
    n = len(outputs.names)

    def stays(some) -> bool:
        w = [torch.zeros(s, dtype=d, device=device) for s, d in outputs.like]
        for i in range(n):
            by = torch.randn(outputs.space, generator=host, dtype=torch.float32)
            outputs.view(w, i).copy_((by.to(device) * some).flatten())
        return not any(bool((g * ~some).any()) for g in J.back(w))

    with within(0.1):
        half = torch.randint(0, 2, outputs.space, generator=host).to(device).bool()
        if not stays(half):
            return False
    return all(map(stays, _apart(outputs.space, count, device)))


def _sets(n: int) -> int:
    """How many sets ``_apart`` takes for ``n`` voxels: 19 for 256^2, 27 for 256^3."""
    return next(k for k in itertools.count(1) if math.comb(k, k // 2) >= n)


def _apart(space: tuple[int, ...], count: int, device):
    """Sets of voxels, one after another: every voxel is in half of them, and no two in
    the same ones.  So for any two there is a set with the first and without the second
    (Sperner 1928)."""
    rank = torch.arange(math.prod(space), device=device)
    left = torch.full_like(rank, count // 2)
    for k in reversed(range(count)):
        ways = [math.comb(k, m) for m in range(count // 2 + 1)]
        ways = torch.tensor(ways, device=device)[left]
        some = rank >= ways
        rank, left = rank - ways * some, left - some.long()
        yield some.reshape(space)


def _custom(s: Noisy) -> bool:
    return getattr(s.draw, "__func__", None) is not Noisy.draw


def _parts(sources, held=0):
    # A custom law can couple distant entries and is never split.
    choose = getattr(_planner(), "draw_parts", None)
    if choose is None:
        return [not _custom(s) and in_parts(s.data) for s in sources]
    sizes = [s.data.numel() * s.data.element_size() for s in sources]
    indexed = [
        int(
            not _custom(s)
            and s.data.dtype == torch.complex64
            and s.data.dim() >= 2
            and s.data.shape[0] >= 2
        )
        for s in sources
    ]
    room = max(0, _stream.budget(sources[0].data.device) - held)
    return choose(tuple(sizes), tuple(indexed), room, _drawn.PARTS_FROM)


def _places(sources: Sequence[Noisy], held=0) -> list[torch.Tensor | None]:
    """One reusable set of whole buffers, or indexed draws where legal."""
    return [
        None if part else torch.empty_like(s.data)
        for s, part in zip(sources, _parts(sources, held), strict=True)
    ]


def _probe_width(J, sources, probes, held):
    native = extension()
    width = getattr(native, "probe_width", None)
    if width is None:
        if hasattr(native, "uncertainty_plan"):
            warnings.warn(
                "Older mrlang call module. Using serial probes. Install matching "
                "modules or run python tools/build_modules.py --only call in a "
                "source checkout, then restart Python.",
                RuntimeWarning,
                stacklevel=2,
            )
        return 1
    if probes == 1 or any(
        type(s) is not Noisy or type(s.data) is not torch.Tensor or _custom(s)
        for s in sources
    ):
        return 1
    if any(_parts(sources, held)):
        return 1
    graph = _probe_graph(J._edges)
    if not graph:
        return 1
    return width(
        probes,
        _stream.budget(sources[0].data.device),
        held,
        sum(s.data.nbytes for s in sources),
        sum(t.nbytes for t in J.made),
        graph,
        native.core_cache() if sources[0].data.device.type == "cpu" else 0,
    )


def _batched(J, sources, probes, seed, sums, width):
    """Keep the original counter order and native single-draw reduction order."""
    buffers = [s.data.new_empty((width, *s.data.shape)) for s in sources]
    end = probes - probes % width
    for start in range(0, end, width):
        for lane in range(width):
            for i, s in enumerate(sources):
                s.draw(seed, i, start + lane, buffers[i][lane])
        made = J.batch(buffers)
        sums.add_group(made)
        del made
    return end


def _again(program, sources, into, draw, by: float = 1.0) -> tuple[torch.Tensor, ...]:
    """The program with ``by`` times a draw, its seed and number, on the data."""
    given = []
    for i, (s, v) in enumerate(zip(sources, into, strict=True)):
        source = i + (draw[2] if len(draw) > 2 else 0)
        if v is None:
            given.append(s._drawn(draw[0], source, draw[1], True, by))
            continue
        if _custom(s):
            # Reuse the same allocation. Poison missing entries rather than
            # silently incorporating values from an earlier replica.
            address = v.data_ptr()
            with torch.no_grad():
                sampled = s.draw(draw[0], source, draw[1], v.fill_(math.nan))
            if (
                sampled is not v
                or v.data_ptr() != address
                or v.shape != s.data.shape
                or v.dtype != s.data.dtype
                or v.device != s.data.device
                or not v.is_contiguous()
                or v.is_conj()
                or v.is_neg()
                or v.requires_grad
            ):
                raise ValueError("custom draw must fill and return the supplied buffer")
        else:
            s.draw(draw[0], source, draw[1], v)
        torch.add(s.data, v, alpha=by, out=v)
        given.append(v.view_as(v))
    with torch.no_grad():
        return _tuple(program(*given))


def _kept(made, into) -> list[torch.Tensor]:
    """The outputs, for longer than the arrays ``into`` which draws are made hold this
    one: copies of what is a view of them, as where a program returns its data."""

    def start(v: torch.Tensor) -> int:
        return v.untyped_storage().data_ptr()

    held = {start(v) for v in into if v is not None}
    return [v.clone() if start(v) in held else v for v in made]


def _diagnostic_norm(x: torch.Tensor) -> float:
    # Preserve the fast float32 reduction in the ordinary range. In the tails
    # its squares can overflow or underflow; use bounded double reductions
    # there, without changing the precision of the covariance or the program.
    found = norm(x)
    if math.isnan(found) or 1e-18 <= found < math.inf:
        return found
    return math.hypot(
        *(
            float(torch.linalg.vector_norm(p, dtype=torch.float64))
            for p in x.split(1 << 18)
        )
    )


def _diagnostic_size(diagonal: torch.Tensor) -> float:
    total = float(diagonal.sum())
    if math.isinf(total):
        total = sum(
            float(p.sum(dtype=torch.float64))
            for p in diagonal.reshape(-1).split(1 << 18)
        )
    return math.sqrt(max(total, 0))


def _diagnostic_odd(up, down, at, step):
    half = (up - down) / (2 * step)
    off = _diagnostic_norm(half.sub_(at))
    if not math.isinf(off):
        return off
    # Finite endpoints can overflow before division or derivative subtraction.
    del half
    chunks = (t.split(1 << 18) for t in (up, down, at))
    return math.hypot(
        *(
            float(torch.linalg.vector_norm((a.double() - b.double()) / (2 * step) - c))
            for a, b, c in zip(*chunks, strict=True)
        )
    )


def _diagnostic_bend(up, down, nominal):
    middle = (up + down) / 2
    bent = _diagnostic_norm(middle.sub_(nominal))
    if not math.isinf(bent):
        return bent
    # The midpoint or its subtraction can overflow even with finite outputs.
    del middle
    chunks = (t.split(1 << 18) for t in (up, down, nominal))
    return math.hypot(
        *(
            float(torch.linalg.vector_norm((a.double() + b.double()) / 2 - c))
            for a, b, c in zip(*chunks, strict=True)
        )
    )


def _linearity(
    program, sources, outputs, draw, into, along, maps, value=None, step: float = 1.0
) -> list[float]:
    """Half the difference of the program with a draw of the noise added and taken
    away, against its derivative ``along`` it, relative to the noise in ``maps``.  Both
    data are made ``into`` the same arrays.  ``step``: of so much of the noise.

    With ``value``, what the program makes of the data as they are, also how far the
    middle of the two is from it: ``x^2`` at 0 has no difference, but noise."""
    ends = []
    for by in (step, -step):
        made = _again(program, sources, into, draw, by)
        ends.append(outputs.alike(_kept(made, into)))
    up, down = ends
    out = []
    for i, at in enumerate(along):
        size = _diagnostic_size(maps[outputs.pairs.index((i, i))])
        off = _diagnostic_odd(outputs.view(up, i), outputs.view(down, i), at, step)
        if value is not None:
            nominal = outputs.view(value, i)
            bent = _diagnostic_bend(outputs.view(up, i), outputs.view(down, i), nominal)
            # Without any noise to compare with, rounding is none.
            if size or bent > ROUNDING * _diagnostic_norm(nominal):
                off = math.hypot(off, bent)
        out.append(off / size if size else (math.inf if off else 0.0))
    return out


def _of_another(names, linear, small) -> None:
    """Says which outputs have a derivative that is not the program's.  The program's
    bends shrink with the step and its rounding grows, so neither is in the smaller of
    the two numbers."""
    wrong = {n: min(a, b) for n, a, b in zip(names, linear, small, strict=True)}
    wrong = {n: off for n, off in wrong.items() if off > WRONG}
    if wrong:
        offs = ", ".join(f"{n}: {off:.2f}" for n, off in wrong.items())
        warnings.warn(
            "the derivative is not that of the program, however small the noise, and "
            f"differs from it by this share of the noise, along one draw: {offs}. A "
            "solver that stops before its end does that (its derivative is that of the "
            "solution), a Gauss-Newton fit that leaves much of the data unexplained, "
            "shifts at random, or a branch behind detach(). replicas needs none",
            stacklevel=4,
        )


def _failed(maps: torch.Tensor, what: str) -> None:
    """Says where a run failed: its voxels stay undefined, because to leave the run out
    would be an answer for the noise that did no harm."""
    invalid = ~maps.isfinite()
    gone = int(invalid.reshape(len(maps), -1).any(0).sum())
    if gone:
        maps.masked_fill_(invalid, torch.nan)
        warnings.warn(
            f"{gone} of {maps[0].numel()} voxels are not finite in at least one "
            f"{what}: their covariance is not defined, and nan here",
            stacklevel=4,
        )


def _within_budget(found: Callable) -> Callable:
    """``found``, which says so where it took more than ``mr.memory(budget=)``."""

    @functools.wraps(found)
    def run(program, *data, **how):
        device = _sources(data)[0].data.device
        instead = (
            "a draw of the noise is made a coil at a time already where the program "
            "begins with the adjoint of its encoding. Take fewer images at once, or a "
            "program that needs less itself"
        )
        if any(_custom(s) for s in data):
            instead = (
                "each custom noise sampler requires one whole source buffer. "
                "Reduce the source size or choose a program that needs less memory"
            )
        with within_budget(device, f"uncertainty.{found.__name__}", instead):
            return found(program, *data, **how)

    return run


@_within_budget
def covariance(
    program: Callable,
    *data: Noisy,
    joint: bool = False,
    space: int | None = None,
    method: str = "auto",
    error: float = 0.1,
    probes: int | None = None,
    seed: int = 0,
    check: bool = True,
) -> Covariance:
    """The covariance of what ``program(*tensors)`` returns, one tensor or several, from
    the noise in its ``data``, to first order.

    Parameters
    ----------
    joint : bool
        The covariances among all outputs of a voxel, not only their variances.
    space : int, optional
        How many of the last axes of every output are voxels; by default all axes of the
        output with the fewest.  A program that returns numbers, such as the mean of a
        map over a region, has none, and its covariance takes a gradient for each
        number.
    method : str
        ``"gradients"``: a gradient for each output of a voxel, exact to first order,
        for numbers and for fits voxel by voxel. A joint covariance under a
        tight budget can recompute gradients from the same recorded primal.
        ``"probes"``: the program's derivative
        along random draws of the noise, one after another; the working memory is that
        of one, whatever their number.  ``"auto"`` takes gradients where they are exact
        and fewer.  That a voxel depends on its own data alone is found out with
        gradients too, about 20 for an image and 27 for a volume, at these data.
    error : float
        What the standard deviations may be off by, relative and as one standard
        deviation of a voxel: it takes ``1 / (2 error^2)`` probes.
    probes : int, optional
        Their number, in place of ``error``.
    seed : int
        The same one gives the same draws, on every device.
    check : bool
        Run the program twice more, to measure ``Covariance.linearity``, and refuse
        an output that the noise changes though it has no derivative.  Where it is above
        0.05, two more runs tell noise that is too large for first order from a
        derivative that is not the program's, of which a warning tells.
    """
    sources = _sources(data)
    if any(_custom(s) for s in sources):
        raise ValueError("custom noise laws require uncertainty.replicas")
    if method not in ("auto", "gradients", "probes"):
        raise ValueError(f"method {method!r}: auto, gradients or probes")
    if probes is None:
        if not 0 < error < 1:
            raise ValueError("error: between 0 and 1")
        probes = math.ceil(1 / (2 * error**2))
    if probes < 1:
        raise ValueError("probes: at least 1")
    if (method != "gradients" or check) and probes + int(check) > DRAWS:
        raise ValueError("probes: no room for all requested source numbers")
    J = _Sensitivity(program, sources)
    outputs = _Outputs(J.made, space, joint)
    plan = _estimate(method, sources, outputs, probes, check)
    if plan.checks and not _local(J, sources, outputs, seed, plan.checks):
        if method == "gradients":
            raise ValueError(
                "gradients are for numbers, and for maps whose voxels depend on their "
                "own data alone; these do not: take probes"
            )
        plan = _estimate("probes", sources, outputs, probes, check)
    method = plan.method
    if method == "probes":
        J.record()
    # The program is checked along a draw that no probe is, in the memory of theirs.
    draw, along, moved = (seed, probes), [], None
    if method == "gradients":
        maps, along = _by_gradients(J, sources, outputs, plan, draw if check else None)
        probes = 0
    else:
        sums = _Moments(outputs, J.made[0].device, centred=False)
        width = _probe_width(J, sources, probes, plan.moments)
        first = _batched(J, sources, probes, seed, sums, width) if width > 1 else 0
        if first < probes + check:
            moved = _places(sources, plan.moments)
        for k in range(first, probes + check):
            made = J.forth(
                [
                    s._drawn(seed, i, k) if v is None else s.draw(seed, i, k, v)
                    for i, (s, v) in enumerate(zip(sources, moved, strict=True))
                ]
            )
            if k < probes:
                sums.add(made)
            else:
                made = _kept(made, moved)
                along = [outputs.view(made, i) for i in range(len(outputs.names))]
            del made
        maps = sums.maps()
    _failed(maps, "derivative")
    value = tuple(t.detach() for t in J.made)
    del J  # what was recorded, before the program runs again
    linear = small = None
    if check:
        moved = moved or _places(sources)
        against = program, sources, outputs, draw, moved, along, maps
        linear = _linearity(*against, value)
    for name, off in zip(outputs.names, linear or (), strict=False):
        if math.isinf(off):
            raise ValueError(
                f"output {name} changes with the noise, but its derivative is zero, as "
                "that of a dictionary's best atom: use replicas"
            )
    if check and max(linear, default=0.0) > NEAR:
        small = _linearity(*against, step=SMALLER)
        _of_another(outputs.names, linear, small)
    off = 1 / math.sqrt(2 * probes) if probes else 0.0
    return Covariance(
        value, outputs.names, outputs.pairs, maps, method, probes, off, linear, small
    )


@_within_budget
def replicas(
    program: Callable,
    *data: Noisy,
    count: int = 100,
    joint: bool = False,
    space: int | None = None,
    seed: int = 0,
) -> Covariance:
    """The same from ``count`` runs of the whole program, each with a new draw of the
    noise added to the ``data`` (Robson et al., Magn Reson Med 60:895, 2008).  Nothing
    has to have a derivative, or be linear.  One image is in memory at a time.

    What else is random in the program counts as well: a prior that shifts its blocks at
    random goes on with its shifts from run to run if it was made outside the program,
    and starts anew if it is made inside.

    ``Covariance.error`` holds for outputs that are normally distributed.  Where a
    threshold, a mask or a best atom changes in few of the runs only, take many more.

    For an overridden ``Noisy.draw``, one full buffer per such source is
    needed, even for slab processing. Each replica calls it exactly once per
    source and shares its result across all uses. Only the sampler defines
    that law. Gaussian covariance propagation is unavailable for custom
    draws and ``Covariance.error`` is nan.

    No run is left out: a voxel that is not finite in one of them has no covariance
    (nan), and a warning says how many there are."""
    sources = _sources(data)
    seed = _counter(seed, "seed")
    if count < 2:
        raise ValueError("count: at least 2")
    if count > DRAWS:
        raise ValueError("count: more than the supported samples per source")
    sums = outputs = None
    into = _places(sources)
    for k in range(count):
        made = _again(program, sources, into, (seed, k, REPLICAS))
        if sums is None:
            outputs = _Outputs(made, space, joint)
            plan = _estimate("replicas", sources, outputs, count, False)
            # There is no separate shape probe. The first nonlinear run
            # counts, then release indexed buffers displaced by its moments.
            for i, split in enumerate(_parts(sources, plan.moments)):
                if split:
                    into[i] = None
            sums = _Moments(outputs, made[0].device, centred=True)
        sums.add(outputs.alike(made))
        del made
    value = [torch.empty(s, dtype=d, device=sums.mean.device) for s, d in outputs.like]
    for i, mean in enumerate(sums.mean):
        outputs.view(value, i).copy_(mean)
    off = (
        math.nan if any(_custom(s) for s in sources) else 1 / math.sqrt(2 * (count - 1))
    )
    maps = sums.maps()
    _failed(maps, "run")
    return Covariance(
        tuple(value), outputs.names, outputs.pairs, maps, "replicas", count, off
    )
