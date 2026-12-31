"""Filters of real images in k-space, found in a normal operator and run in the memory
of the image (runtime/real_filter.h).

An encoding of a real image (``mr.RealImage``) that is made of transforms there and
back, functions of frequency between them and real weights of the image keeps the image
real all the way: a susceptibility map's field is ``F.H @ Diagonal(dipole) @ F``.  Its
normal operator then needs half of every spectrum, and no array but the result.
"""

from __future__ import annotations

import ctypes
import math

import torch

from ._linop import FFT, Diagonal, LinearOperator, RealPairs, as_given
from ._runtime import real_filter_library, runtime

#: As in runtime/real_filter.h.
_MOST = 4
#: What rounding may leave between a function and its mirror image, times the precision.
_ROUNDED = 8


class _Weight(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("strides", ctypes.c_int64 * 4),
        ("squared", ctypes.c_int64),
    ]


class _Function(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("strides", ctypes.c_int64 * 4),
        ("centred", ctypes.c_int64 * 3),
        ("complex", ctypes.c_int64),
        ("conjugate", ctypes.c_int64),
        ("squared", ctypes.c_int64),
        ("even", ctypes.c_int64),
    ]


class _Problem(ctypes.Structure):
    _fields_ = [
        ("images", ctypes.c_int64),
        ("axes", ctypes.c_int64),
        ("n", ctypes.c_int64 * 3),
        ("filters", ctypes.c_int64),
        ("weights", _Weight * (_MOST + 1)),
        ("functions", _Function * _MOST),
    ]


class _Held:
    """What stands at one place of the chain: a weight or a function."""

    def __init__(self) -> None:
        self.data, self.conjugate, self.squared = None, False, False

    def times(self, w: torch.Tensor, conjugate: bool) -> None:
        conjugate = conjugate and w.is_complex()
        if self.data is None:
            self.data, self.conjugate = w, conjugate
        elif (
            self.data is w
            and not self.squared
            and (not w.is_complex() or conjugate != self.conjugate)
        ):
            self.squared, self.conjugate = True, False
        else:  # several arrays: an array of their product
            mine = self.data.conj() if self.conjugate else self.data
            if self.squared:
                mine = (mine * mine.conj()).real if mine.is_complex() else mine * mine
            self.data = (mine * (w.conj() if conjugate else w)).resolve_conj()
            self.conjugate = self.squared = False


class RealFilter(LinearOperator):
    """The chain ``v_m F^-1 h_m F v_(m-1) ... F^-1 h_1 F v_0`` on the pairs of a real
    image of ``shape`` (``RealPairs``); its own adjoint, for it is made of normal
    operators."""

    _native = _into = True
    _label = "real filters in the image's memory"

    def __init__(self, shape, transform: FFT, weights: list, functions: list) -> None:
        self.shape = tuple(shape)
        self.ishape = self.oshape = (*self.shape[:-1], self.shape[-1] // 2)
        self.transform, self.weights, self.functions = transform, weights, functions
        held = [h.data for h in (*weights, *functions) if h.data is not None]
        self.device = held[0].device if held else None
        self._problem = _problem(self.shape, transform, weights, functions)
        self._turns = None  # a card's tables

    @property
    def H(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        out = torch.empty_like(x) if out is None else out
        why = _entry(x.device.type)(self, x, out)
        if why:
            raise RuntimeError(f"a filter of real images: {why.decode()}")
        return out

    def turns(self, device) -> ctypes.Array:
        """A card's tables."""
        if self._turns is None:
            self._turns = _tables(self.shape, self.transform, device)
        return (ctypes.c_void_p * 4)(
            *[None if t is None else t.data_ptr() for t in self._turns]
        )


def _entry(kind: str):
    """The module's function: it takes an operator, an image and room for the result,
    and returns None or why it cannot be done."""
    lib = real_filter_library(kind)
    run = getattr(lib, f"mrlang_{kind}_real_filter")
    why = getattr(lib, f"mrlang_{kind}_real_filter_error")

    def call(op: RealFilter, x: torch.Tensor, out: torch.Tensor) -> bytes | None:
        given = ctypes.byref(op._problem), x.data_ptr(), out.data_ptr()
        if kind == "cpu":
            transform = runtime(kind).mrlang_cpu_fft_strided_f32
            failed = run(*given, ctypes.cast(transform, ctypes.c_void_p))
        else:
            stream = torch.cuda.current_stream(x.device).cuda_stream
            failed = run(*given, op.turns(x.device), stream)
        return why() if failed else None

    return call


def _strides(w: torch.Tensor, shape, four) -> list[int]:
    """Of ``w``, broadcast to ``shape``, over ``four`` axes; ValueError where several
    leading axes are not one for it."""
    try:
        return list(w.expand(shape).view(four).stride())
    except RuntimeError as err:
        raise ValueError(str(err)) from None


def _problem(shape, F: FFT, weights: list, functions: list) -> _Problem:
    full = (1,) * (3 - len(shape)) + tuple(shape)
    four = (math.prod(full[:-3]), *full[-3:])
    p = _Problem(images=four[0], axes=len(F.axes), filters=len(functions))
    p.n[:] = four[1:]
    for to, h in zip(p.weights, weights, strict=False):
        if h.data is not None:
            to.data, to.squared = h.data.data_ptr(), h.squared
            to.strides[:] = _strides(h.data, shape, four)
    for to, h in zip(p.functions, functions, strict=False):
        to.data, to.complex = h.data.data_ptr(), h.data.is_complex()
        to.conjugate, to.squared = h.conjugate, h.squared
        to.strides[:] = _strides(h.data, shape, four)
        to.centred[:] = [F.centered and a >= 3 - p.axes for a in range(3)]
    return p


def _plain(f: LinearOperator) -> tuple[LinearOperator, bool]:
    """``f`` without its adjoints, and whether it is one."""
    adjoint = False
    while type(f).__name__ == "_Adjoint":
        f, adjoint = f.op, not adjoint
    if type(f) is FFT and f._forward is not None:
        f, adjoint = f._forward, not adjoint
    return f, adjoint


def of(normal: LinearOperator, R: RealPairs, device) -> LinearOperator | None:
    """``R.H @ normal @ R`` as filters of a real image, or None where it is not that."""
    if R.scale is not None:
        return None
    lib = real_filter_library(device.type)
    if lib is None:
        return None
    device = torch.empty(0, device=device).device  # "cuda" with its number
    shape = tuple(normal.ishape)
    if tuple(normal.oshape) != shape or shape[-1] % 2:
        return None
    transform = None
    terms, tensors = [], []
    for f in normal._factors()[::-1]:
        f, adjoint = _plain(f)
        if f.ishape != shape:
            return None
        if type(f) is FFT:
            if transform is None:
                transform = f
            if f.axes != transform.axes or f.centered != transform.centered:
                return None
            terms.append(3 if adjoint else 2)  # mrlang::RealFactor
        elif isinstance(f, Diagonal):
            if getattr(f, "_live", None) is not None or f.pairs:
                return None
            w = as_given(f)
            if not isinstance(w, torch.Tensor) or w.device != device:
                return None
            if w.dtype not in (torch.float32, torch.complex64):
                return None
            tensors.append((len(terms), w, adjoint))
            terms.append(int(w.is_complex()))
        else:
            return None
    if transform is None:
        return None
    array = ctypes.c_int * len(terms)
    slots = array()
    bind = getattr(lib, f"mrlang_{device.type}_real_bind")
    count = bind(array(*terms), len(terms), slots)
    if not count:
        return None
    held = [_Held() for _ in range(2 * count + 1)]
    for i, w, adjoint in tensors:
        held[slots[i]].times(w, adjoint)
    weights, functions = held[::2], held[1::2]
    if transform.axes != tuple(range(len(shape) - len(transform.axes), len(shape))):
        return None
    if len(transform.axes) > 3 or any(h.data is None for h in functions):
        return None
    try:
        made = RealFilter(shape, transform, weights, functions)
        for i, h in enumerate(functions):
            made._problem.functions[i].even = _even(h.data, transform)
    except ValueError:
        return None
    # Between two filters an image that is no longer real would matter.
    if len(functions) > 1 and not all(
        f.even for f in made._problem.functions[: len(functions)]
    ):
        return None
    if device.type == "cuda":
        lib = real_filter_library("cuda")
        if not lib.mrlang_cuda_real_filter_takes(ctypes.byref(made._problem)):
            return None
    return made


def _even(h: torch.Tensor, F: FFT) -> bool:
    """Whether ``h(-k)`` is the conjugate of ``h(k)``, but for rounding.  A plane at a
    time, so that this takes no memory to speak of."""
    count = min(len(F.axes), h.dim())
    sizes = h.shape[h.dim() - count :]
    # The place of -k for every place, along each axis.
    mirror = []
    for n in sizes:
        zero = n // 2 if F.centered else 0
        mirror.append((2 * zero - torch.arange(n, device=h.device)) % n)
    planes = h.reshape(-1, *sizes) if count < 3 else h.reshape(-1, *sizes[1:])
    most, off = [], []
    for i, one in enumerate(planes):
        there = i
        if count == 3:
            image, z = divmod(i, sizes[0])
            there = image * sizes[0] + (2 * (sizes[0] // 2) * F.centered - z) % sizes[0]
        other = planes[there]
        for axis, at in enumerate(mirror[-2:]):
            other = other.index_select(axis, at)
        most.append(one.abs().amax())
        off.append((one - other.conj()).abs().amax())
    if not most:
        return True
    rounding = _ROUNDED * torch.finfo(h.dtype).eps
    return bool(torch.stack(off).amax() <= rounding * torch.stack(most).amax())


def _tables(shape, transform: FFT, device) -> list[torch.Tensor | None]:
    """What the card's kernels read their turns from (runtime/cuda/real_filter.cu)."""

    def turns(n: int, count: int, sign: float) -> torch.Tensor:
        angle = sign * 2 * math.pi / n * torch.arange(count, dtype=torch.float64)
        return torch.polar(torch.ones_like(angle), angle).to(torch.complex64).to(device)

    n = shape[-1]
    lengths = [shape[a] if a in transform.axes else None for a in range(len(shape))]
    lengths = [None] * (3 - len(shape)) + lengths[-3:-1] + [n // 2]
    made = {m: turns(m, m, -1) for m in set(lengths) if m is not None}
    return [made.get(m) for m in lengths] + [turns(n, n // 4 + 1, 1)]
