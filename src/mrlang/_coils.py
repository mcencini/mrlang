"""Coil sensitivities kept as small k-space kernels.

A smooth map is the centre of its spectrum and little else, so a bank of
maps can be held as a few samples a coil and made into maps only for the
coils in use: riesling's way, and bartorch's ``kernels=True``
(``fetch_slab`` in src/csrc/ops/sense.c, ``maps_to_kernels`` and
``kernels_to_maps`` in src/bartorch/_util.py), from which this is taken.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._linop import Coils, Later, LinearOperator, Multiply


def _resize_centre(x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """Crop or zero-pad one axis about index ``n // 2`` (BART's
    ``md_resize_center``)."""
    n = x.shape[dim]
    if n == size:
        return x
    if n > size:
        return x.narrow(dim, n // 2 - size // 2, size)
    shape = list(x.shape)
    shape[dim] = size
    out = x.new_zeros(shape)
    out.narrow(dim, size // 2 - n // 2, n).copy_(x)
    return out


def coil_kernels(maps: torch.Tensor, size: int | Sequence[int]) -> torch.Tensor:
    """Sensitivities ``(coils, *spatial)`` as k-space kernels ``(coils,
    *size)``: the centre of each map's centred unitary spectrum (bartorch's
    ``maps_to_kernels``).  Cropping discards the high spatial frequencies;
    :func:`kernels_to_maps` shows what is left."""
    spatial = tuple(maps.shape[1:])
    size = (size,) * len(spatial) if isinstance(size, int) else tuple(size)
    if len(size) != len(spatial):
        raise ValueError(f"kernel size {size} does not match the maps' {spatial}")
    axes = tuple(range(1, maps.dim()))
    k = torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(maps, dim=axes), dim=axes, norm="ortho"),
        dim=axes,
    )
    for a, n in zip(axes, size, strict=True):
        k = _resize_centre(k, a, n)
    return k.contiguous()


def kernels_to_maps(
    kernels: torch.Tensor, spatial: Sequence[int], out: torch.Tensor | None = None
) -> torch.Tensor:
    """The maps a bank of kernels stands for: each kernel zero-padded about
    index ``n // 2`` and transformed back.

    Taken an axis at a time, as bartorch's ``fetch_slab`` does (src/csrc/ops/
    sense.c): along the first axis only the lines through the kernel, along
    the second the planes through it, and only the last is the whole grid.
    A kernel is a few samples across, so an axis is a product with a matrix
    of ``n`` by those few, where bartorch zero-fills and transforms: the whole
    grid is written once, in place of filled, transformed and modulated.
    """
    spatial = tuple(spatial)
    lead = kernels.dim() - len(spatial)
    cur = kernels
    shape = list(kernels.shape)
    last = len(spatial) - 1
    if out is not None:
        out_flat = out.reshape(-1, spatial[-1])
        if out_flat.data_ptr() != out.data_ptr() or kernels.requires_grad:
            out_flat = None
    for a, n in enumerate(spatial):
        dim = lead + a
        m = shape[dim]
        shape[dim] = n
        T = _synthesis(m, n, kernels.dtype, kernels.device)
        before, after = math.prod(shape[:dim]), math.prod(shape[dim + 1 :])
        if a < last:
            cur = T @ cur.reshape(before, m, after)
        elif out is None or out_flat is None:
            cur = cur.reshape(before, m) @ T.T
        else:
            torch.matmul(cur.reshape(before, m), T.T, out=out_flat)
            return out
    cur = cur.reshape(shape)
    return cur if out is None else out.copy_(cur.view(out.shape))


_SYNTHESIS: dict = {}


def _synthesis(
    m: int, n: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """The centred unitary inverse transform of ``m`` samples about the centre
    of ``n``, as a matrix ``(n, m)``; more samples than ``n`` are cropped."""
    key = (m, n, dtype, device)
    if key not in _SYNTHESIS:
        where = torch.arange(n) - n // 2
        frequency = torch.arange(m) - m // 2
        turns = (where[:, None] * frequency) % n
        T = torch.polar(
            torch.full((n, m), 1.0 / math.sqrt(n), dtype=torch.float64),
            2 * math.pi * turns.double() / n,
        )
        kept = (frequency >= -(n // 2)) & (frequency < n - n // 2)
        _SYNTHESIS[key] = (T * kept).to(dtype).to(device)
    return _SYNTHESIS[key]


class _Bank(Later):
    """The maps of all the coils as a kernel's argument, made on first use and
    kept.  It has the kernels, not the operator, which keeps it."""

    def __init__(self, kernels, spatial, tail) -> None:
        self.kernels, self.spatial, self.tail = kernels, spatial, tail
        self.made: torch.Tensor | None = None

    def _moved(self, move) -> _Bank:
        return _Bank(move(self.kernels), self.spatial, self.tail)

    def make(self) -> torch.Tensor:
        if self.made is None:
            maps = kernels_to_maps(self.kernels, self.spatial)
            self.made = maps.reshape(maps.shape[0], *self.tail)
        return self.made


class CoilKernels(Coils):
    """:class:`Coils` with the sensitivities given as k-space kernels
    ``(coils, *size)`` (see :func:`coil_kernels`).

    Where the operator runs in slabs of coils, the maps of a slab are made
    from its kernels into one buffer at the top of each slab, and nothing
    the size of the whole bank is resident; the kernels themselves, a few
    kilobytes a coil, may stay in host memory.  Where it runs whole the
    maps are made once and kept.
    """

    def __init__(self, kernels: torch.Tensor, image_shape: Sequence[int]) -> None:
        image_shape = tuple(image_shape)
        ndim = kernels.dim() - 1
        if kernels.dim() < 2 or ndim > len(image_shape):
            raise ValueError(
                f"kernels of shape {tuple(kernels.shape)} are not (coils, *size) "
                f"for an image of shape {image_shape}"
            )
        extra = len(image_shape) - ndim
        if extra > 1:
            raise ValueError(
                "maps kept as kernels serve an image with at most one axis before "
                "the spatial ones"
            )
        self.kernels = kernels.to(torch.complex64).contiguous()
        self.spatial = image_shape[extra:]
        self.ishape = image_shape
        self.oshape = (kernels.shape[0], *image_shape)
        #: The shape the maps have as weights: shared by a leading image axis.
        self._tail = (*(1,) * extra, *self.spatial)
        if extra:
            self._shared = (1,)
        self._ones = (1,) if extra else ()
        self.pairs = False
        self._bank = _Bank(self.kernels, self.spatial, self._tail)
        self._scratch: dict = {}

    def __getstate__(self) -> dict:
        """Without the maps that were made."""
        kept = super().__getstate__()
        bank = _Bank(self.kernels, self.spatial, self._tail)
        return {**kept, "_bank": bank, "_scratch": {}}

    #: What the memory planner adds per coil of a slab: its maps.
    @property
    def _inflated_bytes(self) -> int:
        return 8 * int(torch.tensor(self.spatial).prod())

    @property
    def weights(self) -> torch.Tensor:
        """The whole bank, made on first use and kept: only what a whole
        application reads."""
        return self._bank.make()

    @weights.setter
    def weights(self, value: torch.Tensor) -> None:
        self._bank.made = value

    def _wtype(self) -> str:
        rank = 1 + len(self._tail)
        sizes = ["1x" if d in self._ones else "?x" for d in range(rank)]
        return f"tensor<{''.join(sizes)}complex<f32>>"

    def _argument(self):
        return self._bank

    def _split(self, present: bool):
        if present:
            return None

        def build(n, take):
            kernels = take(self.kernels)
            if getattr(take, "probe", False):  # the planner asking what is sliced
                return self  # not applied; its adjoint may be taken
            if hasattr(take, "device"):  # a part of its own (_distributed)
                return CoilKernels(kernels, self.ishape)
            return _Slab(self, n, kernels)

        return True, build


class _Slab(Coils):
    """The maps of ``n`` coils of a :class:`CoilKernels`, in a buffer the
    slabs share and each fills before it runs."""

    def __init__(self, parent: CoilKernels, n: int, kernels: torch.Tensor) -> None:
        key = (n, kernels.device)
        if key not in parent._scratch:
            parent._scratch[key] = [
                torch.empty(
                    (n, *parent._tail), dtype=torch.complex64, device=kernels.device
                ),
                None,
            ]
        self._hold = parent._scratch[key]
        self._kernels, self._spatial = kernels, parent.spatial
        # As the parent says, whatever the slab's size: Coils' own reading
        # of the shape would expand the maps of a slab of one coil.
        self._shared = parent._shared
        Multiply.__init__(self, self._hold[0], ishape=parent.ishape)
        assert self.weights.data_ptr() == self._hold[0].data_ptr()
        assert self.weights.shape == self._hold[0].shape
        # The very tensor, not a view of it: the maps and their adjoint are
        # then one operand, and the slab has the whole normal's kernels.
        self.weights = self._hold[0]

    def _inflate(self, token) -> None:
        if self._hold[1] == token:  # the adjoint beside it has done so
            return
        self._hold[1] = token
        kernels_to_maps(self._kernels, self._spatial, out=self._hold[0])


class OneByOne:
    """The maps of a :class:`CoilKernels` for kernels that take one coil at a
    time: each is made when it is asked for, in one buffer."""

    def __init__(self, kernels: torch.Tensor, spatial, device: torch.device) -> None:
        self.kernels = kernels.to(device)
        self.shape = (kernels.shape[0], *spatial)

    def opened(self):
        """For one application: gives the map of a coil, until the next is asked
        for.  The work is queued in order, so the buffer may be used again."""
        into = torch.empty(
            self.shape[1:], dtype=torch.complex64, device=self.kernels.device
        )
        there = None

        def take(coil: int) -> torch.Tensor:
            nonlocal there
            if coil != there:
                kernels_to_maps(self.kernels[coil], self.shape[1:], out=into)
                there = coil
            return into

        return take


def _is(op: LinearOperator) -> bool:
    return isinstance(op, CoilKernels)
