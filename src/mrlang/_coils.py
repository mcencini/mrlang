"""Coil sensitivities kept as small k-space kernels.

A smooth map is the centre of its spectrum and little else, so a bank of
maps can be held as a few samples a coil and made into maps only for the
coils in use: riesling's way, and bartorch's ``kernels=True``
(``fetch_slab`` in src/csrc/ops/sense.c, ``maps_to_kernels`` and
``kernels_to_maps`` in src/bartorch/_util.py), from which this is taken.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence

import torch

from ._autograd import constant, recorded
from ._linop import (
    Coils,
    Followed,
    Later,
    LinearOperator,
    Multiply,
    _tensor_type,
    rewrite,
)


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
    kernels: torch.Tensor,
    spatial: Sequence[int],
    out: torch.Tensor | None = None,
    oversampling: float = 1.0,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """The maps a bank of kernels stands for: each kernel zero-padded about
    index ``n // 2`` and transformed back.

    Taken an axis at a time, as bartorch's ``fetch_slab`` does (src/csrc/ops/
    sense.c): along the first axis only the lines through the kernel, along
    the second the planes through it, and only the last is the whole grid.
    A kernel is a few samples across, so an axis is a product with a matrix
    of ``n`` by those few, where bartorch zero-fills and transforms: the whole
    grid is written once, in place of filled, transformed and modulated.

    ``oversampling``: the kernels' samples lie ``1 / (oversampling n)`` apart,
    as BART's ``nlinv`` has its coils on a grid twice as wide; the maps are
    the middle of that grid's.  ``scale``: a real image every map is
    multiplied by, such as one over the root sum of squares of the coils
    (bartorch's ``nlinv_maps`` divides the full maps by it).
    """
    maps = _expanded(kernels, tuple(spatial), out, oversampling)
    if scale is None:
        return maps
    return maps * scale if out is None else maps.mul_(scale)


def maps_at(C: CoilKernels, axis: int, first: int, out: torch.Tensor) -> None:
    """The maps at the places from ``first`` on along one axis of the volume,
    into ``out``, ``(coils, places, *the other axes)``.  Along that axis the
    kernels are transformed for these places alone, which leaves a small kernel
    a place and coil."""
    device, places = out.device, out.shape[1]
    kernels = C.kernels.to(device).movedim(1 + axis, 1)
    m, n = kernels.shape[1], C.spatial[axis]
    T = _synthesis(m, n, kernels.dtype, device, C.oversampling)
    T = T.narrow(0, first, places)
    planes = T @ kernels.reshape(-1, m, math.prod(kernels.shape[2:]))
    planes = planes.reshape(-1, places, *kernels.shape[2:])
    spatial = [n for a, n in enumerate(C.spatial) if a != axis]
    _expanded(planes, spatial, out.reshape(*out.shape[:2], *spatial), C.oversampling)
    if C.scale is not None:
        part = C.scale.movedim(axis, 0).narrow(0, first, places).to(device)
        out.mul_(part.reshape(places, *out.shape[2:]))


def kernels_at(C: CoilKernels, back: int, place: int) -> CoilKernels | None:
    """``C`` for one place of its image along the axis ``back`` from the end, which is
    no longer there: the kernels are transformed along it for this place alone."""
    if len(C.spatial) < 2:
        return None
    axis = len(C.spatial) - back
    kernels = C.kernels.movedim(1 + axis, -1)
    how = kernels.shape[-1], C.spatial[axis], kernels.dtype, kernels.device
    T = _synthesis(*how, C.oversampling)[place]
    scale = None if C.scale is None else C.scale.select(axis, place)
    at = len(C.ishape) - back
    image = (*C.ishape[:at], *C.ishape[at + 1 :])
    one = CoilKernels(kernels @ T, image, C.oversampling, scale)
    if scale is not None:
        C._bank.copied(scale, one.scale)
    return C._bank.leads(one, lambda: kernels @ T)


def _expanded(kernels, spatial, out, oversampling) -> torch.Tensor:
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
        T = _synthesis(m, n, kernels.dtype, kernels.device, oversampling)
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
    m: int, n: int, dtype: torch.dtype, device: torch.device, oversampling: float = 1.0
) -> torch.Tensor:
    """The centred unitary inverse transform of ``m`` samples about the centre
    of ``n``, as a matrix ``(n, m)``; more samples than ``n`` are cropped.
    With oversampling, the middle ``n`` rows of that of ``oversampling n``."""
    wide = max(n, round(oversampling * n))
    key = (m, n, wide, dtype, device)
    if key not in _SYNTHESIS:
        where = torch.arange(n) - n // 2
        frequency = torch.arange(m) - m // 2
        turns = (where[:, None] * frequency) % wide
        T = torch.polar(
            torch.full((n, m), 1.0 / math.sqrt(wide), dtype=torch.float64),
            2 * math.pi * turns.double() / wide,
        )
        kept = (frequency >= -(wide // 2)) & (frequency < wide - wide // 2)
        _SYNTHESIS[key] = (T * kept).to(dtype).to(device)
    return _SYNTHESIS[key]


def _stamp(t: torch.Tensor | None) -> tuple:
    """Where a tensor lies and how often it was written into, as PyTorch counts it: not
    through NumPy or ``.data``, nor for a tensor of inference mode."""
    return () if t is None else (t.data_ptr(), -1 if t.is_inference() else t._version)


class _Bank(Later):
    """The maps of all the coils as a kernel's argument, made on first use and
    kept.  It has the kernels, not the operator, which keeps it.

    Kernels and scale may be written into between two calls, as a joint fit does.
    Compiled calls hold addresses: ``fresh``, asked before each, writes what was made
    of them once more where it lies."""

    def __init__(self, kernels, spatial, tail, oversampling=1.0, scale=None) -> None:
        self.kernels, self.spatial, self.tail = kernels, spatial, tail
        self.oversampling, self.scale = oversampling, scale
        self.made: torch.Tensor | None = None
        self._given = False  # maps set from outside, which are not of the kernels
        self._stamps = _stamp(kernels), _stamp(scale)
        self._copies: list = []
        self._source: _Bank | None = None  # what these kernels were made of
        self._cropped: torch.Tensor | None = None

    def _moved(self, move) -> _Bank:
        scale = None if self.scale is None else move(self.scale)
        return _Bank(
            move(self.kernels), self.spatial, self.tail, self.oversampling, scale
        )

    def follow(self, made, again) -> None:
        """``again()`` once the kernels or the scale are others, for as long as
        ``made``, which was computed from them, lives."""
        self._copies = [c for c in self._copies if c[0]() is not None]
        self._copies.append((weakref.ref(made), again))

    def copied(self, source: torch.Tensor, to: torch.Tensor) -> torch.Tensor:
        """``to``, a copy of ``source``, kept equal to it."""
        if to.data_ptr() != source.data_ptr():
            into = weakref.ref(to)
            self.follow(to, lambda: rewrite(into(), source))
        return to

    def leads(self, C: CoilKernels, again=None) -> CoilKernels:
        """``C``, whose kernels are ``again()``, made of these, or these themselves."""
        of = weakref.ref(C._bank)

        def anew() -> None:
            if again is not None:
                rewrite(of().kernels, again())
            of().fresh()

        C._bank._source = self
        self.follow(C._bank, anew)
        return C

    def fresh(self) -> None:
        if self._source is not None:
            self._source.fresh()
        now = _stamp(self.kernels), _stamp(self.scale)
        if now == self._stamps:
            return
        if any(a[:1] != b[:1] for a, b in zip(now, self._stamps, strict=True)):
            raise RuntimeError(
                "the coil kernels or their scale lie in other memory than when the "
                "operator was made: write into them, or make the operator again"
            )
        self._stamps = now
        if self.made is not None and not self._given:
            with torch.no_grad(), torch.inference_mode(self.made.is_inference()):
                self._maps(self.made.view(-1, *self.spatial))
        for made, again in list(self._copies):
            if made() is not None:
                again()

    def written(self) -> tuple:
        """What tells the kernels and the scale of now from those of another call."""
        return self._stamps

    def _maps(self, out=None) -> torch.Tensor:
        of = self.spatial, out, self.oversampling, self.scale
        return kernels_to_maps(self.kernels, *of)

    def make(self) -> torch.Tensor:
        self.fresh()
        if self.made is None:
            maps = self._maps()
            self.made = maps.reshape(maps.shape[0], *self.tail)
        return self.made

    def cropped(self) -> torch.Tensor:
        """The kernels without the frequencies that the grid of a thin volume does not
        have, which are nothing in a map (`_synthesis`): a card's kernel takes its root
        from the first of a row."""
        self.fresh()
        if self._cropped is None:
            few = self.kernels
            for axis, n in enumerate(self.spatial, 1):
                m, wide = few.shape[axis], max(n, round(self.oversampling * n))
                if m > wide:
                    few = few.narrow(axis, m // 2 - wide // 2, wide)
            self._cropped = self.copied(few, few.contiguous())
        return self._cropped


def banks(op) -> tuple[_Bank, ...]:
    """Every bank of kernels that ``op`` is made of, wherever it has it."""
    found: dict[int, _Bank] = {}
    seen, left = set(), [op]
    while left:
        v = left.pop()
        if isinstance(v, torch.Tensor) or id(v) in seen:
            continue
        seen.add(id(v))
        if isinstance(v, _Bank):
            found[id(v)] = v
        elif isinstance(v, Followed):
            left += v.banks
        elif isinstance(v, KernelMaps):
            left.append(v._bank)
        elif isinstance(v, list | tuple):
            left += v
        elif isinstance(v, dict):
            left += v.values()
        elif isinstance(v, LinearOperator | Reshaped) or hasattr(v, "_moved"):
            left.append(vars(v))
    return tuple(found.values())


class Reshaped(Later):
    """The maps of a :class:`_Bank` as a tensor of another shape: one set for both."""

    def __init__(self, bank: _Bank, shape: Sequence[int]) -> None:
        self.bank, self.shape = bank, tuple(shape)

    def _moved(self, move) -> Reshaped:
        return Reshaped(self.bank._moved(move), self.shape)

    def make(self) -> torch.Tensor:
        return self.bank.make().view(self.shape)


class CoilKernels(Coils):
    """:class:`Coils` with the sensitivities given as k-space kernels
    ``(coils, *size)`` (see :func:`coil_kernels`).

    Where the operator runs in slabs of coils, the maps of a slab are made
    from its kernels into one buffer at the top of each slab, and nothing
    the size of the whole bank is resident; the kernels themselves, a few
    kilobytes a coil, may stay in host memory.  Where it runs whole the
    maps are made once and kept.

    ``oversampling`` and ``scale`` are those of :func:`kernels_to_maps`.

    ``C.kernels`` and ``C.scale`` may be written into by PyTorch, as in ``zero_()``:
    the next call has the new maps, also that of a normal operator or a sum made
    before.  Moved to other memory they need an operator made again.
    """

    def __init__(
        self,
        kernels: torch.Tensor,
        image_shape: Sequence[int],
        oversampling: float = 1.0,
        scale: torch.Tensor | None = None,
    ) -> None:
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
        self.oversampling = float(oversampling)
        if scale is not None:
            if tuple(scale.shape) != self.spatial or scale.is_complex():
                raise ValueError(
                    f"scale is a real image {self.spatial}, not {tuple(scale.shape)} "
                    f"of {scale.dtype}"
                )
            scale = scale.to(kernels.device, torch.float32)
        self.scale = scale
        if recorded(self.kernels, *(() if scale is None else (scale,))):
            self._live = self.kernels, scale
            self.kernels = constant(self.kernels)
            self.scale = None if scale is None else constant(scale)
        self.ishape = image_shape
        self.oshape = (kernels.shape[0], *image_shape)
        #: The shape the maps have as weights: shared by a leading image axis.
        self._tail = (*(1,) * extra, *self.spatial)
        if extra:
            self._shared = (1,)
        self._ones = (1,) if extra else ()
        self.pairs = False
        self._bank = self._new_bank()
        self._scratch: dict = {}

    def _new_bank(self) -> _Bank:
        return _Bank(
            self.kernels, self.spatial, self._tail, self.oversampling, self.scale
        )

    def __getstate__(self) -> dict:
        """Without the maps that were made."""
        kept = super().__getstate__()
        return {**kept, "_bank": self._new_bank(), "_scratch": {}}

    def _scale_on(self, device: torch.device) -> torch.Tensor | None:
        """``scale`` on the device the maps are made on, kept there."""
        if self.scale is None or self.scale.device == device:
            return self.scale
        key = ("scale", device)
        if key not in self._scratch:
            self._scratch[key] = self._bank.copied(self.scale, self.scale.to(device))
        return self._scratch[key]

    def on(self, device: torch.device) -> CoilKernels:
        """The same with what it keeps on ``device``."""
        kernels, scale = self.kernels.to(device), self._scale_on(device)
        on = CoilKernels(kernels, self.ishape, self.oversampling, scale)
        copied = kernels.data_ptr() != self.kernels.data_ptr()
        given = self.kernels
        return self._bank.leads(on, (lambda: given) if copied else None)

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
        self._bank.made, self._bank._given = value, True

    def _live_weights(self) -> torch.Tensor:
        kernels, scale = self._live
        of = self.spatial, None, self.oversampling, scale
        return kernels_to_maps(kernels, *of).reshape(-1, *self._tail)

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
                of = self.ishape, self.oversampling, self.scale
                given = self.kernels
                return self._bank.leads(CoilKernels(kernels, *of), lambda: take(given))
            return _Slab(self, n, kernels)

        return True, build


class _Slab(Coils):
    """The maps of ``n`` coils of a :class:`CoilKernels`, in a buffer the
    slabs share and each fills before it runs."""

    def __init__(self, parent: CoilKernels, n: int, kernels: torch.Tensor) -> None:
        key = (n, kernels.device)
        if key not in parent._scratch:
            parent._scratch[key] = [
                # Not a number until a slab is filled: whoever forgets to
                # sees it in the image.
                torch.full(
                    (n, *parent._tail),
                    float("nan"),
                    dtype=torch.complex64,
                    device=kernels.device,
                ),
                None,
            ]
        self._hold = parent._scratch[key]
        self._kernels, self._spatial = kernels, parent.spatial
        self._oversampling = parent.oversampling
        self._scale = parent._scale_on(kernels.device)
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
        kernels_to_maps(
            self._kernels, self._spatial, self._hold[0], self._oversampling, self._scale
        )


class Served(Coils):
    """Coils of images of which ``rank`` one behind the other share a map: the
    coefficients of slices excited together.  Of ``(sets * rank, *spatial)`` images,
    with maps ``(coils, sets, *spatial)``, which are not repeated; ``spatial``: where
    the maps have axes of size one that the images do not.  A few kernels read
    them so (``each`` of ``mri.multiply``); alone it is no kernel."""

    _each = True

    def __init__(self, maps: torch.Tensor, rank: int, storage=None, spatial=()) -> None:
        coils, sets = maps.shape[:2]
        spatial = tuple(spatial) or tuple(maps.shape[2:])
        Multiply.__init__(self, maps, (sets, *spatial), storage)
        self.rank = rank
        self.ishape = (sets * rank, *spatial)
        self.oshape = (coils, *self.ishape)

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        return self._by_set(self._live_weights(), x, adjoint)

    def _by_set(self, w, x, adjoint: bool) -> torch.Tensor:
        x = x.unflatten(int(adjoint), (-1, self.rank))
        if adjoint:
            return torch.einsum("cs...,csk...->sk...", w.conj(), x).flatten(0, 1)
        return (w.unsqueeze(2) * x).flatten(1, 2)

    def alone(self) -> LinearOperator:
        """The same where no kernel has it."""
        return _ServedAlone(self)


class _ServedAlone(LinearOperator):
    _native = True

    def __init__(self, C: Served, adjoint: bool = False) -> None:
        self.C, self.adjoint = C, adjoint
        self.ishape, self.oshape = (C.ishape, C.oshape)[:: -1 if adjoint else 1]

    def _reversed(self) -> LinearOperator:
        return _ServedAlone(self.C, not self.adjoint)

    def _split(self, present: bool):
        if present != self.adjoint:
            return None

        def build(n, take):
            C = object.__new__(Served)
            C.__dict__.update(self.C.__dict__, weights=take(self.C.weights))
            C.oshape = (n, *C.ishape)
            return _ServedAlone(C, self.adjoint)

        return not self.adjoint, build

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        """A coil at a time, so that nothing is made beside what is given back."""
        C, w = self.C, self.C.weights
        out = torch.zeros(self.oshape, dtype=x.dtype, device=x.device)
        for c in range(len(w)):
            m = w[c].to(x.device)
            m = torch.view_as_complex(m.float()) if C.pairs else m
            m = m.unsqueeze(1)
            if self.adjoint:
                part = x[c].unflatten(0, (-1, C.rank))
                out.unflatten(0, (-1, C.rank)).addcmul_(m.conj(), part)
            else:
                into = out[c].unflatten(0, (-1, C.rank))
                torch.mul(m, x.unflatten(0, (-1, C.rank)), out=into)
        return out


class Made(LinearOperator):
    """:class:`CoilKernels` of a volume for a kernel that makes the maps itself,
    where it uses them, from the k-space kernels and a matrix along each axis
    (``mri.expand``, runtime/cuda/lines/made.cuh).  ``scale`` is not in it."""

    def __init__(self, C: CoilKernels) -> None:
        self.ishape, self.oshape = C.ishape, C.oshape
        self._bank = C._bank
        kernels = C._bank.cropped()
        # With coefficients in front of the volume, which see the same maps.
        self.kernels = kernels.view(
            kernels.shape[0], *C._tail[: -len(C.spatial)], *kernels.shape[1:]
        )
        # Views, so that axes of one length do not share an argument, which would be
        # a kernel of its own.
        given = self.kernels.dtype, self.kernels.device, C.oversampling
        self.by = [
            _synthesis(m, n, *given).view(n, m)
            for m, n in zip(kernels.shape[1:], C.spatial, strict=True)
        ]
        # What a card has no way for (half_made.cu): one sample along an axis.
        self.thin = min(kernels.shape[1:]) < 2

    def _emit(self, e) -> str:
        core = maps = _tensor_type(4, torch.complex64)
        if self.kernels.dim() == 5:
            core = maps = core.replace("<?x", "<?x1x")
        matrix = _tensor_type(2, torch.complex64)
        by = [e.weight(m, matrix) for m in self.by]
        w = e.emit(
            f"mri.expand {e.weight(self.kernels, core)} by {', '.join(by)} : "
            f"{core}, {', '.join([matrix] * len(by))} -> {maps}"
        )
        return e.emit(f"mri.multiply {w} : {maps} as {self.type}")


class KernelMaps:
    """The kernels of all the coils where an encoding is built from maps: it
    has the maps' shape and none of their values."""

    def __init__(
        self,
        kernels: torch.Tensor,
        spatial: Sequence[int],
        oversampling: float = 1.0,
        scale: torch.Tensor | None = None,
    ) -> None:
        if kernels.dim() != 1 + len(spatial):
            raise ValueError(
                f"kernels are (coils, *size) with a size for each axis of "
                f"{tuple(spatial)}, not {tuple(kernels.shape)}"
            )
        self.kernels, self.oversampling, self.scale = kernels, oversampling, scale
        self.shape = torch.Size((kernels.shape[0], *spatial))
        self.device = kernels.device
        #: What the operators made of these follow, whenever they are made.
        self._bank = _Bank(kernels, tuple(spatial), tuple(spatial), oversampling, scale)

    def dim(self) -> int:
        return len(self.shape)

    def unsqueeze(self, dim: int) -> KernelMaps:
        """Kernels serve an image with an axis before the spatial ones as they
        are."""
        assert dim == 1
        return self


def read_maps(maps, kernels, spatial) -> torch.Tensor | KernelMaps:
    """What ``kernels=`` of an encoding asks for: ``maps`` themselves, the
    kernels they are, or kernels of the size it gives made from them."""
    if isinstance(maps, CoilKernels):
        # With what they were computed from, which its programs do not know.
        live = maps.__dict__.get("_live") or (maps.kernels, maps.scale)
        return KernelMaps(live[0], maps.spatial, maps.oversampling, live[1])
    if kernels is False or kernels is None:
        return maps
    if kernels is True:
        if spatial is None:
            raise ValueError("kernels need image_shape: they do not tell its size")
        return KernelMaps(maps, tuple(spatial)[-(maps.dim() - 1) :])
    # A coil at a time: the spectrum of a map is as large as the map.
    made = torch.cat([coil_kernels(m[None], kernels) for m in maps])
    return KernelMaps(made, maps.shape[1:])


def read_sets(maps, kernels, image_shape) -> torch.Tensor:
    """``read_maps`` for several sets of maps, ``(sets, coils, ...)``: made once, kept,
    as the sets are added up voxel by voxel."""
    if isinstance(maps, CoilKernels):
        raise ValueError("kernels of several sets are a tensor (sets, coils, *size)")
    if kernels is False or kernels is None:
        return maps
    made = []
    for some in maps:
        k = read_maps(some, kernels, image_shape)
        made.append(kernels_to_maps(k.kernels, tuple(k.shape[1:]), None))
    return torch.stack(made)


def coils_of(
    maps, image_shape: Sequence[int], storage=None, *, spatial_ndim: int | None = None
) -> Coils:
    """The operator of maps, or of the kernels they are kept as."""
    if not isinstance(maps, KernelMaps):
        return Coils(maps, image_shape, storage=storage, _spatial_ndim=spatial_ndim)
    if storage is not None:
        raise ValueError("maps kept as kernels have no storage of their own")
    given = maps.kernels
    C = CoilKernels(given, image_shape, maps.oversampling, maps.scale)
    copied = C.kernels.data_ptr() != given.data_ptr()
    return maps._bank.leads(C, (lambda: given) if copied else None)


def maps_of(C: Coils) -> torch.Tensor | KernelMaps:
    """The maps of an encoding's first factor, for another operator with them:
    ``(coils, *spatial)`` with what broadcasts between."""
    if isinstance(C, CoilKernels):
        return KernelMaps(C.kernels, C.spatial, C.oversampling, C.scale)
    return torch.view_as_complex(C.weights.float()) if C.pairs else C.weights
