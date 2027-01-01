"""The non-uniform Fourier transform: FINUFFT on the CPU, cuFINUFFT on NVIDIA cards.

The transform itself is FINUFFT's code (the commit bartorch ships, with
bartorch's defaults: tolerance 1e-3 and an oversampled grid of 1.25), built
once per instruction level and linked into a module beside the kernels.  Its
normal operator does not grid at all: it is the Toeplitz form, one fused
compiled kernel (pad, FFT, multiply by a transfer function, inverse FFT,
crop), with the transfer function computed once from the trajectory.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
import threading
import warnings
import weakref
from collections.abc import Sequence

import torch

from . import _runtime
from ._algebra import total
from ._autograd import (
    Samples,
    constant,
    live,
    outside_transforms,
    plain_tensor,
    remember,
)
from ._call import extension
from ._gridded import Samples as SamplesOfGrid
from ._linop import (
    _DERIVED,
    FFT,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    _Adjoint,
    _once,
    _product,
    _weight_derivative,
    as_given,
    bare,
    keep_runs,
    run_places,
)
from ._rounding import halves
from ._runtime import gridded_takes, nufft_library

TOLERANCE = 1e-3  # bartorch's default
UPSAMPLING = 1.25  # bartorch's default


class _MapLayout(ctypes.Structure):
    """The native map bank's strides in complex entries, not bytes."""

    _fields_ = [
        ("coil", ctypes.c_int64),
        ("set", ctypes.c_int64),
        ("image", ctypes.c_int64),
        ("sets", ctypes.c_int),
        ("pairs", ctypes.c_int),
    ]


class _Transform(ctypes.Structure):
    """``MrlangTransform`` (runtime/cuda/nufft_call.h)."""

    _fields_ = [
        ("adjoint", ctypes.c_int),
        ("add", ctypes.c_int),
        ("transforms", ctypes.c_int),
        ("image", ctypes.c_void_p),
        ("samples", ctypes.c_void_p),
        ("maps", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("scale", ctypes.c_float),
        ("room", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
        ("layout", _MapLayout),
    ]


#: The samples of the last transforms of each stream of each card, the newest last.  The
#: second of the same samples in a row, another coil's or the way back, finds out which
#: parts of the fine grid they touch, and those after it are told.
_LAST: dict[tuple[int, int], list[weakref.ref]] = {}
_SEEN = threading.RLock()
#: So many samples are remembered at a time, such as the images of a series that a fit
#: goes through again and again: each takes 1/256 of a fine grid (0.4 MiB at 192^3).
REMEMBERED = 64

#: The gridding kernel's transform along each axis (``_Points.grid``), by card, image,
#: accuracy and grid: samples that move, as where their gradient is asked for, are new
#: ones in every step, and to read it back from the card each time took 1 ms.
_LINES: dict[tuple, list[torch.Tensor]] = {}


class _Points:
    """The sample coordinates held by the runtime, with the plans made for
    them on first use.  On the CPU a plan per direction and batch size is
    kept.  On CUDA one plan serves both directions and holds the order of the
    samples; the fine grid is PyTorch's memory, taken for a call (``release``
    frees the plans)."""

    private_on: int | None = None

    def __init__(
        self,
        traj: torch.Tensor,
        spatial: tuple[int, ...],
        tolerance: float,
        upsampling: float,
        max_batch: int = 0,
        low_memory: bool = False,
        span: tuple[int, ...] | None = None,
    ):
        """``span``: the image the trajectory is in grid units of, where that is
        not the grid ``spatial`` (a wider one, for its point-spread function)."""
        traj = plain_tensor(traj)
        #: What it was made from: a copy, a pickle or a move makes it anew.
        self.given = (
            *(traj, spatial, tolerance, upsampling),
            *(max_batch, low_memory, span),
        )
        self.device = traj.device
        self.passes: _Centred | None = None
        self.kind = kind = traj.device.type
        self.lib = lib = nufft_library(kind)
        ndim = len(spatial)
        k = traj.detach().reshape(-1, ndim).to(torch.float32)
        sizes = tuple(reversed(spatial))  # x is the last image axis
        modes = (ctypes.c_int64 * 3)(*sizes, *([1] * (3 - ndim)))
        turns = [2 * math.pi / n for n in reversed(span or spatial)]
        if kind == "cuda":
            #: Read where it is, in grid units (kx, ky[, kz]); and what cuFINUFFT
            #: goes on reading in a form of its own, if its kernels are used.
            self.places, self.radians = k.contiguous(), None
            self.touched: torch.Tensor | None = None
            self.framed = None  # ``grid``
            self.seen_on = None
            self.version = self.places._version
            # Reuse only a private snapshot, already required by this
            # layout. A borrowed tensor could have unobserved external writes.
            self.private_on = (
                torch.cuda.current_stream(self.device).cuda_stream
                if self.places.data_ptr() != traj.data_ptr()
                else None
            )
            ptrs = [self.places.data_ptr(), (ctypes.c_float * 3)(*turns)]
        else:  # copied by the library, in radians per pixel
            comps = [(k[:, i] * turn).contiguous() for i, turn in enumerate(turns)]
            ptrs = [ctypes.c_void_p(c.data_ptr()) for c in comps] + [None] * (3 - ndim)
        self.count = k.shape[0]
        self._apply = getattr(lib, f"mrlang_{kind}_nufft_apply")
        self._error = getattr(lib, f"mrlang_{kind}_nufft_last_error")
        if kind == "cpu":
            last = (torch.get_num_threads(),)
        else:
            last = (
                (
                    traj.device.index
                    if traj.device.index is not None
                    else torch.cuda.current_device()
                ),
                max_batch,
            )
        self.handle = getattr(lib, f"mrlang_{kind}_nufft_create")(
            ndim, modes, self.count, *ptrs, tolerance, upsampling, *last
        )
        if not self.handle:
            raise RuntimeError(self._error().decode())
        weakref.finalize(
            self,
            getattr(lib, f"mrlang_{kind}_nufft_destroy"),
            ctypes.c_void_p(self.handle),
        )

    def __reduce__(self):
        return type(self), self.given

    def _moved(self, move) -> _Points:
        return type(self)(*move(self.given))

    def run(
        self, adjoint: bool, batch: int, image: torch.Tensor, samples: torch.Tensor
    ) -> None:
        if self.kind == "cuda":
            return self.transform(adjoint, batch, image, samples)
        failed = self._apply(
            self.handle, int(adjoint), batch, image.data_ptr(), samples.data_ptr()
        )
        if failed:
            raise RuntimeError(self._error().decode())

    def transform(
        self,
        adjoint: bool,
        batch: int,
        image: torch.Tensor,
        samples: torch.Tensor,
        maps: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        scale: float = 1.0,
        add: bool = False,
        kept: dict | None = None,
        layout: _MapLayout | None = None,
    ) -> None:
        """``batch`` transforms times ``scale`` and the ``weights`` of the
        samples; with ``maps``, one a transform, of one image times each (on the
        CPU always with maps).  ``add``: to what the output holds.  ``kept``: what a
        caller who transforms other arrays in the same way hands over each time."""
        if layout is None and self.grid() is not None:
            from ._gridded import once

            how = maps, weights, scale, add, kept
            once(self, adjoint, batch, image, samples, *how)
            return
        how = _Transform(
            int(adjoint),
            int(add),
            batch,
            image.data_ptr(),
            samples.data_ptr(),
            None if maps is None else maps.data_ptr(),
            None if weights is None else weights.data_ptr(),
            scale,
        )
        if maps is not None:
            voxels = math.prod(self.given[1])
            how.layout = (
                layout if layout is not None else _MapLayout(voxels, 0, 0, 1, 0)
            )
        if self.kind == "cpu":
            if self.lib.mrlang_cpu_nufft_sense(self.handle, ctypes.byref(how)):
                raise RuntimeError(self._error().decode())
            return
        with torch.cuda.device(self.device):
            how.stream = torch.cuda.current_stream().cuda_stream
            # The fine grid, and what cuFFT works in.
            room = self._sorted(how.stream, lambda: self._size(how))
            size = self._size(how)  # more, now that the samples are counted
            if room is None or room.numel() < size:
                del room  # release the sort buffer before a larger allocation
                room = _runtime.room(size, self.device)
            how.room = room.data_ptr()
            if self._apply(self.handle, ctypes.byref(how)):
                raise RuntimeError(self._error().decode())

    def _look(self, stream: int) -> tuple[torch.Tensor | None, bool]:
        """Borrow initialized touch bits on this stream, or prepare a private
        buffer for publication after marking is successfully enqueued."""
        now = (self.device.index or 0, stream)
        with _SEEN:
            last = [r for r in _LAST.get(now, ()) if r() is not None]
            again = bool(last) and last[-1]() is self
            if not again:
                last = [r for r in last if r() is not self] + [weakref.ref(self)]
                for r in last[:-REMEMBERED]:
                    old = r()
                    if old is not None and old.seen_on == now:
                        old.touched, old.seen_on = None, None
                _LAST[now] = last[-REMEMBERED:]
            if self.seen_on != now:
                self.touched, self.seen_on = None, now
            if self.touched is not None:
                return self.touched, True
        if not again or not (size := self.lib.mrlang_cuda_nufft_bits(self.handle)):
            return None, False
        return torch.empty(size, dtype=torch.uint8, device=self.device), False

    def _remember(self, stream: int, touched: torch.Tensor) -> None:
        with _SEEN:
            if self.seen_on == (self.device.index or 0, stream):
                self.touched = touched

    def grid(self) -> tuple[tuple[int, ...], list[torch.Tensor]] | None:
        """The fine grid of a volume, (z, y, x), and the kernel's transform along each
        axis at 0, 1, ... steps from the middle; None where the compiler's kernels do
        not take these samples (``_gridded``)."""
        if self.kind != "cuda" or len(self.given[1]) != 3:
            return None
        if self.framed is None:
            with torch.cuda.device(self.device):
                self.framed = False
                found = self._framed()
                if found is None or not gridded_takes(self.given[1], found[0]):
                    return None
                self.framed = found
        return self.framed or None

    def centred(self) -> _Centred | None:
        """These samples for a product of passes; None where a card's own kernels for
        fine tolerances run."""
        if self.passes is None:
            if self.kind == "cuda":
                with torch.cuda.device(self.device):
                    if not self._framed():
                        return None
            self.passes = _Centred(self)
        return self.passes

    def ready(self, stream: int) -> None:
        """Before each run of such passes on a card: the samples are in order."""
        size = 8 * math.prod(self.passes.fine)
        self._sorted(stream, lambda: size)
        told = ctypes.byref(self.passes.told)
        given = self.handle, told, None, 1, stream
        if not self.lib.mrlang_cuda_nufft_samples(*given):
            raise RuntimeError(self._error().decode())

    def _framed(self) -> tuple[tuple[int, ...], list[torch.Tensor]] | None:
        """On a card: the fine grid, and the kernel's transform along each axis."""
        spatial = self.given[1]
        if self.lib.mrlang_cuda_nufft_plan(self.handle, None, None) < 0:
            raise RuntimeError(self._error().decode())
        size = (ctypes.c_int64 * 3)()
        if not self.lib.mrlang_cuda_nufft_grid(self.handle, size):
            return None
        same = self.device, *self.given[1:4], *size
        lines = _LINES.get(same)
        if lines is None:
            lines = _LINES[same] = []
            for axis, n in enumerate(spatial):
                # The native kernel writes float* in host memory.
                line = torch.empty(n // 2 + 1, dtype=torch.float32, device="cpu")
                at = ctypes.c_void_p(line.data_ptr())
                d = len(spatial) - 1 - axis
                if self.lib.mrlang_cuda_nufft_kernel(self.handle, d, at):
                    del _LINES[same]
                    raise RuntimeError("no transform of the kernel")
                lines.append(line.to(self.device))
        return tuple(size)[3 - len(spatial) :], lines

    def between(self, both: bool):
        """What a kernel of the compiler's is told of these samples, sorted and with a
        fine grid, and the arrays that must live until it is launched.  ``both``: there
        and back, with the samples of one image between."""
        stream = torch.cuda.current_stream().cuda_stream
        # Sort, then reuse the same allocation. Both live regions of a round
        # trip must fit the budget together, including on an already sorted plan.
        grid = 8 * math.prod(self.grid()[0])
        size = grid + (8 * self.count if both else 0)
        room = self._sorted(stream, lambda: size)
        if room is None or room.numel() < size:
            room = _runtime.room(size, self.device)
        touched, known = self._look(stream)
        told, held = SamplesOfGrid(), [room]
        bits = None
        if touched is not None:
            # Even a cache hit must live through submission. Another producer
            # can evict it while ctypes releases the GIL.
            held.append(touched)
            bits = touched.data_ptr()
        if not self.lib.mrlang_cuda_nufft_samples(
            self.handle, ctypes.byref(told), bits, known, stream
        ):
            return None
        if touched is not None and not known:
            self._remember(stream, touched)
        told.grid = room.data_ptr()
        if both:
            told.between = told.grid + grid
        return told, held

    def _size(self, how: _Transform) -> int:
        size = self.lib.mrlang_cuda_nufft_room(self.handle, ctypes.byref(how))
        if size < 0:
            raise RuntimeError(self._error().decode())
        return size

    def _sorted(self, stream: int, size) -> torch.Tensor | None:
        """The samples in order, if they are not or have moved since: the room they
        were sorted in, of ``size()`` bytes or more, where a transform can go on with
        it."""
        if self.private_on != stream:
            self.private_on = None
        if self.version != self.places._version:
            self.private_on = None
            self.release()
            self.version = self.places._version
        if self.lib.mrlang_cuda_nufft_planned(self.handle):
            return None

        def plan(room):
            kept = self.lib.mrlang_cuda_nufft_plan(self.handle, room, stream)
            if kept < 0:
                raise RuntimeError(self._error().decode())
            return bool(kept)

        if plan(None):
            self.radians = self._room()
            plan(self.radians.data_ptr())
            return None
        # The coordinates lie where the fine grid comes to lie: beside it they were
        # the peak (12 bytes a sample).
        self.radians = None
        room = max(size(), 4 * self.places.numel())
        room = _runtime.room(room, self.device)
        plan(room.data_ptr())
        return room

    def _room(self) -> torch.Tensor:
        """For the coordinates as cuFINUFFT sorts them, an axis after the other."""
        return torch.empty_like(self.places)

    def release(self) -> None:
        if self.kind == "cuda":
            self.lib.mrlang_cuda_nufft_release(self.handle)
            self.radians = None
            with _SEEN:
                self.touched = self.seen_on = None

    def take(self, other: _Points) -> int:
        """Take the plans of ``other``, pointed at these samples: the number
        handed over, 0 where the two are not made alike (bartorch's
        ``side_retarget``, src/csrc/substitute/nufft_finufft.c)."""
        take = getattr(self.lib, f"mrlang_{self.kind}_nufft_take")
        if other.lib is not self.lib:
            return 0
        if self.kind == "cuda":
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream().cuda_stream
                room = self._room()
                self.private_on = other.private_on = None
                taken = take(self.handle, other.handle, room.data_ptr(), stream)
                if taken:
                    # Kept where cuFINUFFT goes on reading it.
                    kept = self.lib.mrlang_cuda_nufft_plan(self.handle, None, stream)
                    self.radians, other.radians = room if kept else None, None
                    with _SEEN:
                        self.touched = self.seen_on = None
                        other.touched = other.seen_on = None
                return int(taken)
        return int(take(self.handle, other.handle))


def _agrees_on_card(target, source) -> bool:
    # Equal int32 views compare even signed zeros bit for bit. Never
    # synchronize a capture or infer ownership from a reused address.
    if source.private_on is None or source.private_on != target.private_on:
        return False
    with torch.cuda.device(target.device):
        return (
            not torch.cuda.is_current_stream_capturing()
            and torch.cuda.current_stream().cuda_stream == source.private_on
            and source.version == source.places._version
            and torch.equal(
                source.places.view(torch.int32), target.places.view(torch.int32)
            )
        )


def reuse_points(previous, fresh) -> tuple:
    """Keep immutable NUFFT geometry through a renewal of the same operator.

    Only library-owned pure leaves of the old product can donate. The
    candidate is already prepared in the new description. It has no plan
    yet, so the comparison transiently costs the usual coordinate arrays,
    never a second plan. A donor remains valid for other branches.
    """
    from ._linop import _Compose

    if type(previous) not in (NUFFT, _Compose):
        return ()
    old = previous.factors if type(previous) is _Compose else (previous,)
    new = fresh.factors if type(fresh) is _Compose else (fresh,)
    by_input = {}
    for part in old:
        if type(part) is NUFFT:
            points = part._points
            by_input.setdefault(id(points.given[0]), []).append(points)
    if not by_input:
        return ()
    report = []
    for part in new:
        if type(part) is not NUFFT:
            continue
        target = part._points
        t = target.given[0]
        if (
            type(t) not in (torch.Tensor, torch.nn.Parameter)
            or t.requires_grad
            or t.is_inference()
        ):
            continue
        matches = getattr(target.lib, f"mrlang_{target.kind}_nufft_matches", None)
        reason = "trajectory replaced"
        for source in by_input.get(id(t), ()):
            if source is target:
                reason = "already shared"
                break
            if source.lib is not target.lib or not matches:
                reason = "backend"
            elif source.given[1:] != target.given[1:]:
                reason = "grid or accuracy"
            elif not matches(target.handle, source.handle):
                reason = "different coordinates, workers or plan unavailable"
            elif target.kind == "cuda" and not _agrees_on_card(target, source):
                reason = "borrowed, another stream or changed device coordinates"
            else:
                part._points = source
                reason = "plan reused"
                break
        report.append((reason, target.count * 4 * len(part.spatial)))
    return tuple(report)


class _Centred:
    """The fine grid of samples as a centred FFT has it, k = 0 in its middle: ``fine``,
    its size, (z, y, x); ``kernel``, the transform of what spreads them, along each axis
    at 0, 1, ... steps from the middle; ``told``, how they are read and spread, for as
    long as ``points`` lives."""

    def __init__(self, points: _Points) -> None:
        spatial, self.told = points.given[1], SamplesOfGrid()
        if points.kind == "cuda":  # told how before each run (``_Points.ready``)
            self.fine, lines = points._framed()
            # cuFINUFFT's have signs in them that take k = 0 to the middle of the grid,
            # where a centred transform has it already.
            steps = [torch.arange(len(line), device=line.device) for line in lines]
            pairs = zip(lines, steps, strict=True)
            self.kernel = [line * (1 - 2 * (i % 2)) for line, i in pairs]
            return
        sizes = [n // 2 + 1 for n in spatial]
        lines, told = torch.empty(sum(sizes)), ctypes.byref(self.told)
        if points.lib.mrlang_cpu_nufft_samples(points.handle, told, lines.data_ptr()):
            raise RuntimeError(points._error().decode())
        self.fine = tuple(self.told.size)[-len(spatial) :]
        self.kernel = lines.split(sizes)


def _basis_is_real(basis: torch.Tensor) -> bool:
    """Whether a basis leaves the function A^H A convolves with real.

    bartorch's ``basis_is_real`` (src/csrc/substitute/nufft_finufft.c), with
    its conditions: ``U^H diag(m) U`` is real when ``U`` is, and a basis that
    is real once turned through a single angle is as good, because the angle
    cancels (here: an angle for each sample of the basis, which is all the
    products need).  The angle is half the argument of the sum of the squares; what
    the turn leaves in the imaginary part is held against single precision
    (100 epsilon), since a basis computed in floats keeps that much there.
    """
    if not basis.is_complex():
        return True
    # The angle may differ from one sample to the next (a phase per frame
    # common to the coefficients): the function is made of the products
    # conj(B[a, t]) B[b, t], in which the angle of t cancels all the same.
    host = basis.detach().to("cpu", torch.complex128).reshape(basis.shape[0], -1)
    squares = (host * host).sum(0)
    energy = float((host.real**2 + host.imag**2).sum())
    size = squares.abs()
    turn = torch.where(size > 0, squares / size.clamp_min(1e-300), 1.0).sqrt().conj()
    left = float(((host * turn).imag ** 2).sum())
    noise = 100.0 * torch.finfo(torch.float32).eps
    return energy == 0.0 or left <= noise * noise * energy


def _folds(nufft, lengths, whole=None) -> int:
    """The number of axes (the first of ``lengths``) whose two parities are
    gridded apart when a Toeplitz function is made (``cost::folds``); ``FOLDS``
    decides by hand."""
    from . import _stream

    if FOLDS is not None:
        return min(FOLDS, len(lengths))
    up = 2.0 * _psf_settings(nufft)[1]
    samples = nufft.traj.numel() // nufft.traj.shape[-1]
    budget = _stream.available(nufft.traj.device)
    sizes = tuple(nufft.spatial), tuple(lengths), tuple(whole or ())
    return extension().folds(*sizes, up, samples, budget)


def _entries(basis: torch.Tensor | None, energy: torch.Tensor):
    """The weights the functions of A^H A are gridded with, for ``energy`` at the
    samples: ``(weights, entries)``, each entry ``(place, read)``, its place in the
    packed upper triangle (0 without a basis) and the part of the result it is.

    The function of a pair of coefficients is real where its weights are, so two
    such functions are made at a time, as the real and the imaginary part of one:
    with four coefficients of a real basis 5 griddings and transforms, not 10."""
    count = 1 if basis is None else basis.shape[0]
    frames = () if basis is None else basis.shape[1:]
    energy = energy.reshape(*frames, -1)

    def weights(a: int, b: int, real: bool) -> torch.Tensor:
        if basis is None:
            return energy
        pair = basis[a].conj() * basis[b]
        return energy * (pair.real if real else pair)[..., None]

    every = [(a, b) for b in range(count) for a in range(b + 1)]
    whole = basis is None or _basis_is_real(basis)
    real = [p for p in every if whole or p[0] == p[1]]

    def place(pair) -> int:
        return pair[0] + pair[1] * (pair[1] + 1) // 2

    for two in itertools.zip_longest(real[::2], real[1::2]):
        w = [weights(*pair, True) for pair in two if pair is not None]
        w = torch.complex(w[0], w[1] if len(w) == 2 else torch.zeros_like(w[0]))
        reads = (lambda t: t.real), (lambda t: t.imag)
        yield w, [(place(p), f) for p, f in zip(two, reads, strict=True) if p]
    for pair in every:
        if pair not in real:
            yield weights(*pair, False).contiguous(), [(place(pair), lambda t: t)]


def _into(dst: torch.Tensor, value: torch.Tensor) -> None:
    """``value`` into ``dst``.  From a card into host memory of another
    type (a bfloat16 function), the narrowing is done on the card first:
    PyTorch would otherwise bring the wide values into a fresh pageable
    array and convert on the CPU, and the page-locked array would not be
    what the card writes to (bartorch ``to_bf16``; fresh host pages were
    0.54 GB/s there)."""
    if value.device != dst.device and value.dtype != dst.dtype:
        value = value.to(dst.dtype)
    dst.copy_(value)


#: With ``compress=True``: how far beyond the samples the function of A^H A on the
#: zero-filled grid is kept, in cells of the image's grid.  Radial and spiral samples,
#: 32^3 and 64^3, one and four coefficients, 15 steps of conjugate gradients against
#: those with the whole function: 5e-4 to 2e-3 off with samples weighted for their
#: density, 2e-5 without weights (6e-3 for a spiral with few samples); with 2 cells up
#: to 1e-2, with one 6e-2.  Four are 57 % of the function at 256^3, two 55 %.
REACH = 4.0


class _Cut:
    """What ``compress=True`` keeps of the function on the zero-filled grid
    ``long``, a run of every line for each of its units (``every``: their parities along
    the first axes).  False where the function is kept whole."""

    def __init__(self, op: NUFFT, long, every=((),)) -> None:
        splits = len(every[0])
        self.part, self.tables = op._kept_of_lines(long), {}
        if not self or splits == len(op.spatial):  # no axis is zero-filled
            self.part = 1.0
            return
        first, length = op._reached_lines(tuple(long))
        for bits in every:
            own = first, length
            for axis, bit in enumerate(bits):
                own = tuple(
                    t[(slice(None),) * axis + (slice(bit, None, 2),)] for t in own
                )
            self.tables[bits] = run_places(*own)
        self.size = max(int(self._kept(t)) for t in self.tables.values())
        ball = math.pi / 6 * math.prod(1 + 2 * REACH / n for n in op.spatial)
        if self.part < 0.8 * ball:
            warnings.warn(
                f"compress=True keeps {100 * self.part:.0f} % of the function; "
                f"samples in all directions would need {100 * ball:.0f} %. Where they "
                "leave part of k-space empty, A^H A is no longer positive without what "
                "is left out, and a solve without a prior or lam can diverge",
                stacklevel=2,
            )
        self.all = self.left = 0.0

    def __bool__(self) -> bool:
        return self.part < 1.0

    @staticmethod
    def _kept(table: torch.Tensor) -> torch.Tensor:
        return table[..., 1].bitwise_right_shift(16).sum()

    def shape(self) -> tuple[int, ...]:
        return (self.size,) if self else ()

    def table(self, bits=()) -> dict:
        return dict(places=self.tables[tuple(bits)], runs=True) if self else {}

    def __call__(self, whole: torch.Tensor, entry: int, bits=()) -> torch.Tensor:
        """An entry of the packed matrix, what is kept of it."""
        kept = keep_runs(whole, self.tables[tuple(bits)])
        # The lower triangle is not there: entry e is (i, j), i + j (j + 1) / 2.
        j = (math.isqrt(8 * entry + 1) - 1) // 2
        twice = 1 if entry == j + j * (j + 1) // 2 else 2
        energy = [
            twice * sum(float(p.abs().float().square().sum()) for p in t.split(1 << 24))
            for t in (whole.reshape(-1), kept)
        ]
        self.all += energy[0]
        self.left += max(energy[0] - energy[1], 0.0)
        return kept

    def why(self) -> str:
        if not self:
            return ""
        return (
            f"; {100 * self.part:.0f} % of the function is kept, of each line what the "
            f"samples reach and {REACH:g} cells more: what is left out has "
            f"{100 * math.sqrt(self.left / self.all):.2g} % of its norm, the most "
            "A^H A is off by, on noise"
        )


class _LaterPoints:
    """A plan made when it is first run."""

    def __init__(self, make) -> None:
        self.make, self.plan = make, None

    def run(self, *args) -> None:
        if self.plan is None:
            self.plan, self.make = self.make(), None
        self.plan.run(*args)


class _Ramp(Diagonal):
    """A linear phase along one axis: its values along that axis, broadcast
    by the kernel over the axes after it."""

    def __init__(self, ramp: torch.Tensor, shape: Sequence[int]) -> None:
        self._shared = tuple(range(1, ramp.dim()))
        super().__init__(ramp, shape)


class _Crossing:
    """Units of a function kept in host memory, brought to the device one
    at a time: bartorch's ``psf_host`` and ``psf_slot``
    (src/csrc/substitute/nufft_finufft.c).  ``host`` holds the units side
    by side, page-locked where there is a card; ``slots`` are one or two arrays
    of one unit each on the device, made once and written into thereafter
    (``open_slots``).  ``run`` goes through them (``Walk``,
    runtime/python/walk.h): the next unit crosses on a stream of its own into
    the slot the unit before last released, while this one is used.  Without such
    a stream it is an ordinary copy into one slot.

    A unit is one frequency set for the generated set kernels and the two
    sets of a pair for the pair kernels.  ``state`` is shared by the
    operators that read the same function.
    """

    def __init__(self, host: torch.Tensor, device: torch.device, state: dict) -> None:
        self.host, self.device, self.state = host, device, state
        from . import _runtime, _stream

        st = state
        cuda = device.type == "cuda"
        two = cuda and _stream._SETTINGS.get().streams != 1 and host.is_pinned()
        solve = _stream.alone(device) if two else None
        # Settled once: how much is free is a question to the driver, on every pass.
        ask = two and ("slots" not in st or st.get("lent"))
        count = _opened(host, device, st, solve is not None) if ask else 1
        if "slots" not in st or (st.get("lent") and len(st["slots"]) < count):
            # Another beside the one there is: the kernels that read that one keep it.
            slots = st.get("slots", [])
            st["slots"] = slots + [
                torch.empty(host.shape[1:], dtype=host.dtype, device=device)
                for _ in range(count - len(slots))
            ]
            if count > 1 and st.get("lent"):
                mine = "slots", "walk", "terms"
                solve.lent.append(lambda: [st.pop(name, None) for name in mine])
            st["stream"] = copies = torch.cuda.Stream(device) if two else None
            # The kernels read a unit in their middle passes only, and may wait there.
            st["walk"] = extension().Walk(
                len(host),
                1,
                len(host),
                False,
                len(st["slots"]),
                copies.cuda_stream if two else None,
                _stream._driver() if cuda else (),
                _runtime.lines_between() if two else (),
            )

    @property
    def slots(self) -> list[torch.Tensor]:
        return self.state["slots"]

    def run(self, x: torch.Tensor, into, launches: list, unit) -> torch.Tensor:
        """The sum over the units for ``x``, made in ``into`` if that can be:
        ``launches[k]`` runs unit ``k``, or else ``unit(k, x, out, add)``."""

        if into is not None and (into.dtype != x.dtype or not into.is_contiguous()):
            into = None
        places = tuple((slot[None],) for slot in self.slots)
        given = x, None, None, into, False, (self.host,), places, launches, unit, 0
        if self.device.type != "cuda":
            return self.state["walk"].run(*given, None)
        with torch.cuda.device(self.device):
            main = torch.cuda.current_stream(self.device).cuda_stream
            return self.state["walk"].run(*given, main)


class _SetWalk(LinearOperator):
    """The Toeplitz normal operator with its function kept off the card and
    brought over a frequency set at a time.

    bartorch's streamed sets (src/csrc/substitute/nufft_finufft.c), as
    ``_Crossing`` says.

    To the algebra this is one operator, not a sum: its terms read the
    slots, so they only make sense walked in order here.
    """

    _native = True
    _into = True  # writes where it is told to, if its first unit can
    _sets = True  # coil maps around it go into every set: _linop._product
    _stays = True

    def __init__(self, shape, host, makers, device, around=None, state=None):
        self.ishape = self.oshape = tuple(shape)
        self.host, self.makers, self.device = host, makers, device
        self.around = around
        #: Shared with the copies that have coil maps around them.
        self.state = state if state is not None else {}

    @property
    def H(self) -> LinearOperator:
        return self  # A^H A, and R^H A^H A R

    def _around(self, left, right) -> LinearOperator:
        if self.around is not None:
            left, right = left @ self.around[0], self.around[1] @ right
        return _SetWalk(
            right.ishape, self.host, self.makers, self.device, (left, right), self.state
        )

    def _to_come(self, alone: bool) -> int:
        return _to_come(self.host, self.device, self.state, alone)

    def _slots(self) -> list[torch.Tensor]:
        return _Crossing(self.host, self.device, self.state).slots

    @property
    def terms(self):
        """The sets, each reading the slot it is brought into."""
        return self._known()[0]

    def _known(self) -> tuple[list, list, list]:
        """``terms``; what runs each once it has run whole; what those point into."""
        slots = self._slots()
        # With the slots they read, so that nothing keeps those alive.
        kept = self.state.get("terms")
        if kept is None or kept[0] is not slots:
            kept = self.state["terms"] = slots, weakref.WeakKeyDictionary()
        if self not in kept[1]:
            terms = []
            for i, make in enumerate(self.makers):
                slot = slots[i % len(slots)]
                term = make(slot)
                # Another unit is in the slot by the time the kernels run, or none yet:
                # nothing may be decided by the values that are there now.
                for f in term._factors():
                    f = f.op if isinstance(f, _Adjoint) else f
                    w = vars(f).get("weights")
                    if torch.is_tensor(w) and w.data_ptr() == slot.data_ptr():
                        f._refilled = True
                if self.around is not None:
                    term = self.around[0] @ term @ self.around[1]
                terms.append((1.0, term))
            none = [None] * len(terms)
            kept[1][self] = terms, none, [*none]
        return kept[1][self]

    def _name(self) -> str:
        return f"{len(self.makers)} sets streamed: {self.terms[0][1]._name()}"

    @property
    def _label(self) -> str:
        """What the plan says of this step: where the function is."""
        slots = self._slots()
        mib = 1.0 / 2**20
        one = slots[0].numel() * slots[0].element_size()
        how = (
            "the next set crosses on a second stream while this one runs"
            if self.state["stream"] is not None
            else "one set copied at a time"
        )
        return (
            f"function of {len(self.makers)} sets in host memory, "
            f"{len(self.makers) * one * mib:.1f} MiB as {str(self.host.dtype)[6:]}; "
            f"{len(slots)} slot{'s' if len(slots) > 1 else ''} of {one * mib:.1f} MiB "
            f"on {self.device.type}; {how}"
        )

    def _apply_native(self, x: torch.Tensor, into=None) -> torch.Tensor:
        from ._apply import _run, again

        if x.device != self.device:
            raise ValueError(
                f"this operator was built for {self.device}, the input is on {x.device}"
            )
        terms, launches, made = self._known()

        def unit(k: int, x, out, add: bool):
            # In slabs of the coils, each adds into the answer where it can.
            y = _run(terms[k][1], x, out=out, add=add)
            if found := again(terms[k][1], x):
                launches[k], made[k] = found
            return y

        # What was seen of one run says nothing of units, all of one size, that now go
        # in slabs, as in a solve that keeps a part of the budget for itself.
        known = launches if again(terms[0][1], x) else [None] * len(terms)
        return _Crossing(self.host, self.device, self.state).run(x, into, known, unit)


#: The Toeplitz normals alive now, by what they were made from.
_FUNCTIONS: dict = {}
#: Each frequency set made at the image's size (bartorch psf_decomposed);
#: False makes the doubled grid and cuts it, for tests.
BY_SET = True
#: Slots a streamed function crosses through; None: two while a slot is
#: within a sixth of the budget (a sixteenth left the pairs at 256^3 with
#: one under 8 GB: 166 against 119 ms for 0.6 GiB), else one.
#: bartorch has one (its second
#: cost 6 % of the memory for 6 % of the time there, d44b5d3c5); on the A40
#: at rank 4 one slot was 17 % slower at 192^3 and 40 % at 256^3 for 14 to
#: 16 % of the memory, since every crossing then waits for the unit before.
SLOTS = None


class _Convolution:
    """The factors on either side of a function on a grid, as the compiler's
    rule names them: the same transform and zero-filling for every unit, and a
    phase of its own for each."""

    def __init__(self, nufft: NUFFT, full: tuple, names: list) -> None:
        from ._rewrite import FILL, FOURIER

        self.image, self.spatial = nufft.ishape, nufft.spatial
        self.device = nufft.traj.device
        axes = tuple(range(len(full) - len(self.spatial), len(full)))
        self.shared, self.phases = [], []
        for what, value in names:
            if what == FOURIER:
                self.centred = bool(value)
                self.shared.append(FFT(full, axes=axes, centred=self.centred))
            elif what == FILL:
                pad = Pad(self.image, full, corner=bool(value))
                pad._alike = Pad, self.image, full, pad.corner
                self.shared.append(pad)
            else:
                self.phases.append(value)

    def _phase(self, axis: int, bit: int) -> _Ramp:
        """A ramp, kept as that: an array per axis, not a volume per set
        (bartorch computes it where it is applied)."""
        n = self.spatial[axis]
        r = torch.arange(n, device=self.device, dtype=torch.float32)
        if self.centred:
            r -= n // 2
        ramp = torch.polar(torch.ones_like(r), -math.pi * bit * r / n)
        new = _Ramp(ramp.reshape(n, *(1,) * (len(self.spatial) - 1 - axis)), self.image)
        new._alike = _Ramp, self.image, axis, bit, self.centred, self.device
        return new

    def right(self, bits) -> tuple[LinearOperator, ...]:
        """The factors applied before the function of the unit ``bits``, which
        has a parity for each of the first axes, or for all."""
        return (*self.shared, *(self._phase(a, bits[a]) for a in self.phases))

    def __call__(self, bits, middle: LinearOperator) -> LinearOperator:
        right = self.right(bits)
        return _product([*(f.H for f in reversed(right)), middle, *right])


def _around(middle) -> LinearOperator:
    """The convolution whose function ``middle`` is, where it knows the
    transform and the zero-filling beside it; else ``middle`` itself."""
    if "_sides" not in middle.__dict__:
        return middle
    right = middle._sides
    N = _product([*(f.H for f in reversed(right)), middle, *right])
    N._middle = middle
    return N


def _opened(host: torch.Tensor, device: torch.device, state: dict, alone: bool) -> int:
    """How many slots the units in ``host`` get.  ``wanted``: what the schedule counted
    on.  ``lent``: more than one is for a solver that has the card for itself, and goes
    back when it ends."""
    if len(host) < 2 or (state.get("lent") and not alone and SLOTS is None):
        return 1
    one = host[0].numel() * host.element_size()
    return SLOTS or state.get("wanted") or _slots(one, device)


def _to_come(host: torch.Tensor, device: torch.device, state: dict, alone: bool) -> int:
    """The bytes on a card that the units in ``host`` will take when first used.  Of a
    budget set by hand they take those of the slots that are there already too: only
    what is free is less by them."""
    from . import _stream

    if device.type != "cuda":
        return 0
    more = _opened(host, device, state, alone)
    if not _stream.by_hand(device):
        more -= len(state.get("slots", ()))
    return max(more, 0) * host[0].numel() * host.element_size()


def _slots(slot: int, device: torch.device) -> int:
    """How many units of a function kept on the host, ``slot`` bytes each, a
    card holds at a time (``cost::slots``)."""
    if SLOTS is not None:
        return SLOTS
    from . import _stream

    return extension().slots(slot, _stream.available(device))


#: The number of axes folded while a function is made; None: from memory.
FOLDS = None
#: The plan a function is made with; None: the operator's own tolerance
#: and upsampling, as bartorch makes its sets (``psf_conf`` in
#: src/csrc/substitute/psf.c).  A tighter function buys nothing while A^H y
#: is made at the operator's tolerance (audit, 2026-12-23: CG against an
#: all-tight solve differs 6.3e-2 with a function at 1e-6 and 6.4e-2 at
#: 1e-3), and costs twice the time and four times the fine grid (cloud CPU,
#: 96^3, rank 4: 5.5 s against 2.4 s).
PSF_TOLERANCE = None
PSF_UPSAMPLING = None


def _psf_settings(nufft) -> tuple[float, float]:
    # No tighter than the defaults unless asked: a function at 1e-6 against
    # 1e-3 costs twice the time (solver thread, 128^3, rank 4: 17.2 s against
    # 9.2 s) for an image error of 2e-5 against 6e-5.  A looser operator's
    # is followed (bartorch ``psf_conf``).
    tolerance = max(nufft.tolerance, TOLERANCE)
    upsampling = nufft.upsampling if nufft.tolerance >= TOLERANCE else UPSAMPLING
    asked = getattr(nufft, "psf_tolerance", None), getattr(
        nufft, "psf_upsampling", None
    )
    if asked[0] is not None:
        tolerance = asked[0]
    if asked[1] is not None:
        upsampling = asked[1]
    elif tolerance < 1e-4:
        # At 1.25 the error grows again below 1e-4 (8e-3 at 1e-5).
        upsampling = 2.0
    if upsampling <= 1.0:
        upsampling = 2.0
    if PSF_TOLERANCE is not None:
        tolerance = PSF_TOLERANCE
    if PSF_UPSAMPLING is not None:
        upsampling = PSF_UPSAMPLING
    return tolerance, upsampling


def _digest(t: torch.Tensor) -> tuple:
    data = t.detach().resolve_conj().cpu().contiguous()
    raw = torch.view_as_real(data) if data.is_complex() else data
    # The tensor's own memory, read without NumPy, which mrlang does not need.
    size = raw.numel() * raw.element_size()
    held = (ctypes.c_char * size).from_address(raw.data_ptr()) if size else b""
    return (
        tuple(t.shape),
        str(t.dtype),
        hashlib.blake2b(held, digest_size=16).digest(),
    )


class NUFFT(LinearOperator):
    """Image to non-Cartesian k-space samples.

    ``y_j = 1/sqrt(voxels) * w_j * sum_r x[r] exp(-2 pi i k_j . r / N)`` with
    ``r`` centered, as BART's and bartorch's ``nufft``.

    Parameters
    ----------
    traj : tensor ``(*samples, ndim)``
        Trajectory in grid units (``kx, ky[, kz]``, each within ``-N/2 .. N/2``).
    image_shape : ``(*batch, [z,] y, x)``
        Leading batch axes (coils, frames) share the trajectory and are
        transformed together.
    weights : real or complex tensor broadcasting over ``samples``, optional
        Applied on the forward and conjugated on the adjoint.
    toeplitz : "auto", True, False or a schedule's name
        Apply ``A.N`` (and ``A.H @ A`` inside a product) without gridding: a
        convolution, whose time does not depend on the number of samples but
        whose function has to be made and held.  "auto": in 3-D the one that is
        predicted to be faster, and gridding where they are close.
    psf_tolerance, psf_upsampling : float, optional
        The settings the Toeplitz function is made with: the defaults
        (1e-3, 1.25) unless the operator's are looser; a tighter operator
        does not tighten its function unless asked here.
    tolerance, upsampling : float
        FINUFFT's requested accuracy and oversampling of its fine grid (1.25
        and 2 have the fastest kernels).
    max_batch : int
        CUDA only: how many batch entries share one FFT, which sets the
        size of the fine grid on the card; 0 lets cuFINUFFT choose.
    low_memory : bool
        CUDA only: the Toeplitz function in 16 bits and only where samples
        reach.
    storage : ``torch.float32`` or ``torch.bfloat16``, optional
        Unless ``MRLANG_HALVES=0``, a real function above 16 MiB is
        rounded to bfloat16: on a card always, on a processor with a basis.  That
        halves its memory, and an iteration takes about a tenth less.  ``A.N``
        stays symmetric, but long solves amplify the rounding.  On an A40, radial,
        192^3, 4 coils, rank 4, 5 % noise, 10 and 40 iterations against float32:

        ======================  ==============  ===============  ================
        change in %             image           gradient, data   gradient, weight
        ======================  ==============  ===============  ================
        ``cg``                  0.8 and 1.3     3.8 and 5.9
        ``fista``, wavelet      0.05 and 0.07   0.3 and 2.9      0.02 and 0.2
        ``admm``, TV            0.2 and 0.08    2.2 and 2.0      6.2 and 0.5
        ======================  ==============  ===============  ================

        For gradients closer than that: ``torch.float32``.
    basis : tensor ``(coefficients, frames)`` or ``(coefficients, *samples)``, optional
        The image is then ``(*batch, coefficients, [z,] y, x)`` and the
        trajectory ``(frames, *samples, ndim)``: each frame samples its own
        combination of the coefficient images, ``y[t] = sum_a basis[a, t]
        F_t x[a]``.  Coefficients are transformed one at a time, so samples
        times coefficients are never stored, and the normal operator is a
        matrix per point of the doubled grid, without frames.

    The operator lives where ``traj`` does: FINUFFT on the CPU, cuFINUFFT
    on an NVIDIA card.  ``release()`` frees what cuFINUFFT holds on the card
    between applications.
    """

    _native = True

    def __init__(
        self,
        traj: torch.Tensor,
        image_shape: Sequence[int],
        weights: torch.Tensor | None = None,
        toeplitz: bool | str = "auto",
        tolerance: float = TOLERANCE,
        upsampling: float = UPSAMPLING,
        max_batch: int = 0,
        low_memory: bool = False,
        basis: torch.Tensor | None = None,
        storage: torch.dtype | None = None,
        compress: bool | None = None,
        psf_tolerance: float | None = None,
        psf_upsampling: float | None = None,
    ) -> None:
        ways = ("auto", True, False, "sets", "grid", "lines")
        if toeplitz not in ways:
            raise ValueError(f"toeplitz is one of {', '.join(map(repr, ways))}")
        #: How the Toeplitz function is kept: float32, or ``torch.bfloat16``
        #: for half the memory at a rounding of 2^-9 of each value (bartorch
        #: keeps a streamed function that way: bf16_enabled in
        #: src/csrc/substitute/nufft_finufft.c).  Follows ``low_memory``
        #: unless given.
        if storage not in (None, torch.float32, torch.bfloat16):
            raise ValueError(
                "the Toeplitz function is kept in torch.float32 or torch.bfloat16"
            )
        #: float32 was asked for, so the function is not rounded, whatever its size.
        self._unrounded = storage == torch.float32 or (
            storage is None and not low_memory and not halves()
        )
        if storage is None and low_memory:
            storage = torch.bfloat16
        self.storage = None if self._unrounded else storage
        #: Whether a subspace function is kept only where the samples reach
        #: (bartorch's ``compress_psf``).  What is dropped is small but not
        #: zero: measured here on radial samples it costs 0.3 to 0.9 % of
        #: A^H A on an image that fills the field of view to its edges, and
        #: 1e-8 on one that does not.  So it follows ``low_memory`` unless
        #: given, where bartorch has it on throughout.
        self.compress = bool(low_memory) if compress is None else bool(compress)
        #: The same for the function on the zero-filled grid, a run of every line
        #: (``_reached_lines``): only where it is asked for by name.
        #: Not for a solve that nothing regularizes with samples that miss part of
        #: k-space: without what is left out A^H A has negative eigenvalues there, and
        #: conjugate gradients can diverge (32^3, a half sphere: the image was lost).
        self._by_lines = bool(compress)
        ndim = traj.shape[-1]
        if ndim not in (1, 2, 3) or len(image_shape) < ndim:
            raise ValueError(
                f"a trajectory {tuple(traj.shape)} does not sample an image of shape {tuple(image_shape)}"  # noqa: E501
            )
        #: What a derivative was asked for of: trajectory, weights, basis.
        given = (traj, weights, basis)
        if any(_weight_derivative(v) for v in given if v is not None):
            self._live = given
            traj, weights, basis = (v if v is None else constant(v) for v in given)
        self.traj = traj
        self.spatial = tuple(image_shape[-ndim:])
        #: What is transformed together; with a basis, one coefficient of it.
        self.batch = tuple(image_shape[:-ndim])
        self.samples = tuple(traj.shape[:-1])
        # Preserve parameter domains for explicit sensitivities. The kernel
        # reads expanded and scaled complex weights even for a real scalar.
        self._sample_parameter = (
            None if weights is None else (tuple(weights.shape), weights.dtype)
        )
        self._basis_dtype = None if basis is None else basis.dtype
        self.basis = None
        if basis is not None:
            # Along the frames, or along more of the samples' axes, down to
            # every sample: time segments of the readout are such a basis
            # (bartorch `_SegmentedSense`, src/bartorch/linop/_mri.py).
            along = tuple(basis.shape[1:])
            if (
                basis.dim() < 2
                or not self.batch
                or self.batch[-1] != basis.shape[0]
                or self.samples[: len(along)] != along
            ):
                raise ValueError(
                    f"a basis {tuple(basis.shape)} is (coefficients, frames) or (coefficients, "  # noqa: E501
                    f"*samples) for an image (.., coefficients, *spatial) and a trajectory "  # noqa: E501
                    f"(frames, .., ndim), not {tuple(image_shape)} and {tuple(traj.shape)}"  # noqa: E501
                )
            self.batch = self.batch[:-1]
            self.basis = basis.to(
                traj.device, torch.complex64 if basis.is_complex() else torch.float32
            )
        self.ishape = tuple(image_shape)
        self.oshape = (*self.batch, *self.samples)  # frames are samples of a basis
        self.toeplitz = True if toeplitz == "auto" else toeplitz
        #: As it was given: "auto" leaves it to ``_grids``.
        self.asked = toeplitz
        #: Whether the sets' function is streamed from the host: None, on a card.
        self._stream_sets: bool | None = None
        #: The zero-filled convolution with its leading axes split by
        #: parity: 0 is every set at once, 3 the eight sets, 1 and 2 units
        #: of four and of two sets whose shared axes are zero-filled.
        self._splits = 0
        self.tolerance, self.upsampling = tolerance, upsampling
        self.psf_tolerance, self.psf_upsampling = psf_tolerance, psf_upsampling
        self.adjoint = False
        scale = 1.0 / math.sqrt(math.prod(self.spatial))
        if weights is None:
            self.weights = None
            self._scale = scale
        else:
            self.weights = (
                torch.broadcast_to(weights, self.samples).to(
                    traj.device, torch.complex64
                )
                * scale
            ).contiguous()
            self._scale = None
        self.max_batch, self.low_memory = max_batch, low_memory
        with outside_transforms():
            self._points = _Points(
                traj, self.spatial, tolerance, upsampling, max_batch, low_memory
            )

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _between(self, weights: LinearOperator) -> torch.Tensor | None:
        """Weights of the output as numbers from zero up for every sample, alike for all
        that is transformed; None where they are not."""
        w = as_given(weights)
        if w.is_complex():
            return None
        w = w.reshape((1,) * (len(self.oshape) - w.dim()) + w.shape)
        w = _once(w.expand(self.oshape))
        lead = len(self.batch)
        if any(n != 1 for n in w.shape[:lead]) or bool((w < 0).any()):
            return None
        return w.reshape(w.shape[lead:]).expand(self.samples)

    def _takes(self, weights: LinearOperator) -> bool:
        if self.adjoint or live(self) or "_partitions" in self.__dict__:
            return False
        return self._between(weights) is not None

    def _taken(self, weights: LinearOperator) -> LinearOperator:
        root = self._between(weights).to(self.traj.device, torch.float32).sqrt()
        if self.weights is not None:
            root = root * self.weights * math.sqrt(math.prod(self.spatial))
        return self._weighted(root).N

    #: ``weights`` are what was given times a number: ``_restated``.
    _learns = "traj", "", "basis"

    def _restated(self) -> None:
        given = self.__dict__.get("_live", (None, None))[1]
        if given is not None:
            scale = 1.0 / math.sqrt(math.prod(self.spatial))
            now = given.detach().to(self.weights.dtype).expand(self.weights.shape)
            self.weights.data = (now * scale).contiguous()
        with outside_transforms():
            self._points = type(self._points)(self.traj, *self._points.given[1:])

    def _weighted(self, weights: torch.Tensor, shape=None, basis=None) -> NUFFT:
        """The same transform with other weights, and another basis for ``shape``."""
        return NUFFT(
            self.traj,
            self.ishape if shape is None else shape,
            weights=weights,
            toeplitz=self.asked,
            tolerance=self.tolerance,
            upsampling=self.upsampling,
            psf_tolerance=self.psf_tolerance,
            psf_upsampling=self.psf_upsampling,
            max_batch=self.max_batch,
            low_memory=self.low_memory,
            compress=self.compress,
            basis=self.basis if basis is None else basis,
            storage=torch.float32 if self._unrounded else self.storage,
        )

    def _normal(self) -> LinearOperator:
        if self.adjoint or not self.toeplitz:
            return self._squared()
        if self._grids():
            gridded = self._turned().H  # a copy of its own
            gridded.toeplitz = False
            return gridded._squared()
        if "_partitions" in self.__dict__:  # slices excited together
            from ._encodings import partitions_normal

            return partitions_normal(*self._partitions, self.batch[0])
        # The bare handle, as the sets are made later by functions that hold it.
        with outside_transforms():
            out = bare(self)._toeplitz()
        return remember(out, "product", [bare(self.H), bare(self)])

    def _toeplitz(self) -> LinearOperator:
        """A^H A as a convolution with the point-spread function, on a grid
        of twice the size: no gridding and no samples at run time.

        The function depends on where the samples lie and what they weigh,
        not on the maps or the data, so operators over the same samples
        share it (bartorch keeps the last one made, ``octet_kept`` in
        src/csrc/substitute/nufft_finufft.c).  Here it is shared for as long
        as one of them lives, and goes with the last, as every operator's
        memory does (docs/design/ownership.md)."""
        if "_stack_plane" in self.__dict__:  # a full stack: mr.Sense
            return self._stack_plane._toeplitz()
        if (
            self.basis is not None
            and len(self.basis) == 1
            and len(self.spatial) == 3
            and self.traj.device.type == "cuda"
        ):
            return self._of_one_coefficient()._toeplitz()
        key = self._samples_key()
        if key is not None:
            found = _FUNCTIONS.get(key)
            out = None if found is None else found()
            if out is not None:
                return _around(out)
        try:
            out = self._toeplitz_made()
        finally:
            self.__dict__.pop("_set_plan", {}).clear()
            if self.traj.device.type == "cuda":
                # What making the function used goes back to the card, as
                # bartorch empties its cache there (end of toeplitz_for).
                torch.cuda.empty_cache()
        for f in out._factors():  # as the schedule counted, whatever is free then
            if self._schedule.slots and isinstance(getattr(f, "state", None), dict):
                own = f.state if isinstance(f, _SetWalk) else None
                own = f.state.setdefault("slots_", {}) if own is None else own
                own["wanted"], own["lent"] = self._schedule.slots, self._schedule.lent
        self._count_costs(out)
        if key is not None:
            try:
                # A product comes apart in the one it goes into: what lives on
                # is the function in its middle.
                _FUNCTIONS[key] = weakref.ref(
                    getattr(out, "_middle", out),
                    lambda _, key=key: _FUNCTIONS.pop(key, None),
                )
            except TypeError:  # an operator that takes no weak reference
                pass
        return out

    def _asked(self) -> tuple[tuple, tuple]:
        """What a prediction for gridding goes by: coils, rank and image, and samples of
        a coil, tolerance and upsampling."""
        rank = 1 if self.basis is None else int(self.basis.shape[0])
        up = self.upsampling if self.upsampling > 1.0 else 2.0
        of = math.prod(self.batch), rank, tuple(self.spatial)
        return of, (math.prod(self.samples), self.tolerance, up)

    @property
    def gridded(self):
        """A^H A on a card as a forward and an adjoint transform: its time and memory
        (``_schedules.Schedule``)."""
        from . import _choices, _schedules

        of, asked = self._asked()
        machine = _choices.machine(self.traj.device)
        return _schedules.gridded(machine, *of, *asked)

    def _grids(self) -> bool:
        """Whether A^H A is a forward and an adjoint transform and no convolution:
        where nobody asked for one, and the time predicted for the two
        (``_schedules.gridded``) is less, or close, as the function is the
        largest thing a reconstruction holds.  Not in 2-D, where the function is
        small and those of many frames go into one kernel."""
        from . import _choices, _cost, _schedules, _stream

        device = self.traj.device
        if (
            self.asked != "auto"
            or len(self.spatial) < 3
            or "_stack_plane" in self.__dict__
            or self._part is not None
            or self._stream_sets is not None
            or self._splits
            or any(self._whole_axes())
            or self.low_memory
            or self.storage is not None
        ):
            return False
        of, asked = self._asked()
        taken = self._scheduled()
        if device.type == "cuda":
            both = [self.gridded, taken]
            free = _stream.available(device)
            return _schedules.best(both, free, *of[1:]).name == "gridded"
        by_lines = taken.name == "lines"
        long = _line_lengths(self.spatial, device) if by_lines else self.spatial
        # As on a card, a function may take half of the memory there is.
        grid = long if by_lines else tuple(2 * n for n in self.spatial)
        if not _cost.accepted(
            self._held_whole(grid), 0, _stream.available(device) // 2
        ):
            return True
        return _choices.gridded(*of, tuple(long), *asked)

    def _count_costs(self, out: LinearOperator) -> None:
        """What every schedule this normal operator could have taken on its card is
        predicted to cost, kept with the one that was taken for ``plan()``."""
        if self.traj.device.type != "cuda" or self.toeplitz is not True:
            return
        try:
            out._costs = {"found": self._schedules(), "chosen": self._schedule}
        except AttributeError:
            pass

    def _narrow(self, places: int):
        """The type a real function is kept in: bfloat16 unless asked, once it is
        large enough to matter; on a processor only the one across coefficients.  A
        function asked for tighter than the defaults is not rounded: that alone moves
        A^H A by 1e-3.  4 cores, 6 coils of 96 x 128 x 160, rank 4, A.N with its plan,
        float32 to bfloat16: 773 ms and 697 MiB to 739 and 397, and as fast without
        AVX2 and AVX-512."""
        asked = self.psf_tolerance
        if self._unrounded:
            return None
        if self.storage is not None or (asked is not None and asked < TOLERANCE):
            return self.storage
        if self.basis is None and self.traj.device.type != "cuda":
            return None
        large = extension().narrow(places, 1 if self.basis is None else len(self.basis))
        return torch.bfloat16 if large else None

    def _samples_key(self):
        """What the function is made from, or None where it is not shared
        (samples or weights that are being differentiated)."""
        from . import _stream

        parts = [self.traj, self.weights, self.basis]
        if any(t is not None and t.requires_grad for t in parts):
            return None
        return (
            *(None if t is None else _digest(t) for t in parts),
            self.ishape,
            str(self.traj.device),
            self.toeplitz,
            self.tolerance,
            self.upsampling,
            *_psf_settings(self),
            self.storage,
            self._unrounded,
            self.compress,
            self._by_lines,
            self._stream_sets,
            self._splits,
            self._part,
            self._scale,
            repr(_stream._SETTINGS.get()),
        )

    def _points_on(self, grid: tuple[int, ...]) -> _Points:
        """The samples for the function of A^H A, on a grid that is wider than the
        image along some axes."""
        settings = _psf_settings(self)
        return _Points(self.traj, grid, *settings, span=self.spatial)

    def _of_one_coefficient(self) -> NUFFT:
        """With a basis of one row: the transform without a basis that has the
        same A^H A, the samples weighted by the row's magnitudes.  Its function
        is a real number at each frequency, not a matrix of one entry, whose
        kernels hold as many scratch volumes and lines a block as any matrix's
        (A40, 192^3, 4 coils: 35.0 ms and 1174 MiB, 22.8 and 1120 without).
        On a processor both take the same time."""
        row = self.basis[0].abs()
        row = row.reshape(*row.shape, *(1,) * (len(self.samples) - row.dim()))
        other = object.__new__(NUFFT)
        other.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        other.basis = None
        other.batch = (*self.batch, 1)
        other.oshape = (*other.batch, *self.samples)
        kept = self._scale if self.weights is None else self.weights
        other.weights = (kept * row).expand(self.samples).to(torch.complex64)
        other.weights = other.weights.contiguous()
        other._scale = None
        return other

    def _toeplitz_made(self) -> LinearOperator:
        ndim = len(self.spatial)
        # An axis along which every sample lies on the grid is periodic at
        # the image's own size: it is not doubled, and has one set.
        whole = self._whole_axes()
        taken = self._schedule = self._scheduled()
        by_sets = any(whole) or taken.name != "grid"
        if not by_sets:
            whole = (False,) * ndim
        big = tuple(n if w else 2 * n for n, w in zip(self.spatial, whole, strict=True))
        axes = tuple(range(ndim))
        # The plan for the doubled grid, made when first run: the sets made
        # one at a time never ask for it.
        psf_points = _LaterPoints(lambda: self._points_on(big))
        device = self.traj.device
        if self.weights is None:
            # Like explicit weights below, the native samples use complex64.
            how = {"dtype": torch.float32, "device": device}
            energy = torch.full((self._points.count,), self._scale**2, **how)
        else:
            energy = (self.weights.abs() ** 2).to(torch.float32).reshape(-1)

        def transfer(energy: torch.Tensor) -> torch.Tensor:
            psf = torch.empty(big, dtype=torch.complex64, device=device)
            psf_points.run(True, 1, psf, energy)
            # Lags of -N along an axis are never used by an image of size N;
            # without them the point-spread function of real weights is
            # Hermitian and its transform real, so the transfer function is
            # stored and applied as real numbers: half the memory and half
            # the multiplications.
            for axis in axes:
                if not whole[axis]:
                    psf.select(axis, 0).zero_()
            # One name throughout, so each step's input is dropped as soon
            # as its output exists: at most two doubled grids at a time.
            psf = torch.fft.ifftshift(psf, dim=axes)
            psf = torch.fft.fftn(psf, dim=axes)
            return torch.fft.fftshift(psf, dim=axes)

        if self._part is not None or taken.name == "lines":
            return self._zero_filled(psf_points, energy, big, whole)
        if not by_sets:
            return self._on_the_doubled_grid(transfer, energy, big)
        # The doubled grid is never transformed.  Its frequencies fall into
        # 2^d sets, even and odd along each axis, and each set is a transform
        # at the image's own size of the image under a linear phase: BART's
        # low-memory Toeplitz (linear phases, src/noncart/nufft.c) and what
        # bartorch walks a set at a time (coset_shift and coset_normal in
        # src/csrc/substitute/nufft_finufft.c).  The work is the same, the
        # intermediate is the size of the image instead of 2^d times it.
        lead = len(self.ishape) - ndim
        parity = [not w for w in whole]
        phased = self._convolution(self.ishape, parity, whole, centred=True)

        def restricted(T, bits) -> torch.Tensor:
            """The part of a function on the doubled grid a set reads."""
            if isinstance(T, list):
                made = set_function(T, bits)
                return (made.real if T[1] else made).contiguous()
            for axis, (n, bit) in enumerate(zip(self.spatial, bits, strict=True)):
                if whole[axis]:
                    continue
                index = (torch.arange(n, device=device) * 2 + n % 2 + bit) % (2 * n)
                T = T.index_select(T.dim() - ndim + axis, index)
            return (T / 2 ** (ndim - sum(whole))).contiguous()

        # A set made on its own, at the image's size: the doubled grid is
        # never made, nor the plan and fine grid for it (eight times the
        # image's).  BART's and bartorch's decomposed function
        # (``psf_decomposed`` in src/csrc/substitute/psf.c): the lags m and
        # m - n fold onto one, which is a cosine on the samples' weights;
        # the set's shift is a linear phase on the transform's output.  The
        # real part takes lag -n and +n by halves, where the doubled grid
        # dropped the one: neither is ever used by an image of n.
        by_set = all(w or n % 2 == 0 for n, w in zip(self.spatial, whole, strict=True))
        # Emptied when the function is made (``_toeplitz``): the plan and
        # the positions do not outlive that.
        small = self.__dict__.setdefault("_set_plan", {})

        # How many axes are folded: every folded axis halves the plan's
        # fine grid and doubles the number of griddings (2^folds for all
        # the sets, against one on the doubled grid).  Time is the same in
        # the transforms and grows with the griddings, so: as few folds as
        # leave the fine grid within a quarter of the budget.
        free_axes = [a for a in range(ndim) if not whole[a]]
        folds = _folds(self, [self.spatial[a] for a in free_axes], whole)
        folded = free_axes[:folds]
        rest = free_axes[folds:]

        def part_function(e: torch.Tensor, head) -> torch.Tensor:
            """The function for the parities ``head`` of the folded axes,
            at the image's length along them and on the doubled grid along
            the rest."""
            if "points" not in small:
                grid = tuple(
                    2 * n if a in rest else n for a, n in enumerate(self.spatial)
                )
                small["points"] = self._points_on(grid)
                small["k"] = self.traj.detach().reshape(-1, ndim)
                small["grid"] = grid
            k = small["k"]
            w = e.reshape(-1).clone()
            for axis, bit in zip(folded, head, strict=True):
                w *= torch.cos(math.pi * (k[:, ndim - 1 - axis] - 0.5 * bit))
            g = torch.empty(small["grid"], dtype=torch.complex64, device=device)
            small["points"].run(True, 1, g, w.contiguous())
            del w
            for axis, bit in zip(folded, head, strict=True):
                n = self.spatial[axis]
                r = torch.arange(n, device=device, dtype=torch.float32) - n // 2
                turn = torch.polar(torch.ones_like(r), -math.pi * bit * r / n)
                g *= turn.reshape(n, *(1,) * (ndim - 1 - axis))
            for axis in rest:
                g.select(axis, 0).zero_()  # the lag -n, as on the doubled grid
            g = torch.fft.ifftshift(g, dim=axes)
            g = torch.fft.fftn(g, dim=axes)
            g = torch.fft.fftshift(g, dim=axes)
            for axis in folded:
                n = self.spatial[axis]
                sign = 1.0 - 2.0 * ((torch.arange(n, device=device) - n // 2) % 2)
                g *= sign.reshape(n, *(1,) * (ndim - 1 - axis))
            return g

        def set_function(T: list, bits) -> torch.Tensor:
            # T: [weights, real, parities made, what was made for them];
            # the sets come with the first axes' parities slowest, so one
            # making serves all the sets that share them.
            head = tuple(bits[a] for a in folded)
            if T[2] != head:
                T[3] = None
                T[3] = part_function(T[0], head)
                T[2] = head
            out = T[3]
            for axis in rest:
                n = self.spatial[axis]
                index = (torch.arange(n, device=device) * 2 + bits[axis]) % (2 * n)
                out = out.index_select(axis, index)
            if rest:
                out = out / 2 ** len(rest)
            return out

        def later(e: torch.Tensor, real: bool):
            """The function of ``e``, to be cut into its sets by
            ``restricted``: on the doubled grid, or put off until each set
            is asked for."""
            if by_set and BY_SET:
                return [e, real, None, None]
            T = transfer(e)
            return T.real if real else T

        every = list(itertools.product(*[(0,) if w else (0, 1) for w in whole]))
        why = self.__dict__.get("_stack_why")
        if all(whole):
            why = (
                "every sample lies on the grid: one frequency set on the "
                f"image's own grid instead of {2**ndim} on the doubled one"
            )
        elif any(whole):
            names = ("z", "y", "x")[3 - ndim :]
            on = ", ".join(n for n, w in zip(names, whole, strict=True) if w)
            why = (
                f"every sample lies on the grid along {on}: {len(every)} "
                f"frequency sets instead of {2**ndim}, no doubling along it"
            )
        terms = []
        # On a card the function stays in host memory and crosses a set at
        # a time (bartorch's stream_psf, on by default there: it is the
        # largest thing a 3-D subspace reconstruction holds).
        streamed = self._stream_sets
        if streamed is None:
            # A single set is the Cartesian normal: nothing to take turns.
            entries = 1
            if self.basis is not None:
                count = self.basis.shape[0]
                entries = count * (count + 1) // 2
                entries *= 1 if _basis_is_real(self.basis) else 2
            held = 4 * len(every) * entries * math.prod(self.spatial)
            streamed = (
                device.type == "cuda" and len(every) > 1 and extension().large(held)
            )

        def on_host(entries: tuple, dtype: torch.dtype, tail=None) -> torch.Tensor:
            return torch.empty(
                (len(every), *entries, *(tail or self.spatial)),
                dtype=dtype,
                pin_memory=torch.cuda.is_available(),
            )

        if self.basis is None:
            ((w, _),) = _entries(None, energy)
            T = later(w, True)
            if streamed:
                kept = self.storage
                host = on_host((), kept or torch.float32)
                for i, bits in enumerate(every):
                    _into(host[i], restricted(T, bits))
                del T
                makers = [
                    lambda w, bits=bits: phased(
                        bits, Diagonal(w, self.ishape, storage=kept)
                    )
                    for bits in every
                ]
                walk = _SetWalk(self.ishape, host, makers, device)
                walk.state["why"] = why
                return walk
            for bits in every:
                K = Diagonal(restricted(T, bits), self.ishape, storage=self.storage)
                K._why = why
                terms.append(phased(bits, K))
            del T
        else:
            # y_t = sum_b B[b, t] F_t x_b, so A^H A couples coefficients a and
            # b by the point-spread function of conj(B[a, t]) B[b, t].
            # Hermitian at every frequency, so the upper triangle is the
            # whole of it, and real when the basis is: bartorch's upper_triag
            # and basis_is_real (src/csrc/substitute/nufft_finufft.c).
            B = self.basis
            count = B.shape[0]
            real = _basis_is_real(B)
            kept = self.storage if real else None
            # Only the places the samples reach, where that pays: bartorch's
            # rule in ``install_psf``, what is given back against what the
            # table of places costs.  The table here is 4 bytes a place and
            # one for all the sets.
            mask = places = None
            tail = self.spatial
            if self.compress and not all(whole):
                mask = self._reach(whole)
                element = (2 if kept is torch.bfloat16 else 4) * (1 if real else 2)
                dropped = 1.0 - float(mask.sum()) / mask.numel()
                gain = dropped * (count * (count + 1) // 2) * element * len(every)
                if gain <= 4.0:
                    mask = None
            if mask is not None:
                from ._linop import keep_places

                _, places = keep_places(mask[None].to(torch.float32), mask)
                tail = (int(mask.sum()),)
                why = (
                    f"function kept at the {100.0 * tail[0] / mask.numel():.0f} % "
                    "of the grid the samples reach"
                    + ("" if why is None else "; " + why)
                )
            if streamed:
                # Made an entry at a time and kept on the host: neither the
                # function nor any entry but the one being made is resident.
                parts = on_host(
                    (count * (count + 1) // 2,),
                    kept or (torch.float32 if real else torch.complex64),
                    tail,
                )
            else:
                parts = [
                    torch.empty(
                        (count * (count + 1) // 2, *tail),
                        dtype=torch.float32 if real else torch.complex64,
                        device=device,
                    )
                    for _ in every
                ]
            for w, entries in _entries(B, energy):
                t = later(w, False)
                for part, bits in zip(parts, every, strict=True):
                    r = restricted(t, bits)
                    r = r if mask is None else r[mask]
                    for e, read in entries:
                        _into(part[e], read(r))
                del t, r
            if streamed:
                makers = [
                    lambda w, bits=bits: phased(
                        bits,
                        Mix(
                            w,
                            self.ishape,
                            axis=lead - 1,
                            storage=kept,
                            packed=True,
                            places=places,
                        ),
                    )
                    for bits in every
                ]
                walk = _SetWalk(self.ishape, parts, makers, device)
                walk.state["why"] = why
                return walk
            for part, bits in zip(parts, every, strict=True):
                K = Mix(
                    part,
                    self.ishape,
                    axis=lead - 1,
                    storage=self.storage if real else None,
                    packed=True,
                    places=places,
                )
                K._why = why
                terms.append(phased(bits, K))
        out = total([(1.0, term) for term in terms])
        out._sets = True  # see _linop._product
        out._images_apart = lead > (self.basis is not None)
        return out

    def _reach(self, whole: tuple[bool, ...]) -> torch.Tensor:
        """Which places of the image's grid the samples reach in any of the
        frequency sets: the mask a compressed function keeps.

        bartorch's ``spread_mask`` (src/csrc/substitute/nufft_finufft.c): a
        set carries the samples shifted by its fraction of a cell, a kernel
        of ``ns`` cells on a grid oversampled by sigma covers ``ns / sigma``
        cells of the grid under it, at least two, and a place any set
        reaches is kept.  bartorch has FINUFFT spread the pattern to find
        the footprint; here the same cells are marked directly, the first
        one of a sample and then the width along each axis, which needs no
        transform and no second plan on a card.
        """
        ndim = len(self.spatial)
        sigma = self.upsampling if self.upsampling > 1.0 else 2.0
        # FINUFFT's width for a tolerance (theoretical_kernel_ns,
        # src/common/kernel.cpp), without its factor per dimension.
        ns = math.log(1.0 / self.tolerance) / (math.pi * math.sqrt(1.0 - 1.0 / sigma))
        width = max(2, math.ceil((ns + 1.0) / sigma))
        device = self.traj.device
        k = self.traj.detach().reshape(-1, ndim).to(torch.float64)
        mask = torch.zeros(self.spatial, dtype=torch.bool, device=device)
        for bits in itertools.product(*[(0,) if w else (0, 1) for w in whole]):
            flat = torch.zeros(k.shape[0], dtype=torch.long, device=device)
            for axis, (n, bit) in enumerate(zip(self.spatial, bits, strict=True)):
                # Where a frequency lies among a set's: see ``restricted``.
                x = k[:, ndim - 1 - axis] + n // 2 - bit / 2
                first = x.round() if whole[axis] else torch.ceil(x - width / 2)
                flat = flat * n + first.long() % n
            hit = torch.zeros(mask.numel(), dtype=torch.bool, device=device)
            hit[flat] = True
            hit = hit.reshape(self.spatial)
            for axis in range(ndim):
                if whole[axis] or self.spatial[axis] < 2 * width:
                    if not whole[axis]:  # too short an axis is kept whole
                        hit = hit.any(axis, keepdim=True).expand(self.spatial)
                    continue
                wide = hit.clone()
                for step in range(1, width):
                    wide |= torch.roll(hit, step, dims=axis)
                hit = wide
            mask |= hit
        return mask

    #: How far a coordinate may lie from the grid and still count as on it
    #: (bartorch's ``_on_grid``, src/bartorch/linop/_sense.py).
    _on_grid = 1e-4

    def _whole_axes(self) -> tuple[bool, ...]:
        """For each spatial axis, whether every sample lies on the grid along
        it: kz of a stack of stars or spirals, every axis of gridded samples.

        bartorch's test for a Cartesian-aligned axis
        (docs/developer-guide/internals/design/composed-encodings.md): each
        coordinate on its own, whole within ``_on_grid``.  The normal then
        has 2^(other axes) frequency sets, 4 for a stack instead of 8, and
        a single one on the image's own grid when every axis is whole."""
        if "_grid_axes" not in self.__dict__:
            k = self.traj.detach().reshape(-1, len(self.spatial))
            off = (k - k.round()).abs().amax(0)
            self._grid_axes = tuple(bool(v <= self._on_grid) for v in off.flip(0))
        return self._grid_axes

    def _panels(self) -> bool:
        """Whether A^H A is, by default, the convolution on the zero-filled
        grid run as panels of lines on the CPU: where the cost model finds it
        cheaper than a frequency set after the other, at the best length for
        each (``_cost.convolved``), and its memory allows it.

        Measured on four cores, sets against panels, 8 coils unless said:
        256^2 6 against 4 ms, 384^2 24 against 10, 386^2 60 against 11, with 4
        coefficients 164 against 100 and 288 against 80; 4 coils of 96^3, 132
        against 54, with 4 coefficients 1499 against 405.  The function takes
        what all the sets take.
        """
        from . import _cost, _runtime, _stream

        device = self.traj.device
        whole = self._whole_axes()
        if (
            self.toeplitz is not True
            or len(self.spatial) not in (2, 3)
            or all(whole)
            or self._stream_sets is not None
            or _runtime.cpu_lines() is None
        ):
            return False
        library = _runtime.fft_library()
        long = _line_lengths(self.spatial, device, whole)
        if _cost.convolved(self.spatial, whole, library, long) > _cost.convolved(
            self.spatial, whole, library
        ):
            return False
        # Memory first: every set at once is taken only where what it holds
        # is no more than the streamed sets hold, or is free within the
        # budget (which leaves the headroom alone).
        rank = 1 if self.basis is None else int(self.basis.shape[0])
        real = self.basis is None or _basis_is_real(self.basis)
        budget = _stream.available(device)
        held = self._held_whole(long)
        # Nothing waits outside a processor's memory: the sets hold all of theirs.
        slots = 2 ** (len(self.spatial) - sum(whole))
        sets = _cost.streamed(self.spatial, rank, real, slots=slots)
        return _cost.accepted(held, sets, budget)

    def _held_whole(self, long) -> int:
        """Bytes a convolution on the grid of lengths ``long`` holds on a processor."""
        from . import _cost

        rank = 1 if self.basis is None else int(self.basis.shape[0])
        real = self.basis is None or _basis_is_real(self.basis)
        narrow = real and self._narrow(math.prod(long)) is torch.bfloat16
        storage = 2 if narrow else _cost.REAL
        return _cost.shared(self.spatial, rank, real, storage, host=True, lengths=long)

    def _scheduled(self):
        """The schedule A^H A takes (``_schedules.Schedule``): the one asked for by
        name, or on a card the fastest whose memory fits, or on the CPU the
        convolution on the zero-filled grid or the frequency sets.

        A name is still held to the budget (A40, 256^3, rank 4: ``lines`` took
        10.7 GiB under a budget of 8): in as many units as it takes."""
        from . import _schedules, _stream

        device, how = self.traj.device, self.toeplitz
        by_hand = how in ("sets", "grid")
        if by_hand or device.type != "cuda":
            if how is True:
                how = "lines" if self._panels() else "sets"
            return _schedules.Schedule(how, 0.0, 0)
        found = self._schedules()
        budget = _stream.available(device)
        if how == "lines":
            lines = [s for s in found if s.name == "lines"]
            found = lines or [_schedules.Schedule("lines", 0.0, 0)]
        rank = 1 if self.basis is None else int(self.basis.shape[0])
        return _schedules.best(found, budget, rank, self.spatial)

    def _schedules(self) -> list:
        """Every way this normal operator can run on its card."""
        from . import _choices, _runtime, _schedules

        device, n, whole = self.traj.device, self.spatial, self._whole_axes()
        rank = 1 if self.basis is None else int(self.basis.shape[0])
        real = self.basis is None or _basis_is_real(self.basis)
        lead = math.prod(self.ishape[: len(self.ishape) - len(n)])
        long = _line_lengths(n, device, whole)
        narrow = self._narrow(math.prod(long)) is torch.bfloat16
        by_hand = self._stream_sets is not None
        has = ["sets"] if by_hand or any(whole) else ["sets", "grid"]
        if self.toeplitz == "lines" or (
            real
            and rank <= 8
            and not all(whole)
            and not by_hand
            and _runtime.lines() is not None
            and all(
                w or _runtime.line_length(2 * k - 1)
                for k, w in zip(n, whole, strict=True)
            )
        ):
            has.append("lines")

        def fast(splits: int) -> bool:
            return (
                rank == 4
                and narrow
                and len(n) == 3
                and splits in (0, 1, 2)
                and _runtime.fast_lines() is not None
                and {*n[:splits], *long[splits:]} <= _runtime.FAST_LENGTHS
            )

        return _schedules.found(
            _choices.machine(device),
            max(lead // rank, 1),
            rank,
            n,
            long,
            whole=whole,
            storage=2 if narrow else 4,
            real=real,
            has=tuple(has),
            fast=fast,
            slots=(2, 1) if SLOTS is None else (SLOTS,),
            kept=self._kept_of_lines(long),
        )

    def _reached_lines(self, long) -> tuple[torch.Tensor, torch.Tensor]:
        """What the samples reach of every line along the last axis of the grid
        ``long``, in the transform's order: the first entry, and how many.

        bartorch's ``spread_mask`` (src/csrc/substitute/nufft_finufft.c) with
        the samples' first and last place on a line in place of a mask, which
        would be as large as an entry of the function.  Its footprint, the
        gridding kernel's width, is a cell or two around a sample; here it is
        ``REACH`` cells of the image's grid, because the function of samples
        weighted for their density falls off slowly where the weights are
        largest."""
        n, k = self.spatial, self.traj.detach().reshape(-1, 3)
        per_cell = [p / m for p, m in zip(long, n, strict=True)]
        far = float("inf")
        lo = torch.full((long[0] * long[1],), far, device=k.device)
        hi = torch.full_like(lo, -far)
        for part in k.split(1 << 22):
            z, y, x = (part[:, 2 - a] * per_cell[a] for a in range(3))
            line = (z.round().long() % long[0]) * long[1] + y.round().long() % long[1]
            lo.scatter_reduce_(0, line, x.to(lo.dtype), "amin")
            hi.scatter_reduce_(0, line, x.to(lo.dtype), "amax")
        lo, hi = (t.reshape(long[:2]) for t in (lo, hi))
        # A ball around every sample.
        rz, ry, rx = (REACH * c for c in per_cell)
        first, last = lo.clone(), hi.clone()
        for dz in range(-int(rz), int(rz) + 1):
            for dy in range(-int(ry), int(ry) + 1):
                left = 1 - (dz / rz) ** 2 - (dy / ry) ** 2
                if left < 0:
                    continue
                by = rx * math.sqrt(left) + 0.5
                first = torch.minimum(first, torch.roll(lo, (dz, dy), (0, 1)) - by)
                last = torch.maximum(last, torch.roll(hi, (dz, dy), (0, 1)) + by)
        some = first <= last
        first = torch.where(some, first, 0.0).ceil().long()
        last = torch.where(some, last, -1.0).floor().long()
        return first % long[2], (last - first + 1).clamp(0, long[2])

    def _kept_of_lines(self, long) -> float:
        """The part of the function on the grid ``long`` that ``compress=True``
        keeps; 1 where it is kept whole."""
        long = tuple(long)
        # Kernels are there for a real matrix in bfloat16.  Without a basis the
        # function is a tenth of that with four coefficients.
        if (
            not self._by_lines
            or self.basis is None
            or not _basis_is_real(self.basis)
            or len(self.spatial) != 3
            or any(self._whole_axes())
            or self._narrow(math.prod(long) // 4) is not torch.bfloat16  # a unit's
        ):
            return 1.0
        if self.__dict__.get("_lines_kept", (None,))[0] != long:
            length = self._reached_lines(long)[1]
            part = float(length.sum()) / math.prod(long)
            self._lines_kept = (long, part if part < 0.9 else 1.0)
        return self._lines_kept[1]

    def _zero_filled(self, psf_points, energy, big, whole) -> LinearOperator:
        """The normal as one convolution: the image zero-filled along each
        axis to a length of at least twice its own less one, transformed,
        multiplied by the function, transformed back and cropped.

        The schedule of bartorch's octet kernels (src/csrc/ops/octet.cu),
        written as a product the compiler sees whole: the transform is
        separable, so its passes along all axes but one are shared by what
        the frequency sets would each transform on their own, and the
        zero-fill and the crop belong to the first and the last pass.
        """
        ndim = len(self.spatial)
        device = self.traj.device
        lead = len(self.ishape) - ndim
        long = _line_lengths(self.spatial, device, whole)
        # Axes split by parity are transformed at twice their length
        # exactly, so that every second frequency is a transform at the
        # image's own length.
        if self._part is not None:
            splits = len(self._part)
        else:
            splits = max(min(int(self._splits), ndim), self._schedule.splits)
        if splits and any(whole):
            raise ValueError("units of the zero-filled grid take no axis on the grid")
        long = tuple(
            2 * n if a < splits else p
            for a, (n, p) in enumerate(zip(self.spatial, long, strict=True))
        )

        def function(energy: torch.Tensor) -> torch.Tensor:
            psf = torch.empty(big, dtype=torch.complex64, device=device)
            psf_points.run(True, 1, psf, energy)
            # psf holds the lags -n .. n - 1 along each axis; the image
            # reaches -(n - 1) .. n - 1, which go to their places modulo
            # the length.
            for axis, (n, p) in enumerate(zip(self.spatial, long, strict=True)):
                if whole[axis]:  # lags modulo the image's own length
                    psf = torch.fft.ifftshift(psf, dim=axis)
                    continue
                shape = list(psf.shape)
                shape[axis] = p
                h = torch.zeros(shape, dtype=psf.dtype, device=device)
                h.narrow(axis, 0, n).copy_(psf.narrow(axis, n, n))
                h.narrow(axis, p - (n - 1), n - 1).copy_(psf.narrow(axis, 1, n - 1))
                psf = h
            return torch.fft.fftn(psf)

        if splits:
            return self._units(function, energy, long, splits)
        # Where every axis is zero-filled to twice its length, the function
        # is the 2^d frequency sets interleaved: made a set at a time at
        # the image's size, the plan for the doubled grid is not (which was
        # the peak of a whole CPU reconstruction: solver thread, 64^3, rank
        # 4, 802 MiB while made against 555 in the iterations).
        doubled = all(p == 2 * n for n, p in zip(self.spatial, long, strict=True))
        folds = _folds(self, self.spatial) if doubled else 0
        one_set = self._alone(folds, long) if folds else None
        full = (*self.ishape[:lead], *long)
        # With a basis the function of every pair of coefficients, upper triangle
        # only; real when the basis is (as in _on_the_doubled_grid).
        B = self.basis
        count = 1 if B is None else B.shape[0]
        real = B is None or _basis_is_real(B)
        kept = self._narrow(math.prod(long)) if real else None
        # Made in the type it is kept in, a set at a time into its places
        # (bartorch ``to_bf16``): a whole function in float32 beside its bfloat16
        # copy was the peak of the setup (A40, 192^3, rank 4: 5202 MiB).
        cut = _Cut(self, long)
        dtype = kept or (torch.float32 if real else torch.complex64)
        T = torch.empty(
            (count * (count + 1) // 2, *(cut.shape() or long)),
            dtype=dtype,
            device=device,
        )
        for w, entries in _entries(B, energy):
            made = T
            if cut:  # an entry or two whole, and what is kept of them
                made = {
                    e: torch.empty(long, dtype=dtype, device=device) for e, _ in entries
                }
            for bits in itertools.product((0, 1), repeat=folds if one_set else 0):
                places = tuple(slice(bit, None, 2) for bit in bits)
                t = one_set(w, bits) * 2 ** folds if one_set else function(w)
                for e, read in entries:
                    made[e][places] = read(t)
                del t
            if cut:
                for e, whole_one in made.items():
                    T[e] = cut(whole_one, e)
            del made
        if B is None:
            middle = Diagonal(T[0], full, storage=kept)
        else:
            middle = Mix(
                T, full, axis=lead - 1, storage=kept, packed=True, **cut.table()
            )
        middle._why = (
            f"one convolution on the grid zero-filled to {long}: the passes "
            "along all axes but one are shared"
        ) + cut.why()
        if any(whole):
            on = ", ".join(
                n for n, w in zip("zyx"[3 - ndim :], whole, strict=True) if w
            )
            middle._why += (
                f"; every sample lies on the grid along {on}, no doubling along it"
            )
        if "_stack_why" in self.__dict__:
            middle._why = f"{self._stack_why}; {middle._why}"
        middle._sides = self._convolution(full, (), whole, centred=False).right(())
        return _around(middle)

    def _alone(self, splits: int, size):
        """``unit_function(e, bits)``: the function of the weights ``e`` for
        one unit, the first ``splits`` axes at the image's length and by
        parity ``bits``, the others zero-filled to ``size``; None where a
        split axis is odd (the doubled grid is made then).

        ``_toeplitz_made``'s ``set_function`` along the split axes only
        (bartorch ``psf_decomposed``): the plan is for a grid of the
        image's length along them, 2^splits smaller than the doubled
        grid's, which is then never made."""
        ndim = len(self.spatial)
        device = self.traj.device
        if not (BY_SET and all(n % 2 == 0 for n in self.spatial[:splits])):
            return None
        grid = tuple(n if a < splits else 2 * n for a, n in enumerate(self.spatial))
        points = self._points_on(grid)
        k = self.traj.detach().reshape(-1, ndim)

        def unit_function(e: torch.Tensor, bits) -> torch.Tensor:
            w = e.reshape(-1).clone()
            for axis, bit in enumerate(bits):
                w *= torch.cos(math.pi * (k[:, ndim - 1 - axis] - 0.5 * bit))
            psf = torch.empty(grid, dtype=torch.complex64, device=device)
            points.run(True, 1, psf, w.contiguous())
            for axis, (n, p) in enumerate(zip(self.spatial, size, strict=True)):
                if axis < splits:
                    r = torch.arange(n, device=device, dtype=torch.float32) - n // 2
                    turn = torch.polar(
                        torch.ones_like(r), -math.pi * bits[axis] * r / n
                    )
                    psf *= turn.reshape(n, *(1,) * (ndim - 1 - axis))
                    continue
                shape = list(psf.shape)
                shape[axis] = p
                h = torch.zeros(shape, dtype=psf.dtype, device=device)
                h.narrow(axis, 0, n).copy_(psf.narrow(axis, n, n))
                h.narrow(axis, p - (n - 1), n - 1).copy_(psf.narrow(axis, 1, n - 1))
                psf = h
            return torch.fft.fftn(psf)

        return unit_function

    def _units(self, function, energy, long, splits: int) -> LinearOperator:
        """The zero-filled convolution a unit at a time: the frequencies of
        the first ``splits`` axes taken by parity, each parity a transform
        at the image's own length of the image under a linear phase (a
        frequency set along those axes, as BART's and bartorch's), the
        other axes zero-filled and shared inside the unit.

        bartorch's pair kernels are the case of two split axes
        (src/csrc/ops/paired.cu: "the two sets that differ only along x
        share their transforms along z and y"); here it is one product for
        any number of splits, any size and any rank, and the function is a
        unit's worth at a time: ``2**splits`` units kept in host memory on a
        card and brought over through two slots (``_SetWalk``).
        """
        ndim = len(self.spatial)
        device = self.traj.device
        lead = len(self.ishape) - ndim
        size = tuple(
            n if a < splits else p
            for a, (n, p) in enumerate(zip(self.spatial, long, strict=True))
        )
        full = (*self.ishape[:lead], *size)
        every = list(itertools.product((0, 1), repeat=splits))
        if self._part is not None:
            every = [self._part]  # the others are other devices' work
        real = self.basis is None or _basis_is_real(self.basis)
        kept = self._narrow(math.prod(size)) if real else None
        if self.basis is None:
            count = ()
        else:
            count = (self.basis.shape[0] * (self.basis.shape[0] + 1) // 2,)
        cut = _Cut(self, long, every)
        host = torch.empty(
            (len(every), *count, *(cut.shape() or size)),
            dtype=kept or (torch.float32 if real else torch.complex64),
            # A device's own unit stays on it: nothing takes turns.
            device=None if self._part is None else device,
            pin_memory=self._part is None and device.type == "cuda",
        )
        unit_function = self._alone(splits, size)
        alone = unit_function is not None

        for w, entries in _entries(self.basis, energy):
            t = None if alone else function(w)
            for u, bits in enumerate(every):
                if alone:
                    part = unit_function(w, bits)
                else:
                    # A unitary transform at half the length is 2^(1/2) the
                    # larger one's at the frequencies it has, there and back:
                    # a half.
                    part = t / 2**splits
                    for axis, bit in enumerate(bits):
                        part = part.narrow(axis, 0, 2 * self.spatial[axis])
                        index = torch.arange(bit, part.shape[axis], 2, device=device)
                        part = part.index_select(axis, index)
                for e, read in entries:
                    if cut:
                        own = cut(read(part), e, bits)
                        _into(host[u, e, : own.numel()], own)
                    else:
                        _into(host[u, e] if count else host[u], read(part))
                del part
            del t
        parity = [a < splits for a in range(ndim)]
        phased = self._convolution(full, parity, (), centred=False)

        def unit(w, bits) -> LinearOperator:
            if self.basis is None:
                K = Diagonal(w, full, storage=kept)
            else:
                K = Mix(
                    w,
                    full,
                    axis=lead - 1,
                    storage=kept,
                    packed=True,
                    **cut.table(bits),
                )
            if self._part is not None:
                K._why = (
                    f"one of {2**splits} parts of the grid zero-filled to {long}, by "
                    f"parity along the first {splits} axes; the others are on "
                    "other devices"
                ) + cut.why()
            return phased(bits, K)

        if self._part is not None:
            return unit(host[0], self._part)
        makers = [lambda w, bits=bits: unit(w, bits) for bits in every]
        walk = _SetWalk(self.ishape, host, makers, device)
        # Each unit has a kernel that loads through a model's Jacobian.
        walk.state["matrix"] = self.basis is not None and ndim == 3 and not cut
        walk.state["why"] = (
            f"{len(every)} units of the grid zero-filled to {long}: the first "
            f"{splits} axes by parity at the image's length, the others shared"
        ) + cut.why()
        return walk

    def _on_the_doubled_grid(self, transfer, energy, big) -> LinearOperator:
        """Pad to the doubled grid, transform, multiply, transform, crop."""
        ndim = len(self.spatial)
        device = self.traj.device
        lead = len(self.ishape) - ndim
        full = (*self.ishape[:lead], *big)
        if self.basis is None:
            ((w, _),) = _entries(None, energy)
            middle = Diagonal(transfer(w).real.contiguous(), full, storage=self.storage)
        else:
            # y_t = sum_b B[b, t] F_t x_b, so A^H A couples coefficients a and
            # b by the point-spread function of conj(B[a, t]) B[b, t].
            B = self.basis
            count = B.shape[0]
            real = _basis_is_real(B)
            T = torch.empty(
                (count * (count + 1) // 2, *big),
                dtype=torch.float32 if real else torch.complex64,
                device=device,
            )
            for w, entries in _entries(B, energy):
                t = transfer(w)
                for e, read in entries:
                    T[e] = read(t)
                del t
            middle = Mix(
                T,
                full,
                axis=lead - 1,
                storage=self.storage if real else None,
                packed=True,
            )
        middle._why = self.__dict__.get("_stack_why")
        return self._convolution(full, (), (), centred=True)((), middle)

    def _convolution(self, full, parity, periodic, centred: bool) -> _Convolution:
        """What stands around the function of A^H A on the grid ``full``, by the
        compiler's rule (NufftNormal in NormalRules.cpp): ``parity`` and
        ``periodic`` say for each axis whether it is taken by even and odd
        frequencies, and whether every sample lies on the grid along it."""
        from ._rewrite import convolution

        d = len(self.spatial)
        axes = parity, periodic
        masks = (sum(1 << a for a, on in enumerate(w) if on) for w in axes)
        basis = self.basis is not None
        names = convolution(len(full), d, basis, *masks, centred)
        return _Convolution(self, tuple(full), names)

    #: The parities of the first axes whose frequencies A^H A is made of, when
    #: devices divide its function (``_distributed``); None for all of it.
    _part: tuple[int, ...] | None = None

    def _divides(self, count: int, maps: int, low_memory: bool | None) -> int:
        """Along how many axes ``count`` devices should divide the function of
        A^H A by parity (``cost::divided``), ``maps`` being the bytes of all the
        coil maps; by hand with ``low_memory``."""
        from . import _cost, _runtime, _stream

        device, n = self.traj.device, self.spatial
        rank = 1 if self.basis is None else int(self.basis.shape[0])
        real = self.basis is None or _basis_is_real(self.basis)
        if (
            low_memory is False
            or self.toeplitz is not True
            or len(n) != 3
            or len(self.batch) != 1
            or "_stack_plane" in self.__dict__
            or any(self._whole_axes())
            or self._stream_sets is not None
            or self._splits
            or self._samples_key() is None
        ):
            return 0
        if device.type == "cuda":
            if (
                not (real and 2 <= rank <= 8)
                or _runtime.lines() is None
                or _runtime.line_length(n[0]) != n[0]
                or not all(_runtime.line_length(2 * m - 1) for m in n)
            ):
                return 0
        elif _runtime.cpu_lines() is None:
            return 0
        narrow = self._narrow(math.prod(2 * m for m in n))
        each = 2 if narrow == torch.bfloat16 else _cost.REAL if real else _cost.COMPLEX
        budget = _stream.available(device)
        lean = bool(low_memory)
        return extension().divided(n, rank, real, each, count, maps, budget, lean)

    #: A slab must divide the coil count: the library's plan is made for one
    #: batch size, and a shorter last slab would remake it every application.
    _split_divides = True

    def _split(self, present: bool):
        """Along the leading batch axis (the coils) the transform is one
        independent transform per entry, with the same trajectory and plan."""
        if not present or len(self.batch) != 1:
            return None

        return True, self._slab

    def _slab(self, n: int, take) -> NUFFT:
        """This transform of ``n`` entries along the first batch axis."""
        other = object.__new__(NUFFT)
        other.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        other.batch = (n, *self.batch[1:])
        other.ishape = (n, *self.ishape[1:])
        other.oshape = (n, *self.oshape[1:])
        if "_stack_plane" in self.__dict__:  # its normal: the same coils
            other._stack_plane = self._stack_plane._slab(n, take)
        device = getattr(take, "device", None)
        if device is not None and device != self.traj.device:
            other._move(device)
        return other

    def _move(self, device: torch.device) -> None:
        """Make this transform, a copy of another, one of its own on
        ``device`` (a part on another card: ``_distributed``)."""
        self.__dict__.pop("_partitions", None)
        for name in ("traj", "weights", "basis"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.to(device))
        self._points = _Points(
            self.traj,
            self.spatial,
            self.tolerance,
            self.upsampling,
            self.max_batch,
            self.low_memory,
        )

    def release(self) -> None:
        """Free the plan cuFINUFFT keeps on the card (it is remade on the next use)."""
        self._points.release()

    _into = True  # writes where it is told to, but for a basis

    def _apply_native(self, x: torch.Tensor, into=None) -> torch.Tensor:
        if x.device != self.traj.device:
            raise ValueError(
                f"the input is on {x.device} but the trajectory of {self!r} is on {self.traj.device}"  # noqa: E501
            )
        self._take_turn()
        return self._transform(x, into) if self.basis is None else self._expand(x)

    #: The transforms of the items of one encoding (frames of a series, each
    #: with its trajectory), when they take turns on the card: see _take_turn.
    _group: dict | None = None

    def _take_turn(self) -> None:
        """Among the items of one encoding, keep one cuFINUFFT plan on the
        card when their fine grids together would not fit: the plan of the
        item last used is handed to this one, pointed at its samples (or
        released, where the two differ).  bartorch runs
        the items of an encoding axis through one transform at a time in the
        same way (src/bartorch/linop/_sense.py, ``_item_vector``)."""
        group = self._group
        if group is None or self._points.kind != "cuda":
            return
        last = group.get("last")
        last = last() if last is not None else None
        if last is not None and last is not self._points and not group["resident"]:
            # The plan goes on to this item, pointed at its samples; where
            # the two are not made alike it is freed and one is made.
            if not self._points.take(last):
                last.release()
        group["last"] = weakref.ref(self._points)

    def _plain(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        """The transform alone, scaled, for one coefficient of a basis."""
        batch = math.prod(self.batch)
        shape = (*self.batch, *(self.spatial if adjoint else self.samples))
        out = torch.empty(shape, dtype=torch.complex64, device=x.device)
        x = x.resolve_conj().contiguous()
        scale = 1.0 / math.sqrt(math.prod(self.spatial))
        given = (adjoint, batch, *((out, x) if adjoint else (x, out)))
        if self._points.kind == "cuda":
            # A gradient by the trajectory takes one for every coordinate.
            kept = self.__dict__.setdefault("_alone", {}).setdefault(adjoint, {})
            self._points.transform(*given, scale=scale, kept=kept)
            return out
        self._points.run(*given)
        return out.mul_(scale)

    def _ramp(self, d: int) -> torch.Tensor:
        """``-2 pi i r_d / N_d`` over the image, for coordinate ``d`` of the
        trajectory, the first of which is along the image's last axis."""
        axis = len(self.spatial) - 1 - d
        n = self.spatial[axis]
        r = torch.arange(n, device=self.traj.device, dtype=torch.float32) - n // 2
        return (-2j * math.pi / n * r).reshape(n, *(1,) * d)

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        """``_transform`` and ``_expand``, recorded."""
        return self._sample_product(x, *self._live, self.adjoint)

    def _sample_product(self, x, traj, weights, basis, adjoint):
        """Apply one recorded direction with explicit, unscaled inputs."""
        device, axis = self.traj.device, len(self.batch)
        w = None if weights is None else torch.broadcast_to(weights.to(device), self.samples)  # fmt: skip # noqa: E501
        if adjoint and w is not None:
            x = x * w.conj()
        if basis is None:
            y = Samples.apply(x, traj, self, adjoint)
        else:
            frames = (*basis.shape[1:], *(1,) * (len(self.samples) - basis.dim() + 1))
            rows = [row.reshape(frames) for row in basis.to(device)]
            if adjoint:
                parts = [Samples.apply(x * r.conj(), traj, self, True) for r in rows]
                y = torch.stack(parts, axis)
            else:
                y = sum(
                    r * Samples.apply(x.select(axis, a), traj, self, False)
                    for a, r in enumerate(rows)
                )
        return y if adjoint or w is None else y * w

    def _rows(self):
        """For every coefficient its place and what a sample is multiplied with:
        its row of the basis times the weights.  Without a basis once, for None.
        One array for all rows: a new one for each was cut out of the fine grid that
        PyTorch keeps between two transforms, and the next took a second grid from
        the card (A40, 192^3, upsampling 2: 916 MiB where 481 were in use)."""
        B = self.basis
        if B is None:
            yield None, self.weights
            return
        frames = (*B.shape[1:], *(1,) * (len(self.samples) - B.dim() + 1))
        w, kind = self.weights, {"dtype": torch.complex64, "device": B.device}
        times = torch.empty(self.samples, **kind)
        for a in range(B.shape[0]):
            row = B[a].detach().reshape(frames)
            yield a, times.copy_(row) if w is None else torch.mul(row, w, out=times)

    def _expand(self, x: torch.Tensor) -> torch.Tensor:
        """With a basis: one coefficient at a time through the transform."""
        B, axis = self.basis, len(self.batch)
        frames = (*B.shape[1:], *(1,) * (len(self.samples) - B.dim() + 1))
        out = None
        if self.adjoint:
            out = torch.empty(self.oshape, dtype=torch.complex64, device=x.device)
        for a in range(B.shape[0]):
            row = B[a].reshape(frames)
            if self.adjoint:
                out.select(axis, a).copy_(self._transform(x * row.conj()))
            else:
                y = self._transform(x.select(axis, a).contiguous()).mul_(row)
                out = y if out is None else out.add_(y)
        return out

    def _transform(self, x: torch.Tensor, into=None) -> torch.Tensor:
        batch = math.prod(self.batch)
        shape = (*self.batch, *(self.spatial if self.adjoint else self.samples))
        fits = into is not None and into.device == x.device and into.is_contiguous()
        if fits and into.dtype == torch.complex64:
            out = into.view(shape)
        else:
            out = torch.empty(shape, dtype=torch.complex64, device=x.device)
        if self._points.kind == "cuda":
            x = x.contiguous()
            self._points.transform(
                self.adjoint,
                batch,
                *((out, x) if self.adjoint else (x, out)),
                weights=self.weights,
                scale=self._scale if self.weights is None else 1.0,
            )
            return out
        if self.adjoint:
            if self.weights is not None:
                x = x * self.weights.conj()
            elif not x.is_contiguous():
                x = x.contiguous()
            self._points.run(True, batch, out, x)
            if self.weights is None:
                out.mul_(self._scale)
        else:
            self._points.run(False, batch, x, out)
            out.mul_(self.weights if self.weights is not None else self._scale)
        return out

    def _name(self) -> str:
        return "NUFFT.H" if self.adjoint else "NUFFT"


def _add_over_coils(out, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``out += sum_c conj(a_c) b_c``, a coil at a time."""
    for one, other in zip(a, b, strict=True):
        out.addcmul_(one.conj(), other)
    return out


def _over_coils(a: torch.Tensor, b: torch.Tensor, real: bool) -> torch.Tensor:
    out = _add_over_coils(torch.zeros_like(a[0]), a, b)
    return out.real if real else out


class _LiveSense(torch.autograd.Function):
    """``_SenseNUFFT`` for derivatives with respect to the coil maps and the
    density weights too.  The gradient of the maps are the images of the coils
    times the conjugate image, made where the gradient is; summed over the maps
    the same images are the gradient of the image.  That of the weights takes the
    samples without them.  What the first pass has made of these, the samples or
    the adjoint's coil images, is kept where that is a small part of the memory that
    is free, otherwise made once more."""

    @staticmethod
    def _fits(count: int, device: torch.device) -> bool:
        from ._stream import available

        return 8 * count <= available(device) // 16

    @staticmethod
    def forward(ctx, x, maps, weights, op):
        ctx.op, ctx.made = op, None
        _, by_maps, by_weights = ctx.needs_input_grad[:3]
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, maps, weights)
        ctx.save_for_forward(x, maps, weights)
        if (
            by_weights
            and not op.adjoint
            and _LiveSense._fits(math.prod(op.oshape), x.device)
        ):
            ctx.made = op._with(weights=None)._apply_native(x)
            return ctx.made * weights
        images = op.maps.shape[0] * math.prod(op.oshape)
        if by_maps and op.adjoint and _LiveSense._fits(images, x.device):
            y, ctx.made = op._coil_images(x)
            return y
        return op._apply_native(x)

    @staticmethod
    def _written_out(op, x, maps, weights) -> torch.Tensor:
        """The same as recorded steps, by way of the coils' images."""
        n = op.nufft._turned()._turned()  # a copy of its own
        if weights is None and n.weights is not None:  # nobody asked for theirs
            weights = n.weights * math.sqrt(math.prod(n.spatial))
        n._live = n.traj, weights, n.basis
        if n.basis is not None:
            maps = maps[:, None]
        if op.adjoint:
            return (maps.conj() * n._apply_live(x, False)).sum(0)
        return n._apply_live(maps * x, False)

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None, None
        op, (x, maps, weights) = ctx.op, ctx.saved_tensors
        by_x, by_maps, by_weights = ctx.needs_input_grad[:3]
        if torch.is_grad_enabled():  # the gradient is to be differentiated again
            # Views, as one of the three may have been made from another.
            given = [t if t is None else t.view_as(t) for t in (x, maps, weights)]
            wanted = by_x, by_maps, by_weights
            asked = [t for t, by in zip(given, wanted, strict=True) if by]
            y = _LiveSense._written_out(op, *given)
            found = iter(torch.autograd.grad(y, asked, g, create_graph=True))
            return *(next(found) if by else None for by in wanted), None
        g = g.resolve_conj().contiguous()
        dx = dm = dw = None
        if op.adjoint:
            if by_weights:
                bare = op._with(weights=None)._reversed()._apply_native(g)
                dw = _over_coils(bare, x, not weights.is_complex())
                dx = bare.mul_(weights) if by_x else None
            elif by_x:
                dx = op._reversed()._apply_native(g)
            if by_maps and ctx.made is not None:
                g = g.conj()
                if op.nufft.basis is None:
                    dm = ctx.made * g
                else:
                    dm = torch.zeros_like(ctx.made[0])
                    for images, one in zip(ctx.made, g, strict=True):
                        dm.addcmul_(images, one)
            elif by_maps:
                dm = op._by_coil(x, g, False)[0]
        else:
            if by_weights:
                bare = ctx.made
                if bare is None:
                    bare = op._with(weights=None)._apply_native(x)
                dw = _over_coils(bare, g, not weights.is_complex())
                del bare
            if by_maps:
                dm, dx = op._by_coil(g, x, by_x)
            elif by_x:
                dx = op._reversed()._apply_native(g)
        if dm is not None and not maps.is_complex():
            dm = dm.real
        return dx, dm, dw, None

    @staticmethod
    def jvp(ctx, dx, dm, dw, _):
        op, (x, _maps, _weights) = ctx.op, ctx.saved_tensors
        parts = []
        if dx is not None:
            parts.append(op._apply_native(dx))
        if dm is not None:
            dm = dm.to(torch.complex64).contiguous()
            parts.append(op._with(maps=dm)._apply_native(x))
        if dw is not None:
            parts.append(op._with(weights=dw)._apply_native(x))
        return sum(parts[1:], start=parts[0]) if parts else None


def live_sense(first, second, x: torch.Tensor) -> torch.Tensor | None:
    """``second(first(x))`` recorded as one step, or None where the two are not
    coil maps and a non-uniform transform, or a derivative with respect to the
    trajectory or the basis is asked for."""
    if torch._C._are_functorch_transforms_active():
        return None
    op = _SenseNUFFT.match(first, second, x.device)
    if (
        op is None
        or op.bank is not None
        or x.dtype != torch.complex64
        or tuple(x.shape) != op.ishape
    ):
        return None
    nufft = op.nufft
    mult = second.op if nufft.adjoint else first
    _, weights, _ = given = nufft.__dict__.get("_live", (None,) * 3)
    if any(_weight_derivative(v) for v in given[::2] if v is not None):
        return None
    if "_live" not in mult.__dict__:
        maps = op.maps
    else:
        maps = mult._live_weights()
        if nufft.basis is not None:
            if maps.dim() != len(nufft.spatial) + 2 or maps.shape[1] != 1:
                return None
            maps = maps[:, 0]
        maps = maps.expand(op.maps.shape)
    if weights is not None:
        weights = torch.broadcast_to(weights.to(x.device), nufft.samples)
    return _LiveSense.apply(x, maps, weights, op)


class _SenseNUFFT(LinearOperator):
    """``NUFFT @ Multiply(maps)`` (or its adjoint) as one step.  On an NVIDIA
    card the coil maps are applied where cuFFT reads or writes the
    oversampled grid, and the weights where a sample is read or written, so the
    stack of coil images is never stored.  With a basis, a coefficient at a
    time (bartorch ``nufft_fi_adjoint``, src/csrc/substitute/nufft_finufft.c),
    its row of the basis multiplied into the weights, each added to the samples
    of those before: neither the coil images of the other coefficients nor
    its own are stored.  On the CPU FINUFFT is given the coils' images and
    samples of one coefficient, which runtime/cpu/nufft.cpp holds for a call."""

    _native = True
    _into = True  # writes where it is told to
    _adds = True  # or adds to what is there

    @property
    def _label(self) -> str:
        library = "FINUFFT" if self.maps.device.type == "cpu" else "cuFINUFFT"
        return library + ", coil maps and weights fused"

    def __init__(
        self,
        nufft: NUFFT,
        maps: torch.Tensor,
        bank: tuple[bool, bool, bool] | None = None,
    ) -> None:
        self.nufft, self.maps, self.bank = nufft, maps, bank
        self.adjoint = nufft.adjoint
        image, samples = nufft.spatial, (maps.shape[0], *nufft.samples)
        if nufft.basis is not None:
            image = (nufft.basis.shape[0], *image)
        if bank is not None and bank[0]:  # an explicit input-set axis (Mix)
            image = (maps.shape[1], *image)
        self.ishape, self.oshape = (
            (samples, image) if self.adjoint else (image, samples)
        )

    @staticmethod
    def match(
        first: LinearOperator, second: LinearOperator, device: torch.device
    ) -> _SenseNUFFT | None:
        """A voxelwise matrix next to the transform. Only shape and strides
        are described here; its contraction is part of the native load/store.
        The spatial grid must be dense but coils, sets and coefficients need
        not be consecutive, so views of a map bank do not allocate another one.
        """
        if device.type not in ("cuda", "cpu"):
            return None
        if isinstance(second, NUFFT) and not second.adjoint:
            nufft, mult = second, first
        elif (
            isinstance(first, NUFFT) and first.adjoint and isinstance(second, _Adjoint)
        ):
            nufft, mult = first, second.op
        else:
            return None
        if not isinstance(mult, Multiply | Mix) or len(nufft.batch) != 1:
            return None
        spatial = tuple(nufft.spatial)
        image = spatial if nufft.basis is None else (nufft.basis.shape[0], *spatial)
        if tuple(mult.oshape) != (*nufft.batch, *image):
            return None
        w = as_given(mult)
        mix = isinstance(mult, Mix)
        pairs = not mix and mult.pairs
        if pairs:
            if w.dtype != torch.bfloat16 or w.shape[-1] != 2 or w.stride(-1) != 1:
                return None
        elif w.dtype != torch.complex64:
            return None
        # All voxels (and both halves of a pair) must be consecutive. Length-one
        # axes do not matter. Reject other layouts, never copy a bank to fit one.
        last = len(spatial) + int(pairs)
        if tuple(w.shape[-last:]) != (*spatial, *((2,) if pairs else ())):
            return None
        expect = 1
        for size, stride in zip(
            reversed(w.shape[-last:]), reversed(w.stride()[-last:]), strict=True
        ):
            if size > 1 and stride != expect:
                return None
            expect *= size
        if mix:
            if mult.axis != 0 or mult.packed or tuple(mult.ishape[1:]) != image:
                return None
            if tuple(w.shape[:2]) != (nufft.batch[0], mult.ishape[0]):
                return None
            lead = w.dim() - last
        else:
            if tuple(mult.ishape) != image or w.shape[0] != nufft.batch[0]:
                return None
            # The map matrix has one input set. Keep the existing shared-map
            # ABI where possible (including the compiler's gridded path).
            lead = w.dim() - last + 1
            w = w.unsqueeze(1)
        if lead not in (2, 3) or lead == 3 and nufft.basis is None:
            return None
        by_coefficient = lead == 3
        if by_coefficient and w.shape[2] not in (1, image[0]):
            return None
        if pairs and any(stride % 2 for stride in w.stride()[:lead]):
            return None
        if not mix and not pairs and (not by_coefficient or w.shape[2] == 1):
            shared = w[:, 0, 0] if by_coefficient else w[:, 0]
            if shared.is_contiguous():
                return _SenseNUFFT(nufft, shared)
        return _SenseNUFFT(nufft, w, (mix, by_coefficient, pairs))

    @staticmethod
    def joined(order: list, device: torch.device) -> list:
        """``order``, in order of application, with its pairs as one step each."""
        order, i = list(order), 0
        while i + 1 < len(order):
            fused = _SenseNUFFT.match(order[i], order[i + 1], device)
            if fused is not None:
                order[i : i + 2] = [fused]
            i += 1
        return order

    def _apply_native(self, x: torch.Tensor, into=None, add=False) -> torch.Tensor:
        """``add``: to what ``into`` holds, which must then be fit to take it."""
        n = self.nufft
        n._take_turn()
        if x.device != n.traj.device or self.maps.device != x.device:
            raise ValueError(
                f"the input is on {x.device}, the trajectory of {n!r} on {n.traj.device} "  # noqa: E501
                f"and the coil maps on {self.maps.device}"
            )
        fits = into is not None and into.device == x.device
        if fits and into.dtype == torch.complex64 and into.is_contiguous():
            out = into.view(self.oshape)
        elif add:
            raise ValueError("coils can only be added to complex64 without gaps")
        else:
            out = torch.empty(self.oshape, dtype=torch.complex64, device=x.device)
        x = x.contiguous()
        image, samples = (out, x) if self.adjoint else (x, out)
        coils = self.maps.shape[0]

        scale = n._scale if n.weights is None else 1.0
        for a, weights in n._rows():
            maps, layout = self.maps, None
            if self.bank is None:
                each = image if a is None else image[a]
            else:
                sets, by_coefficient, pairs = self.bank
                if by_coefficient:
                    maps = maps.select(2, 0 if maps.shape[2] == 1 else a)
                each = image if a is None else image.select(int(sets), a)
                # The native ABI counts complex entries, even for bfloat16 pairs.
                width = 2 if pairs else 1
                layout = _MapLayout(
                    maps.stride(0) // width,
                    maps.stride(1) // width,
                    each.stride(0) if sets else 0,
                    maps.shape[1],
                    int(pairs),
                )
            n._points.transform(
                self.adjoint,
                coils,
                each,
                samples,
                maps,
                weights,
                scale,
                # Every coefficient has an image; the samples are their sum.
                add or (bool(a) and not self.adjoint),
                layout=layout,
            )
        return out

    def _with(self, maps=None, weights=False) -> _SenseNUFFT:
        """The same samples seen through other maps, or with other weights (None:
        without)."""
        n = self.nufft
        if weights is not False:
            n = n._turned()._turned()  # a copy of its own
            scale = 1.0 / math.sqrt(math.prod(n.spatial))
            n.weights = n._scale = None
            if weights is None:
                n._scale = scale
            else:
                w = torch.broadcast_to(weights, n.samples) * scale
                n.weights = w.to(torch.complex64).contiguous()
        return _SenseNUFFT(n, self.maps if maps is None else maps, self.bank)

    def _reversed(self) -> LinearOperator:
        return _SenseNUFFT(self.nufft._turned(), self.maps, self.bank)

    def _coil_images(self, samples: torch.Tensor):
        """The adjoint of ``samples``, and the coils' images it is the sum of:
        ``([coefficients,] coils, *spatial)``."""
        n, coils = self.nufft, self.maps.shape[0]
        n._take_turn()
        kind = {"dtype": torch.complex64, "device": samples.device}
        lead = self.oshape[: -len(n.spatial)]
        images = torch.empty((*lead, coils, *n.spatial), **kind)
        out = torch.zeros(self.oshape, **kind)
        scale = n._scale if n.weights is None else 1.0
        samples = samples.resolve_conj().contiguous()
        for a, weights in n._rows():
            each, to = (images, out) if a is None else (images[a], out[a])
            n._points.transform(True, coils, each, samples, None, weights, scale)
            _add_over_coils(to, self.maps, each)
        return out, images

    def _by_coil(self, samples: torch.Tensor, by: torch.Tensor, summed: bool):
        """The images of the coils' ``samples``, times the conjugate of the image
        ``by`` and summed over the coefficients: ``(coils, *spatial)``.
        ``summed``: with them, what the adjoint makes of the same samples.  Of a
        volume one coil is held at a time beside the answer."""
        n, coils = self.nufft, self.maps.shape[0]
        n._take_turn()
        kind = {"dtype": torch.complex64, "device": samples.device}
        some = 1 if len(n.spatial) == 3 else coils
        out = torch.empty((coils, *n.spatial), **kind)
        total = torch.zeros(by.shape, **kind) if summed else None
        room = None if n.basis is None else torch.empty((some, *n.spatial), **kind)
        scale = n._scale if n.weights is None else 1.0
        samples = samples.resolve_conj().contiguous()
        for a, weights in n._rows():
            image, kept = (by if a is None else by[a]).conj(), {}
            for c in range(0, coils, some):
                into = out[c : c + some]
                made = into if room is None else room[: into.shape[0]]
                how = None, weights, scale, False, kept
                n._points.transform(True, made.shape[0], made, samples[c:], *how)
                if summed:
                    to = total if a is None else total[a]
                    _add_over_coils(to, self.maps[c : c + some], made)
                if room is None:
                    into.mul_(image)
                elif a:
                    into.addcmul_(made, image)
                else:
                    torch.mul(made, image, out=into)
        return out, total

    def _name(self) -> str:
        return "Coils.H @ NUFFT.H" if self.adjoint else "NUFFT @ Coils"


def _line_lengths(spatial, device: torch.device, whole=()) -> tuple[int, ...]:
    """The zero-filled grid of the convolution: on a card the shortest
    lengths the fused line kernels were compiled for, where they have one
    for every axis; otherwise what the cost model finds cheapest.  An axis
    that every sample is on the grid of keeps its length."""
    from . import _cost, _runtime

    whole = whole or (False,) * len(spatial)
    if device.type == "cuda":
        long = tuple(
            n if w else _runtime.line_length(2 * n - 1)
            for n, w in zip(spatial, whole, strict=True)
        )
        if all(long):
            return long
    library = _runtime.fft_library()
    return tuple(
        n if w else _cost.zero_filled(n, library)
        for n, w in zip(spatial, whole, strict=True)
    )


def share_the_card(transforms: list, device: torch.device) -> str | None:
    """Let the items' transforms take turns on the card when their plans do
    not fit together in a quarter of the memory budget; what the plan says."""
    from . import _stream

    if device.type != "cuda" or len(transforms) < 2:
        return None
    # What a plan holds: a place in the order of the samples for each, and four
    # numbers a block of the grid, of a few thousand points (fine grids are
    # taken for a call, and shared).
    first = transforms[0]
    grid = math.prod(math.ceil(first.upsampling * n) for n in first.spatial)
    held = 4 * first._points.count + 16 * (grid // 1000 + 1)
    budget = _stream.available(device)
    resident = held * len(transforms) <= budget // 4
    group = {"resident": resident, "last": None}
    for t in transforms:
        t._group = t.H._group = group
    mib = held / 2**20
    if resident:
        return f"{len(transforms)} items, each with its cuFINUFFT plan on the card (about {mib:.0f} MiB a plan)"  # noqa: E501
    return (
        f"{len(transforms)} items take turns on the card: one cuFINUFFT plan "
        f"resident (about {mib:.0f} MiB) instead of {len(transforms)}"
    )
