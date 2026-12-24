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
import weakref
from collections.abc import Sequence

import torch

from ._algebra import total
from ._autograd import (
    Samples,
    constant,
    outside_transforms,
    plain_tensor,
    recorded,
    remember,
)
from ._linop import (
    _DERIVED,
    FFT,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    _Adjoint,
    bare,
)
from ._runtime import nufft_library

TOLERANCE = 1e-3  # bartorch's default
UPSAMPLING = 1.25  # bartorch's default


class _Points:
    """The sample coordinates held by the runtime, with the plans made for
    them on first use.  On the CPU a plan per direction and batch size is
    kept.  On CUDA a plan owns a fine grid on the card: one per direction is
    kept, or with ``low_memory`` only the one last used (``release`` frees
    them)."""

    def __init__(
        self,
        traj: torch.Tensor,
        spatial: tuple[int, ...],
        tolerance: float,
        upsampling: float,
        max_batch: int = 0,
        low_memory: bool = False,
    ):
        traj = plain_tensor(traj)
        #: What it was made from: a copy, a pickle or a move makes it anew.
        self.given = (traj, spatial, tolerance, upsampling, max_batch, low_memory)
        self.device = traj.device
        self.kind = kind = traj.device.type
        self.lib = lib = nufft_library(kind)
        ndim = len(spatial)
        k = traj.detach().reshape(-1, ndim).to(torch.float32)
        # Grid units (kx, ky[, kz]) to radians per pixel; x is the last image axis.
        sizes = tuple(reversed(spatial))
        self.comps = [
            (k[:, i] * (2 * math.pi / sizes[i])).contiguous() for i in range(ndim)
        ]  # kept alive
        modes = (ctypes.c_int64 * 3)(*sizes, *([1] * (3 - ndim)))
        ptrs = [ctypes.c_void_p(c.data_ptr()) for c in self.comps] + [None] * (3 - ndim)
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
                int(low_memory),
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
            with torch.cuda.device(self.device):
                failed = self._apply(
                    self.handle,
                    int(adjoint),
                    batch,
                    image.data_ptr(),
                    samples.data_ptr(),
                )
        else:
            failed = self._apply(
                self.handle, int(adjoint), batch, image.data_ptr(), samples.data_ptr()
            )
        if failed:
            raise RuntimeError(self._error().decode())

    def run_sense(
        self,
        adjoint: bool,
        image: torch.Tensor,
        samples: torch.Tensor,
        maps: torch.Tensor,
        weights: torch.Tensor | None,
        scale: float,
    ) -> None:
        """CUDA only: the transform of ``maps * image`` for every coil, with
        the maps and weights applied inside cuFINUFFT's own passes."""
        fn = self.lib.mrlang_cuda_nufft_apply_sense
        fn.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.c_int] * 2
            + [ctypes.c_void_p] * 4
            + [ctypes.c_float]
        )
        with torch.cuda.device(self.device):
            failed = fn(
                self.handle,
                int(adjoint),
                maps.shape[0],
                image.data_ptr(),
                samples.data_ptr(),
                maps.data_ptr(),
                weights.data_ptr() if weights is not None else None,
                scale,
            )
        if failed:
            raise RuntimeError(self._error().decode())

    def release(self) -> None:
        if self.kind == "cuda":
            self.lib.mrlang_cuda_nufft_release(self.handle)

    def take(self, other: _Points) -> int:
        """Take the plans of ``other``, pointed at these samples: the number
        handed over, 0 where the two are not made alike (bartorch's
        ``side_retarget``, src/csrc/substitute/nufft_finufft.c)."""
        take = getattr(self.lib, f"mrlang_{self.kind}_nufft_take", None)
        if take is None or other.lib is not self.lib:
            return 0
        if self.kind == "cuda":
            with torch.cuda.device(self.device):
                return int(take(self.handle, other.handle))
        return int(take(self.handle, other.handle))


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
    gridded apart when a Toeplitz function is made: the fewest for which
    the plan's fine grid, twice the grid per axis at the function's
    stays within a sixteenth of the memory budget, and all of them
    where the samples are no more than the voxels.  A fold doubles the
    griddings, which is what the time goes into where samples are many
    (64^3, rank 4, 6 samples a voxel: 1.7 s unfolded, 4.8 s with three
    folds), so none is taken that memory does not ask for.  ``FOLDS``
    decides by hand."""
    from . import _stream

    if FOLDS is not None:
        return min(FOLDS, len(lengths))
    device = nufft.traj.device
    s = _stream._SETTINGS.get()
    budget = int(_stream.free_memory(device) * (1.0 - s.headroom))
    if s.budget is not None:
        budget = min(budget, s.budget)
    up = 2.0 * _psf_settings(nufft)[1]
    fine = 8 * math.prod(int(up * n) for n in lengths)
    for n, w in zip(nufft.spatial, whole or (), strict=False):
        fine *= 2 * n if w else 1
    # With no more samples than voxels the griddings are the smaller part
    # and folding is free: A40, 192^3, rank 4, 0.2 samples a voxel: 1.87 s
    # and a peak of 3464 MiB unfolded, 2.01 s and 1285 MiB with three
    # folds.  bartorch always makes its sets at the image's size.
    samples = nufft.traj.numel() // nufft.traj.shape[-1]
    if samples <= math.prod(nufft.spatial):
        return len(lengths)
    folds = 0
    while folds < len(lengths) and fine > budget // 16:
        fine //= 2
        folds += 1
    return folds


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
    by side, page-locked where there is a card; ``slots`` are two arrays of
    one unit each on the device, made once and written into thereafter
    (``open_slots``); ``issue`` is its ``issue_coset`` and ``walk`` its
    ``fetch_coset``: the next unit crosses on a stream of its own into the
    slot the unit before last released, while this one is used, ordered
    against the kernels by events.  Without such a stream it is an ordinary
    copy into one slot.

    A unit is one frequency set for the generated set kernels and the two
    sets of a pair for the pair kernels.  ``state`` is shared by the
    operators that read the same function.
    """

    def __init__(self, host: torch.Tensor, device: torch.device, state: dict) -> None:
        self.host, self.device, self.state = host, device, state
        st = state
        if "slots" not in st:
            from . import _stream

            cuda = device.type == "cuda"
            two = cuda and _stream._SETTINGS.get().streams != 1 and host.is_pinned()
            st["slots"] = [
                torch.empty(host.shape[1:], dtype=host.dtype, device=device)
                for _ in range(
                    _slots(host[0].numel() * host.element_size(), device)
                    if two and len(host) > 1
                    else 1
                )
            ]
            st["stream"] = torch.cuda.Stream(device) if two else None
            st["released"] = [None, None]
            st["holds"] = [-1, -1]
            st["reverse"] = False

    @property
    def slots(self) -> list[torch.Tensor]:
        return self.state["slots"]

    def walk(self):
        """The units in turn, as ``(index, slot)``: the slot holds the unit
        when it is yielded and until the next one is asked for."""
        for i, slot, wait, _ in self.turns():
            wait()
            yield i, slot

    def turns(self):
        """The units in turn, as ``(index, slot, wait, done)``.  ``wait()``
        before the first kernel that reads the slot, and not earlier: what
        comes before it runs while the unit is still crossing (bartorch
        ``slot_ready``, just before ``fused``).  ``done()`` after the last
        kernel that reads it: with one slot the next unit starts crossing
        behind that kernel, under the passes that follow it (bartorch
        ``slot_read``).  Not called, it is taken as done when the next unit
        is asked for."""
        st = self.state
        slots, copies = st["slots"], st["stream"]
        released, holds = st["released"], st["holds"]
        host, count, n = self.host, len(self.host), len(slots)
        ready: list = [None, None]
        main = None
        if copies is not None:
            main = torch.cuda.current_stream(self.device)
            # Queued work first: see _stream.run, and bartorch's
            # bartorch_cuda_wait_for_stream (src/csrc/abi/cuda.c).
            copies.wait_stream(main)

        def issue(i: int) -> None:
            slot = i % n
            if holds[slot] == i:
                return
            holds[slot] = i
            if copies is None:
                slots[slot].copy_(host[i])
                return
            with torch.cuda.stream(copies):
                was = released[slot]  # its last reader is done
                if callable(was):
                    if not was(copies):
                        copies.wait_stream(main)
                elif was is not None:
                    copies.wait_event(was)
                slots[slot].copy_(host[i], non_blocking=True)
                ready[slot] = torch.cuda.Event()
                ready[slot].record(copies)

        # Walked back and forth, an application finds the unit it starts
        # with already in its slot (as the slab walk in _stream.run).
        order = list(range(count))
        if st["reverse"]:
            order.reverse()
        st["reverse"] = not st["reverse"]
        for t, i in enumerate(order):
            slot = i % n
            issue(i)
            if n == 2 and t + 1 < count:
                issue(order[t + 1])  # crosses while unit i is used
            flag = {"done": False}

            def wait(slot=slot, hand=None) -> None:
                # ``hand(event)`` takes the event to wait for itself: a
                # kernel that waits before its own first reader.
                if ready[slot] is None:
                    return
                if hand is not None:
                    hand(ready[slot])
                else:
                    main.wait_event(ready[slot])

            def done(slot=slot, t=t, flag=flag, marked=None) -> None:
                # ``marked(stream)`` has the copies wait for an event the
                # kernel recorded behind its last reader, and says whether
                # there was one.
                if flag["done"]:
                    return
                flag["done"] = True
                if copies is not None:
                    released[slot] = marked
                    if marked is None:
                        released[slot] = torch.cuda.Event()
                        released[slot].record(main)
                    if n == 1 and t + 1 < count:
                        issue(order[t + 1])  # behind the last reader

            yield i, slots[slot], wait, done
            done()
        if copies is not None:
            copies.synchronize()


class _SetWalk(LinearOperator):
    """The Toeplitz normal operator with its function kept off the card and
    brought over a frequency set at a time.

    bartorch's streamed sets (src/csrc/substitute/nufft_finufft.c):
    ``host`` is its ``psf_host``, the sets side by side in page-locked host
    memory; ``slots`` its ``psf_slot``, two arrays on the card of one set
    each, made once and written into thereafter; ``_issue`` its
    ``issue_coset`` and the loop in ``_apply_native`` its ``fetch_coset``:
    the next set crosses on a stream of its own into the slot the set before
    last released, while this one is convolved, ordered against the kernels
    by events.  Without such a stream it is an ordinary copy into one slot.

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

    @property
    def _adds(self) -> str:
        """Where it is kept whether the units add into one answer, which is
        a kernel's own: with other factors around it is another kernel."""
        return f"adds {len(self.around[1]._factors()) if self.around else 0}"

    def _slots(self) -> list[torch.Tensor]:
        return _Crossing(self.host, self.device, self.state).slots

    @property
    def terms(self):
        """The sets, each reading the slot it is brought into."""
        if "_terms" not in self.__dict__:
            slots = self._slots()
            terms = []
            for i, make in enumerate(self.makers):
                term = make(slots[i % len(slots)])
                if self.around is not None:
                    term = self.around[0] @ term @ self.around[1]
                terms.append((1.0, term))
            self._terms = terms
        return self._terms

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
        from ._apply import _run

        terms = self.terms
        if x.device != self.device:
            raise ValueError(
                f"this operator was built for {self.device}, the input is on {x.device}"
            )
        from . import _runtime

        calls = _runtime.LINE_CALLS
        out = None
        # Where a unit is one generated line kernel, the units after the
        # first add into its answer (bartorch ZOut::store, paired.cu): no
        # volume of a unit's own, and no pass to add it.
        sure = self.state.get(self._adds)
        crossing = _Crossing(self.host, self.device, self.state)
        for i, _, wait, done in crossing.turns():
            before = (calls["fused"], calls["plain"])
            if out is not None and sure:
                # The kernel waits for the unit before its first middle
                # pass and marks its last: the unit crosses under the passes
                # before, the next one under the passes after (bartorch
                # slot_ready and slot_read).
                wait(hand=_runtime.lines_wait)
                _runtime.lines_mark()
                _runtime.tune_lines(keep=1)
                try:
                    y = _run(terms[i][1], x, out=out)
                finally:
                    _runtime.tune_lines(keep=0)
                ran = (calls["fused"], calls["plain"]) == (before[0] + 1, before[1])
                if y is out and ran:
                    done(marked=_runtime.lines_marked)
                    continue
                _runtime.lines_marked()  # clears what was asked
                if y is out:
                    raise RuntimeError("a unit did not add into the answer")
                # The answer was made elsewhere (a plan in slabs): it is
                # untouched, and the unit is taken again the plain way.
                del y
                sure = self.state[self._adds] = False
                before = (calls["fused"], calls["plain"])
            wait()
            y = _run(terms[i][1], x, out=into if out is None else None)
            if sure is None:
                one = (calls["fused"], calls["plain"]) == (before[0] + 1, before[1])
                # On a card: the switch is the card library's.
                sure = self.state[self._adds] = bool(
                    one
                    and x.device.type == "cuda"
                    and y.is_contiguous()
                    and self._one_kernel(terms[i][1], x)
                )
            out = y if out is None else out.add_(y)
            del y
        return out

    @staticmethod
    def _one_kernel(op, x) -> bool:
        from ._apply import _plan

        try:
            return len(_plan(op, x.device, torch.complex64).steps) == 1
        except Exception:
            return False


#: The Toeplitz normals alive now, by what they were made from.
_FUNCTIONS: dict = {}
#: Each frequency set made at the image's size (bartorch psf_decomposed);
#: False makes the doubled grid and cuts it, for tests.
BY_SET = True
#: Slots a streamed function crosses through; None: two while a slot is
#: within an eighth of the budget (a sixteenth left the pairs at 256^3 with
#: one under 8 GB: 166 against 119 ms for 0.6 GiB), else one.
#: bartorch has one (its second
#: cost 6 % of the memory for 6 % of the time there, d44b5d3c5); on the A40
#: at rank 4 one slot was 17 % slower at 192^3 and 40 % at 256^3 for 14 to
#: 16 % of the memory, since every crossing then waits for the unit before.
SLOTS = None


def _around(middle) -> LinearOperator:
    """The convolution whose function ``middle`` is, where it knows the
    transform and the zero-filling beside it; else ``middle`` itself."""
    if "_sides" not in middle.__dict__:
        return middle
    F, Z = middle._sides
    N = Z.H @ F.H @ middle @ F @ Z
    N._middle = middle
    return N


def _slots(slot: int, device: torch.device) -> int:
    """How many units of a function kept on the host, `slot` bytes each, a
    card holds at a time: two, one of them on its way, where that is cheap."""
    if SLOTS is not None:
        return SLOTS
    from . import _stream

    s = _stream._SETTINGS.get()
    budget = int(_stream.free_memory(device) * (1.0 - s.headroom))
    if s.budget is not None:
        budget = min(budget, s.budget)
    return 2 if slot <= budget // 8 else 1


def _pairs_fit(pair: int, on_host: bool, device: torch.device) -> bool:
    """Whether the pair kernels are a default: what they hold on the card, the
    slots of a pair (`pair` bytes each) or all four pairs of a small function,
    takes at most half of the budget.  The slots are those the walk will take:
    counted as two where it takes one, 256^3 at rank 4 under 2 GB went to the
    sets (A40, 2 coils: 648 ms and 4900 MiB, against 166 ms and 3360 MiB for
    the pairs in one slot)."""
    from . import _stream

    s = _stream._SETTINGS.get()
    budget = int(_stream.free_memory(device) * (1.0 - s.headroom))
    if s.budget is not None:
        budget = min(budget, s.budget)
    return pair * (_slots(pair, device) if on_host else 4) <= budget // 2


#: The number of axes folded while a function is made; None: from memory.
FOLDS = None
#: The plan a function is made with; None: the operator's own tolerance
#: and upsampling, as bartorch makes its sets (``psf_conf`` in
#: src/csrc/substitute/psf.c).  A tighter function buys nothing while A^H y
#: is made at the operator's tolerance (audit, 2026-12-23: CG against an
#: all-tight solve differs 6.3e-2 with a function at 1e-6 and 6.4e-2 at
#: 1e-3), and costs twice the time and four times the fine grid (cloud CPU,
#: 96^3, rank 4: 5.5 s against 2.4 s).  The octet's stays tight.
PSF_TOLERANCE = None
PSF_UPSAMPLING = None


def _psf_settings(nufft, tight: bool = False) -> tuple[float, float]:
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
    if tight:
        tolerance, upsampling = min(tolerance, 1e-6), 2.0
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
    toeplitz : bool
        Apply ``A.N`` (and ``A.H @ A`` inside a product) without gridding.
    psf_tolerance, psf_upsampling : float, optional
        The settings the Toeplitz function is made with: the defaults
        (1e-3, 1.25) unless the operator's are looser; a tighter operator
        does not tighten its function unless asked here.
    tolerance, upsampling : float
        FINUFFT's requested accuracy and oversampling of its fine grid
        (cuFINUFFT supports 1.25 and 2).
    max_batch : int
        CUDA only: how many batch entries share one FFT, which sets the
        size of cuFINUFFT's fine grid on the card; 0 lets it choose.
    low_memory : bool
        CUDA only: keep one cuFINUFFT plan on the card instead of one per
        direction.  Alternating forward and adjoint then remakes the plan
        each time (about four times slower); the Toeplitz normal operator
        is unaffected.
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
        toeplitz: bool = True,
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
        if toeplitz not in (True, False, "sets", "grid", "pairs", "octet", "lines"):
            raise ValueError(
                'toeplitz is True, False, "sets", "grid", "pairs", "octet" or "lines"'
            )
        #: How the Toeplitz function is kept: float32, or ``torch.bfloat16``
        #: for half the memory at a rounding of 2^-9 of each value (bartorch
        #: keeps a streamed function that way: bf16_enabled in
        #: src/csrc/substitute/nufft_finufft.c).  Follows ``low_memory``
        #: unless given.
        self.storage = storage or (torch.bfloat16 if low_memory else None)
        #: Whether a subspace function is kept only where the samples reach
        #: (bartorch's ``compress_psf``).  What is dropped is small but not
        #: zero: measured here on radial samples it costs 0.3 to 0.9 % of
        #: A^H A on an image that fills the field of view to its edges, and
        #: 1e-8 on one that does not.  So it follows ``low_memory`` unless
        #: given, where bartorch has it on throughout.
        self.compress = bool(low_memory) if compress is None else bool(compress)
        ndim = traj.shape[-1]
        if ndim not in (1, 2, 3) or len(image_shape) < ndim:
            raise ValueError(
                f"a trajectory {tuple(traj.shape)} does not sample an image of shape {tuple(image_shape)}"  # noqa: E501
            )
        #: What a derivative was asked for of: trajectory, weights, basis.
        given = (traj, weights, basis)
        if any(recorded(v) for v in given if v is not None):
            self._live = given
            traj, weights, basis = (v if v is None else constant(v) for v in given)
        self.traj = traj
        self.spatial = tuple(image_shape[-ndim:])
        #: What is transformed together; with a basis, one coefficient of it.
        self.batch = tuple(image_shape[:-ndim])
        self.samples = tuple(traj.shape[:-1])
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
        self.toeplitz = toeplitz
        #: Whether the sets' function is streamed from the host: None, on a card.
        self._stream_sets: bool | None = None
        #: The pair kernels' function in host memory, a pair on the card at a
        #: time: None lets its size decide, True and False force it.
        self._stream_pairs: bool | None = None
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

    def _normal(self) -> LinearOperator:
        if self.adjoint or not self.toeplitz:
            return self._squared()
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

    def _count_costs(self, out: LinearOperator) -> None:
        """What every schedule this normal operator could have taken is
        estimated to cost (``_cost.py``), kept with the one that was taken
        for ``plan()`` to print.  It decides nothing."""
        from . import _paired, _runtime

        if self.basis is not None or any(self._whole_axes()):
            return
        device = self.traj.device
        has = {}
        if device.type == "cuda":
            if len(self.spatial) == 3:
                has["pairs"] = _paired.takes(self.spatial, 1)
                has["octet"] = _paired.octet_grid(self.spatial)
            long = tuple(_runtime.line_length(2 * n - 1) for n in self.spatial)
            has["lines"] = long if all(long) else None
        if isinstance(out, _paired.Pairs):
            chosen = "pairs"
        elif isinstance(out, _paired.Octet):
            chosen = "octet"
        elif self.toeplitz == "lines" or self._panels():
            chosen = "lines"
        elif getattr(out, "_sets", False) or isinstance(out, _SetWalk):
            chosen = "sets"
        else:
            chosen = "doubled grid"
        try:
            out._costs = {
                "spatial": self.spatial,
                "has": has,
                "chosen": chosen,
                "device": device.type,
            }
        except AttributeError:
            pass

    def _narrow(self, places: int):
        """The type a real function across coefficients is kept in on a
        card: bfloat16 unless asked, as bartorch keeps its sets (``to_bf16``
        in src/csrc/substitute/nufft_finufft.c), once it is large enough to
        matter.  The x pass reads the function once for every coil, so it
        is half of that traffic too."""
        if self.storage is not None or self.basis is None:
            return self.storage
        count = self.basis.shape[0]
        large = 4 * places * count * (count + 1) // 2 > (16 << 20)
        return torch.bfloat16 if large and self.traj.device.type == "cuda" else None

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
            self.compress,
            self._stream_sets,
            self._stream_pairs,
            self._splits,
            self._part,
            self._scale,
            repr(_stream._SETTINGS.get()),
        )

    def _toeplitz_made(self) -> LinearOperator:
        ndim = len(self.spatial)
        # An axis along which every sample lies on the grid is periodic at
        # the image's own size: it is not doubled, and has one set.
        whole = self._whole_axes()
        by_sets = any(whole) or self._by_sets(self.traj.device)
        if not by_sets:
            whole = (False,) * ndim
        big = tuple(n if w else 2 * n for n, w in zip(self.spatial, whole, strict=True))
        axes = tuple(range(ndim))
        # The point-spread function, once, at a tighter tolerance than the
        # transform itself: its error would otherwise repeat every iteration.  Its
        # plan and fine grid leave the card when this function returns.
        double = torch.tensor(
            [1.0 if w else 2.0 for w in reversed(whole)], device=self.traj.device
        )
        # Tight only for the octet's function (decided below, before any
        # plan is made: the plans are made when first run).
        tight = {"on": False}

        # The plan for the doubled grid, made when first run: the sets made
        # one at a time never ask for it.
        psf_points = _LaterPoints(
            lambda: _Points(self.traj * double, big, *_psf_settings(self, tight["on"]))
        )
        device = self.traj.device
        if self.weights is None:
            energy = torch.full(
                (self._points.count,),
                self._scale**2,
                dtype=torch.complex64,
                device=device,
            )
        else:
            energy = (
                (self.weights.abs() ** 2).to(torch.complex64).reshape(-1).contiguous()
            )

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

        if self._part is not None or self.toeplitz == "lines" or self._panels():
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
        F = FFT(self.ishape, axes=tuple(range(lead, len(self.ishape))), centred=True)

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
                scale = [2.0 if a in rest else 1.0 for a in reversed(range(ndim))]
                scale = torch.tensor(scale, device=device)
                small["points"] = _Points(
                    self.traj * scale, grid, *_psf_settings(self, tight["on"])
                )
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

        def phased(bits, middle: LinearOperator) -> LinearOperator:
            """``middle`` between a set's linear phase and its conjugate.  The
            phase is a ramp per axis, kept as that: an array per axis, not a
            volume per set (bartorch computes it where it is applied)."""
            op = F.H @ middle @ F
            if all(whole):
                return op  # one set, no phase: a Cartesian normal
            for axis, (n, bit) in enumerate(zip(self.spatial, bits, strict=True)):
                r = torch.arange(n, device=device, dtype=torch.float32) - n // 2
                ramp = torch.polar(torch.ones_like(r), -math.pi * bit * r / n)
                P = _Ramp(ramp.reshape(n, *(1,) * (ndim - 1 - axis)), self.ishape)
                op = P.H @ op @ P
            return op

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
            # Nor has a function of a few MiB (a stack's plane: 0.1 MiB)
            # anything to gain from living on the host.
            entries = 1
            if self.basis is not None:
                count = self.basis.shape[0]
                entries = count * (count + 1) // 2
                entries *= 1 if _basis_is_real(self.basis) else 2
            held = 4 * len(every) * entries * math.prod(self.spatial)
            streamed = device.type == "cuda" and len(every) > 1 and held > (16 << 20)
        # bartorch's pair kernels, where asked for and where they exist: a
        # real function on a cubic grid they were compiled for.
        paired = pairs_on_host = False
        if self.toeplitz == "pairs" or (
            self.toeplitz is True and device.type == "cuda"
        ):
            from . import _paired, _stream

            count = 1 if self.basis is None else self.basis.shape[0]
            paired = (
                device.type == "cuda"
                and len(every) == 8
                and (self.basis is None or _basis_is_real(self.basis))
                and _paired.takes(self.spatial, count)
            )
            if self.toeplitz == "pairs" and not paired:
                raise ValueError(
                    "toeplitz='pairs' needs a card, a real function, three "
                    "axes off the grid, and a cubic size and a number of "
                    "coefficients paired_cuda.so was built for"
                )
            if paired:
                # As in bartorch (nufft_finufft.c: psf_host, unit 2, to_bf16):
                # the function stays in page-locked host memory in bfloat16
                # and a pair of sets at a time is on the card, in two slots.
                # Only a function of a few MiB is resident whole.
                entries = count * (count + 1) // 2
                function_bytes = 4 * 8 * entries * math.prod(self.spatial)
                pairs_on_host = (
                    function_bytes > (16 << 20)
                    if self._stream_pairs is None
                    else bool(self._stream_pairs)
                )
                self._pairs_kept = self.storage or (
                    torch.bfloat16 if pairs_on_host else None
                )
            if paired and self.toeplitz is True:
                # RTX 4060, 192^3, everything resident: 4 coils 72 ms
                # against 247 ms for the generated set kernels, same result
                # to 5e-7; 4 coefficients 62 ms against 234 ms.
                size = 2 if self._pairs_kept is torch.bfloat16 else 4
                pair = 2 * size * entries * math.prod(self.spatial)
                paired = _pairs_fit(pair, pairs_on_host, device)
            if paired:
                streamed = False
        # bartorch's octet kernels, by hand for now: all eight sets at once
        # for one coefficient, on a grid whose axes need not be equal.
        # RTX 4060, 4 coils: 192^3 65.7 ms (pairs 72, sets 248); 128x160x192
        # 40.5 ms (sets 107); 64^3 1.2 ms (sets 3.4); same result to 9e-7.
        # So they are the default where they exist and their function, on
        # the zero-filled grid, fits half of the budget.
        octet = False
        if self.toeplitz == "octet" or (
            self.toeplitz is True and device.type == "cuda"
        ):
            from . import _paired, _stream

            grid = (
                _paired.octet_grid(self.spatial)
                if device.type == "cuda" and len(every) == 8 and self.basis is None
                else None
            )
            octet = grid is not None
            if self.toeplitz == "octet" and not octet:
                raise ValueError(
                    "toeplitz='octet' needs a card, three axes off the grid, "
                    "no basis, and axes of at most half the longest length "
                    "paired_cuda.so was built for"
                )
            if octet and self.toeplitz is True:
                # The function, and what one coil's passes hold in transit.
                need = 4 * math.prod(grid)
                need += 8 * grid[0] * self.spatial[2] * (self.spatial[1] + grid[1])
                settings = _stream._SETTINGS.get()
                budget = int(_stream.free_memory(device) * (1.0 - settings.headroom))
                if settings.budget is not None:
                    budget = min(budget, settings.budget)
                octet = need <= budget // 2
            if octet:
                streamed = paired = False
                tight["on"] = True

        def on_host(entries: tuple, dtype: torch.dtype, tail=None) -> torch.Tensor:
            return torch.empty(
                (len(every), *entries, *(tail or self.spatial)),
                dtype=dtype,
                pin_memory=torch.cuda.is_available(),
            )

        if self.basis is None:
            T = later(energy, True)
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
            if octet:
                from . import _paired

                def sets():
                    host = on_host((), torch.float32)
                    for i, bits in enumerate(every):
                        _into(host[i], restricted(T, bits))
                    return host

                exact = None
                if _paired.EXACT:
                    volume = math.prod(self.spatial)
                    # Positions in radians per pixel, x first, from the
                    # trajectory as given and not from its floats; bartorch's
                    # tolerance (nufft_finufft.c, 1e-6).
                    k = self.traj.detach().reshape(-1, ndim).double()
                    sizes = tuple(reversed(self.spatial))
                    exact = (
                        torch.stack(
                            [k[:, i] * (2 * math.pi / sizes[i]) for i in range(ndim)]
                        ),
                        None if self.weights is None else energy.real.double() * volume,
                        1e-6,
                        float(self.upsampling),
                    )
                try:
                    return _paired.Octet(self.ishape, sets, device, exact=exact)
                except RuntimeError:
                    if self.toeplitz == "octet":
                        raise
                    # The card could not make them after all: the sets.
                    self.toeplitz = "sets"
                    try:
                        return self._toeplitz()
                    finally:
                        self.toeplitz = True
            if paired:
                kept = self._pairs_kept
                if pairs_on_host:
                    held = on_host((1,), kept or torch.float32)
                    for i, bits in enumerate(every):
                        _into(held[i, 0], restricted(T, bits))
                    del T
                    return _paired.Pairs(self.ishape, held, device=device)
                held = torch.stack([restricted(T, bits) for bits in every])[:, None]
                if kept is not None:
                    held = held.to(kept)
                return _paired.Pairs(self.ishape, held.contiguous())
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
            energy = energy.reshape(*B.shape[1:], -1)
            kept = self.storage if real else None
            # Only the places the samples reach, where that pays: bartorch's
            # rule in ``install_psf``, what is given back against what the
            # table of places costs.  The table here is 4 bytes a place and
            # one for all the sets.
            mask = places = None
            tail = self.spatial
            if self.compress and not paired and not all(whole):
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
            elif paired and pairs_on_host:
                kept = self._pairs_kept
                parts = on_host((count * (count + 1) // 2,), kept or torch.float32)
            elif paired:
                # Made in place in the type it is kept in: no second copy
                # while the sets are gathered or narrowed to bfloat16.
                parts = torch.empty(
                    (len(every), count * (count + 1) // 2, *self.spatial),
                    dtype=kept or torch.float32,
                    device=device,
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
            for b in range(count):
                for a in range(b + 1):
                    pair = (energy * (B[a].conj() * B[b])[..., None]).contiguous()
                    t = later(pair.to(torch.complex64), real)
                    for part, bits in zip(parts, every, strict=True):
                        r = restricted(t, bits)
                        _into(
                            part[a + b * (b + 1) // 2], r if mask is None else r[mask]
                        )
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
            if paired:
                return _paired.Pairs(self.ishape, parts, device=device)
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
        grid run as panels of lines: on the CPU, where the cost model finds it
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
        if device.type == "cuda":
            return self._shared_on_a_card()
        whole = self._whole_axes()
        if (
            self.toeplitz is not True
            or len(self.spatial) not in (2, 3)
            or all(whole)
            or getattr(self, "_sets_only", False)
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
        s = _stream._SETTINGS.get()
        budget = s.budget
        if budget is None:
            budget = int(_stream.free_memory(device) * (1.0 - s.headroom))
        held = _cost.shared(self.spatial, rank, real, host=True, lengths=long)
        return _cost.accepted(held, _cost.streamed(self.spatial, rank, real), budget)

    def _shared_on_a_card(self) -> bool:
        """Whether A^H A is, by default on a card, the generated convolution
        on the zero-filled grid with every pass shared: in 3-D, with a real
        subspace basis, while the whole function and the kernel's volumes
        take at most half of the memory budget (``_units_for``).  Memory
        first: where that does not fit, bartorch's pair kernels with their
        streamed function stay the default, which hold a third less.

        A40, rank 4, whole card, time and peak: 192^3 with 4 coils, 73 ms
        and 2954 MiB against 108 ms and 2010 MiB for the pairs; 256^3 with 2
        coils, 70 ms and 6272 MiB against 119 ms and 4000 MiB; with 6 coils,
        258 against 349 ms.  With one coefficient the octet kernels are the
        same schedule by hand and keep their place.
        """
        from . import _runtime

        device = self.traj.device
        if not (
            self.toeplitz is True
            and device.type == "cuda"
            and len(self.spatial) == 3
            and self.basis is not None
            and 2 <= self.basis.shape[0] <= 8
            and _basis_is_real(self.basis)
            and not getattr(self, "_sets_only", False)
            and not any(self._whole_axes())
            and self._stream_sets is None
            and self._stream_pairs is None
            and self._splits == 0
            and _runtime.lines() is not None
            and all(_runtime.line_length(2 * n - 1) for n in self.spatial)
        ):
            return False
        return self._units_for(device) == 0

    def _by_sets(self, device: torch.device) -> bool:
        """Whether A^H A walks the frequency sets (lean) or transforms the
        doubled grid (one pair of transforms instead of 2^d pairs).

        Measured: on the CPU the sets are as fast or faster and far leaner
        (3-D, 8 coils, 4 coefficients, 64^3: 192 MiB against 1024 MiB), so
        they are always used there.  On an RTX 4060 a 2-D operator is bound
        by the number of launches and the doubled grid is about twice as
        fast (8 x 256^2: 1.1 to 1.7 ms against 2.9 to 7.3 ms) for 12 MiB
        more.  In 3-D (8 x 96^3) the sets are leaner, 106 MiB against 113,
        93 with a bfloat16 function and 80 in slabs of two coils, and run
        in 32 to 49 ms against 34 to 41: memory decides, as in bartorch.
        So on a card: the doubled grid in 1-D and 2-D while one coil of it
        fits a tenth of the memory budget, the sets otherwise.
        ``toeplitz="sets"`` or ``"grid"`` decides by hand.
        """
        if self.toeplitz in ("sets", "grid", "pairs", "octet", "lines"):
            return self.toeplitz != "grid"
        ndim = len(self.spatial)
        if device.type != "cuda" or ndim == 3:
            return True
        from . import _stream

        coil = 2 * 8 * 2**ndim * math.prod(self.ishape[1:] or self.ishape)
        settings = _stream._SETTINGS.get()
        budget = int(_stream.free_memory(device) * (1.0 - settings.headroom))
        if settings.budget is not None:
            budget = min(budget, settings.budget)
        return coil > budget // 10

    def _units_for(self, device: torch.device) -> int:
        """The fewest axes taken by parity for which what the zero-filled
        convolution holds on a card for one coil stays within half of the
        memory budget: none is every set at once, each one more halves the
        function on the card (its units cross from host memory through the
        slots) and the volumes between the passes.  A schedule asked for by
        name is still held to the budget (A40, 256^3, rank 4: ``lines``
        took 10.7 GiB under a budget of 8)."""
        if device.type != "cuda":
            return 0
        from . import _cost, _stream

        s = _stream._SETTINGS.get()
        budget = int(_stream.free_memory(device) * (1.0 - s.headroom))
        if s.budget is not None:
            budget = min(budget, s.budget)
        ndim = len(self.spatial)
        rank = 1 if self.basis is None else self.basis.shape[0]
        real = self.basis is None or _basis_is_real(self.basis)
        narrow = self._narrow(math.prod(2 * n for n in self.spatial))
        each = 2 if narrow == torch.bfloat16 else _cost.REAL
        held = _cost.shared(self.spatial, rank, real, each)
        splits = 0
        while held > budget // 2 and splits < ndim:
            splits += 1
            unit = 2 ** (ndim - splits)
            held = _cost.streamed(self.spatial, rank, real, each, unit=unit)
        return splits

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
            splits = max(min(int(self._splits), ndim), self._units_for(device))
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
        if one_set is not None:

            def function(e: torch.Tensor) -> torch.Tensor:  # noqa: F811
                out = torch.empty(long, dtype=torch.complex64, device=device)
                for bits in itertools.product((0, 1), repeat=folds):
                    places = tuple(slice(bit, None, 2) for bit in bits)
                    out[places] = one_set(e, bits) * 2**folds
                return out

        full = (*self.ishape[:lead], *long)
        if self.basis is None:
            middle = Diagonal(
                function(energy).real.contiguous(), full, storage=self.storage
            )
        else:
            # The function of every pair of coefficients, upper triangle
            # only, real when the basis is (as in _on_the_doubled_grid).
            B = self.basis
            count = B.shape[0]
            real = _basis_is_real(B)
            kept = self._narrow(math.prod(full[lead:])) if real else None
            # Made in the type it is kept in, a set at a time into its
            # places (bartorch ``to_bf16``): a whole function in float32
            # beside its bfloat16 copy was the peak of the setup (A40,
            # 192^3, rank 4: 5202 MiB).
            T = torch.empty(
                (count * (count + 1) // 2, *long),
                dtype=kept or (torch.float32 if real else torch.complex64),
                device=device,
            )
            energy = energy.reshape(*B.shape[1:], -1)
            for b in range(count):
                for a in range(b + 1):
                    pair = (energy * (B[a].conj() * B[b])[..., None]).contiguous()
                    pair = pair.to(torch.complex64)
                    entry = T[a + b * (b + 1) // 2]
                    if one_set is None:
                        t = function(pair)
                        entry.copy_(t.real if real else t)
                        del t
                        continue
                    for bits in itertools.product((0, 1), repeat=folds):
                        places = tuple(slice(bit, None, 2) for bit in bits)
                        t = one_set(pair, bits) * 2**folds
                        entry[places] = t.real if real else t
                        del t
            middle = Mix(T, full, axis=lead - 1, storage=kept, packed=True)
        middle._why = (
            f"one convolution on the grid zero-filled to {long}: the passes "
            "along all axes but one are shared"
        )
        if any(whole):
            on = ", ".join(
                n for n, w in zip("zyx"[3 - ndim :], whole, strict=True) if w
            )
            middle._why += (
                f"; every sample lies on the grid along {on}, no doubling along it"
            )
        if "_stack_why" in self.__dict__:
            middle._why = f"{self._stack_why}; {middle._why}"
        Z = Pad(self.ishape, full, corner=True)
        F = FFT(full, axes=tuple(range(lead, len(full))), centred=False)
        middle._sides = (F, Z)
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
        scale = [1.0 if a < splits else 2.0 for a in reversed(range(ndim))]
        scale = torch.tensor(scale, device=device)
        points = _Points(self.traj * scale, grid, *_psf_settings(self))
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
            entries, pairs = (), [None]
        else:
            B = self.basis
            count = B.shape[0]
            entries = (count * (count + 1) // 2,)
            energy = energy.reshape(*B.shape[1:], -1)
            pairs = [(a, b) for b in range(count) for a in range(b + 1)]
        host = torch.empty(
            (len(every), *entries, *size),
            dtype=kept or (torch.float32 if real else torch.complex64),
            # A device's own unit stays on it: nothing takes turns.
            device=None if self._part is None else device,
            pin_memory=self._part is None and device.type == "cuda",
        )
        unit_function = self._alone(splits, size)
        alone = unit_function is not None

        for e, pair in enumerate(pairs):
            if pair is None:
                w = energy
            else:
                a, b = pair
                w = (energy * (B[a].conj() * B[b])[..., None]).contiguous()
                w = w.to(torch.complex64)
            if alone:
                for u, bits in enumerate(every):
                    part = unit_function(w, bits)
                    part = part.real if real else part
                    if pair is None:
                        _into(host[u], part)
                    else:
                        _into(host[u, e], part)
                del part
                continue
            t = function(w)
            # A unitary transform at half the length is 2^(1/2) the larger
            # one's at the frequencies it has, there and back: a half.
            t = (t.real if real else t) / 2**splits
            for u, bits in enumerate(every):
                part = t
                for axis, bit in enumerate(bits):
                    part = part.narrow(axis, 0, 2 * self.spatial[axis])
                    index = torch.arange(bit, part.shape[axis], 2, device=device)
                    part = part.index_select(axis, index)
                if pair is None:
                    _into(host[u], part)
                else:
                    _into(host[u, e], part)
            del t, part
        Z = Pad(self.ishape, full, corner=True)
        F = FFT(full, axes=tuple(range(lead, len(full))), centred=False)

        def ramps(bits) -> LinearOperator | None:
            out = None
            # A ramp along every split axis, of ones for the even
            # frequencies: one form of kernel for all the units.
            for axis, bit in enumerate(bits):
                n = self.spatial[axis]
                phase = -math.pi * bit * torch.arange(n, device=device) / n
                ramp = torch.polar(torch.ones(n, device=device), phase)
                ramp = ramp.reshape(n, *(1,) * (ndim - 1 - axis))
                R = _Ramp(ramp.to(torch.complex64), self.ishape)
                out = R if out is None else out @ R
            return out

        def unit(w, bits) -> LinearOperator:
            if self.basis is None:
                K = Diagonal(w, full, storage=kept)
            else:
                K = Mix(w, full, axis=lead - 1, storage=kept, packed=True)
            if self._part is not None:
                K._why = (
                    f"one of {2**splits} parts of the grid zero-filled to {long}, by "
                    f"parity along the first {splits} axes; the others are on "
                    "other devices"
                )
            core = Z.H @ F.H @ K @ F @ Z
            R = ramps(bits)
            return core if R is None else R.H @ core @ R

        if self._part is not None:
            return unit(host[0], self._part)
        makers = [lambda w, bits=bits: unit(w, bits) for bits in every]
        walk = _SetWalk(self.ishape, host, makers, device)
        # Each unit has a kernel that loads through a model's Jacobian.
        walk.state["matrix"] = self.basis is not None and ndim == 3
        walk.state["why"] = (
            f"{len(every)} units of the grid zero-filled to {long}: the first "
            f"{splits} axes by parity at the image's length, the others shared"
        )
        return walk

    def _on_the_doubled_grid(self, transfer, energy, big) -> LinearOperator:
        """Pad to the doubled grid, transform, multiply, transform, crop."""
        ndim = len(self.spatial)
        device = self.traj.device
        lead = len(self.ishape) - ndim
        full = (*self.ishape[:lead], *big)
        if self.basis is None:
            middle = Diagonal(
                transfer(energy).real.contiguous(), full, storage=self.storage
            )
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
            energy = energy.reshape(*B.shape[1:], -1)
            for b in range(count):
                for a in range(b + 1):
                    pair = (energy * (B[a].conj() * B[b])[..., None]).contiguous()
                    t = transfer(pair.to(torch.complex64))
                    T[a + b * (b + 1) // 2] = t.real if real else t
            middle = Mix(
                T,
                full,
                axis=lead - 1,
                storage=self.storage if real else None,
                packed=True,
            )
        P = Pad(self.ishape, full)
        F = FFT(full, axes=tuple(range(lead, len(full))), centred=True)
        middle._why = self.__dict__.get("_stack_why")
        return P.H @ F.H @ middle @ F @ P

    #: The parities of the first axes whose frequencies A^H A is made of, when
    #: devices divide its function (``_distributed``); None for all of it.
    _part: tuple[int, ...] | None = None

    def _divides(self, count: int, maps: int, low_memory: bool | None) -> int:
        """Along how many axes ``count`` devices should divide the function of
        A^H A by parity, ``maps`` being the bytes of all the coil maps: a
        device then holds a part of the function and the maps of that many
        devices, for the same work in all but the passes that the parts of an
        axis no longer share.

        One axis costs no transform (two of n for one of 2n along z), and is
        divided where it leaves a device with less.  Radial, rank 4, 8 coils,
        64x160x128, one CPU core: 2.85 s whole, 3.48 s in two parts, 6.24 s in
        four.  So more only where what is left does not fit half of the memory
        budget, as in ``_units_for``, or by hand (``low_memory``).
        """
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
            or getattr(self, "_sets_only", False)
            or any(self._whole_axes())
            or self._stream_sets is not None
            or self._stream_pairs is not None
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
        function = each * rank * (rank + 1) // 2 * math.prod(2 * m for m in n)
        s = _stream._SETTINGS.get()
        budget = int(_stream.free_memory(device) * (1.0 - s.headroom))
        if s.budget is not None:
            budget = min(budget, s.budget)

        def fits(splits: int) -> bool:
            unit = 2 ** (3 - splits)
            held = _cost.streamed(n, rank, real, each, unit=unit, slots=1)
            return held <= budget // 2

        splits = 0
        while splits < 3 and count % 2 ** (splits + 1) == 0:
            parts = 2 ** (splits + 1)
            if function // parts <= maps * (parts // 2) // count:
                break  # the maps of more devices weigh more than what goes
            if splits and not low_memory and fits(splits):
                break
            splits += 1
        if device.type == "cuda" and splits and not fits(splits):
            return 0  # each card streams the whole function from its host
        return splits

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

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.traj.device:
            raise ValueError(
                f"the input is on {x.device} but the trajectory of {self!r} is on {self.traj.device}"  # noqa: E501
            )
        self._take_turn()
        return self._transform(x) if self.basis is None else self._expand(x)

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
        self._points.run(adjoint, batch, *((out, x) if adjoint else (x, out)))
        return out.mul_(1.0 / math.sqrt(math.prod(self.spatial)))

    def _ramp(self, d: int) -> torch.Tensor:
        """``-2 pi i r_d / N_d`` over the image, for coordinate ``d`` of the
        trajectory, the first of which is along the image's last axis."""
        axis = len(self.spatial) - 1 - d
        n = self.spatial[axis]
        r = torch.arange(n, device=self.traj.device, dtype=torch.float32) - n // 2
        return (-2j * math.pi / n * r).reshape(n, *(1,) * d)

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        """``_transform`` and ``_expand``, recorded."""
        traj, weights, basis = self._live
        device, axis = self.traj.device, len(self.batch)
        w = None if weights is None else torch.broadcast_to(weights.to(device), self.samples)  # fmt: skip # noqa: E501
        if self.adjoint and w is not None:
            x = x * w.conj()
        if basis is None:
            y = Samples.apply(x, traj, self, self.adjoint)
        else:
            frames = (*basis.shape[1:], *(1,) * (len(self.samples) - basis.dim() + 1))
            rows = [row.reshape(frames) for row in basis.to(device)]
            if self.adjoint:
                parts = [Samples.apply(x * r.conj(), traj, self, True) for r in rows]
                y = torch.stack(parts, axis)
            else:
                y = sum(
                    r * Samples.apply(x.select(axis, a), traj, self, False)
                    for a, r in enumerate(rows)
                )
        return y if self.adjoint or w is None else y * w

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

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        batch = math.prod(self.batch)
        shape = (*self.batch, *(self.spatial if self.adjoint else self.samples))
        out = torch.empty(shape, dtype=torch.complex64, device=x.device)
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


class _SenseNUFFT(LinearOperator):
    """``NUFFT @ Multiply(maps)`` (or its adjoint) on an NVIDIA card as one
    step: the coil maps are applied where cuFINUFFT moves between the image
    and its oversampled grid, and the weights on the samples in place, so the
    stack of coil images is never stored.  With a basis, a coefficient at a
    time (bartorch ``nufft_fi_adjoint``, src/csrc/substitute/nufft_finufft.c),
    its row of the basis multiplied into the weights: neither the coil images
    of the other coefficients nor its own are stored."""

    _native = True
    _label = "cuFINUFFT, coil maps and weights fused"

    def __init__(self, nufft: NUFFT, maps: torch.Tensor) -> None:
        self.nufft, self.maps = nufft, maps
        self.adjoint = nufft.adjoint
        image, samples = nufft.spatial, (maps.shape[0], *nufft.samples)
        if nufft.basis is not None:
            image = (nufft.basis.shape[0], *image)
        self.ishape, self.oshape = (
            (samples, image) if self.adjoint else (image, samples)
        )

    @staticmethod
    def match(
        first: LinearOperator, second: LinearOperator, device: torch.device
    ) -> _SenseNUFFT | None:
        """The fused step for two consecutive factors (in order of
        application), where one exists."""
        if device.type != "cuda":
            return None
        if isinstance(second, NUFFT) and not second.adjoint:
            nufft, mult = second, first
        elif (
            isinstance(first, NUFFT) and first.adjoint and isinstance(second, _Adjoint)
        ):
            nufft, mult = first, second.op
        else:
            return None
        if not isinstance(mult, Multiply) or len(nufft.batch) != 1:
            return None
        w, image, maps = mult.weights, nufft.spatial, (*nufft.batch, *nufft.spatial)
        if nufft.basis is not None:  # the maps are shared by the coefficients
            image = (nufft.basis.shape[0], *image)
            maps = (*nufft.batch, 1, *nufft.spatial)
            if nufft.batch == (1,) and w.dim() == len(maps) and 1 in mult._constant:
                w = w[:, :1]  # one coil: ``Multiply`` repeated it for each
        if (
            mult.pairs
            or w.dtype != torch.complex64
            or tuple(w.shape) != maps
            or tuple(mult.ishape) != tuple(image)
        ):
            return None
        return _SenseNUFFT(nufft, w.reshape(*nufft.batch, *nufft.spatial))

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        n = self.nufft
        n._take_turn()
        if x.device != n.traj.device or self.maps.device != x.device:
            raise ValueError(
                f"the input is on {x.device}, the trajectory of {n!r} on {n.traj.device} "  # noqa: E501
                f"and the coil maps on {self.maps.device}"
            )
        out = torch.empty(self.oshape, dtype=torch.complex64, device=x.device)
        x = x.contiguous()
        scale = n._scale if n.weights is None else 1.0
        image, samples = (out, x) if self.adjoint else (x, out)
        run = n._points.run_sense
        if n.basis is None:
            run(self.adjoint, image, samples, self.maps, n.weights, scale)
            return out
        B = n.basis
        frames = (*B.shape[1:], *(1,) * (len(n.samples) - B.dim() + 1))
        part = None if self.adjoint or len(B) == 1 else torch.empty_like(out)
        for a in range(B.shape[0]):
            row = B[a].reshape(frames)
            row = row.expand(n.samples) if n.weights is None else row * n.weights
            row = row.to(torch.complex64).contiguous()
            if self.adjoint:
                run(True, image[a], samples, self.maps, row, scale)
            else:  # the first lands in place, the others are added to it
                into = part if a else out
                run(False, image[a], into, self.maps, row, scale)
                if a:
                    out.add_(part)
        return out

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
    first = transforms[0]
    grid = 8 * math.prod(math.ceil(first.upsampling * n) for n in first.spatial)
    grid *= max(1, math.prod(first.batch))
    settings = _stream._SETTINGS.get()
    budget = int(_stream.free_memory(device) * (1.0 - settings.headroom))
    if settings.budget is not None:
        budget = min(budget, settings.budget)
    resident = 2 * grid * len(transforms) <= budget // 4
    group = {"resident": resident, "last": None}
    for t in transforms:
        t._group = t.H._group = group
    mib = grid / 2**20
    if resident:
        return f"{len(transforms)} items, each with its cuFINUFFT plan on the card (about {mib:.0f} MiB a plan)"  # noqa: E501
    return (
        f"{len(transforms)} items take turns on the card: one cuFINUFFT plan "
        f"resident (about {mib:.0f} MiB) instead of {len(transforms)}"
    )
