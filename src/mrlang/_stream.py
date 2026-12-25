"""Slabs, streams and the memory budget.

An operator whose factors never mix some axis (the coils, typically) can be
applied a slab of that axis at a time: each slab runs the *same* kernel as
the whole operator, on sliced weights, so nothing is compiled for it.  That
is what lets an operator work on data larger than the card:

- weights that stay in host memory (a bank of coil maps) cross a slab at a
  time into two staging buffers, on a second stream, so the transfer of slab
  ``k + 1`` overlaps the arithmetic of slab ``k`` (the "dual stream");
- a fused kernel's temporary is the size of a slab, not of the bank;
- inputs and outputs that carry the axis (k-space) may stay on the host too.

This is on by default and planned from the memory that is free when the
operator is applied, less a headroom that is always left alone.  When
everything is on the device and fits, the operator runs whole, as before.
``mr.memory(...)`` overrides the budget, headroom, slab size, number of
streams and the device the arithmetic runs on; ``plan()`` reports what is
chosen and why.

How an operator splits is declared per operator class in ``_restrict``;
anything that does not declare it runs whole.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import functools
import gc
import math
import os
import subprocess
import sys
import time
import weakref

import torch

from ._linop import (
    _DERIVED,
    FFT,
    Dwt,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    _Adjoint,
    _Compose,
    as_given,
    bare,
)

RECHECK = 0.25  # seconds a plan stands before free memory is read again
HEADROOM = 0.2  # the share of free memory that is never planned for
#: An operator whose largest intermediate is beyond WHOLE_UP_TO runs in slabs of
#: about SLAB_TARGET even when it would fit whole, on a CPU where that saves
#: memory (``_saves``).  Measured on an RTX 4060: whole is faster at 25 MiB
#: (32 x 320^2), slabs are faster at 96 MiB (48 x 512^2) and level in time at
#: 54 and 64 MiB (3-D Toeplitz sets, 8 x 96^3 and 8 x 4 x 64^3) for well under
#: two thirds of the memory.
WHOLE_UP_TO = 32 << 20
SLAB_TARGET = 16 << 20
#: Maps kept as k-space kernels are all made, once, up to this many bytes: what
#: a cache holds.  Beyond it a coil at a time, which takes a card little longer
#: (A40, 32 coils of 128^3, rank 4: 150 ms against 146 a normal product, and
#: 512 MiB of maps less).
_ALL_MADE = 32 << 20
#: What an operator is taken to need beside its input and output, in arrays of
#: a solver: the Toeplitz pairs work in one, with a coil map's slots or the
#: function's beside it.
OPERATOR_VECTORS = 2
#: A solver with less state than this leaves PyTorch's free blocks alone.
KEPT_FROM = 64 << 20


@dataclasses.dataclass(frozen=True)
class Settings:
    budget: int | None = None  # bytes of working memory; None: from free memory
    headroom: float = HEADROOM
    slab: int | None = None  # entries per slab; None: chosen
    streams: int | None = None  # 1 or 2; None: 2 where transfers can overlap
    device: str | None = None  # where the arithmetic runs; None: where the input is


def _bytes(text: str | int | None) -> int | None:
    if text is None or isinstance(text, int):
        return text
    t = text.strip().lower().replace("ib", "").replace("b", "")
    scale = {"k": 2**10, "m": 2**20, "g": 2**30}.get(t[-1:], 1)
    return int(float(t[:-1] if scale > 1 else t) * scale)


_DEFAULT = Settings(
    budget=_bytes(os.environ.get("MRLANG_MEMORY_BUDGET")),
    headroom=float(os.environ.get("MRLANG_HEADROOM", HEADROOM)),
)
_SETTINGS: contextvars.ContextVar[Settings] = contextvars.ContextVar(
    "mrlang_memory", default=_DEFAULT
)


@contextlib.contextmanager
def memory(
    budget: int | str | None = None,
    headroom: float | None = None,
    slab: int | None = None,
    streams: int | None = None,
    device: str | None = None,
):
    """Manual control of what is otherwise planned automatically.

    ``budget``: working memory an operator may use on the device it runs on
    (bytes, or text such as ``"512MiB"``); by default the memory free at the
    time, less the headroom.  ``headroom``: the share of free memory left
    unused (default 0.2).  ``slab``: entries of the split axis per slab.
    ``streams``: 1 disables the overlap of transfers and arithmetic.
    ``device``: run the arithmetic there while inputs stay where they are
    (``"cuda"`` with k-space in host memory); results return to where the
    input is.
    """
    old = _SETTINGS.get()
    new = Settings(
        budget=_bytes(budget) if budget is not None else old.budget,
        headroom=old.headroom if headroom is None else float(headroom),
        slab=slab if slab is not None else old.slab,
        streams=streams if streams is not None else old.streams,
        device=device if device is not None else old.device,
    )
    token = _SETTINGS.set(new)
    try:
        yield new
    finally:
        _SETTINGS.reset(token)


@dataclasses.dataclass
class _Solve:
    device: torch.device
    free: int  # as found when the outermost solver started
    state: int  # bytes the solvers in progress hold or will hold there
    choices: dict


_SOLVE: contextvars.ContextVar[_Solve | None] = contextvars.ContextVar(
    "mrlang_solve", default=None
)


def _device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@contextlib.contextmanager
def reserve(like: torch.Tensor, vectors: float, device=None):
    """Around an iteration: the memory of ``vectors`` arrays like ``like``
    (the iterate, residuals, search directions) is taken out of the budget of
    every operator applied inside, so operators and solver state share one
    budget.  Free memory is read once, at the start, and the plan of each
    operator is made once and kept for the iteration.  The solvers of this
    package do this themselves; a hand-written loop can.  Nested uses add up.
    ``device``: where they are, if not where ``like`` is.

    When the outermost one ends, blocks that PyTorch keeps free on a card go
    back to it if they are more than what is free for everybody else: what
    follows a solve (FFT plans, another library, a denoiser's process) cannot
    use them.  mri2qmap-bartorch does so after each solve (``_release`` in its
    recon.py): 2.5 GB, and not slower.
    """
    device = _device(like.device if device is None else device)
    state = int(vectors * like.numel() * like.element_size())
    outer = _SOLVE.get()
    if outer is not None and outer.device == device:
        new = _Solve(device, outer.free, outer.state + state, {})
    else:
        new = _Solve(device, free_memory(device), state, {})
    token = _SOLVE.set(new)
    try:
        yield
    finally:
        _SOLVE.reset(token)
        if outer is None and device.type == "cuda" and state >= KEPT_FROM:
            idle = torch.cuda.memory_reserved(device)
            idle -= torch.cuda.memory_allocated(device)
            if idle > torch.cuda.mem_get_info(device)[0]:
                torch.cuda.empty_cache()


def apart(like: torch.Tensor, vectors: float, device: torch.device, parts) -> int:
    """How many of a solver's arrays stay in host memory while it runs on the
    card ``device``: none where its ``vectors`` arrays like ``like`` fit beside
    OPERATOR_VECTORS more for the operator, else the first of ``parts``, sizes
    in arrays like ``like``, until the rest does."""
    if device.type != "cuda":
        return 0
    s, solve = _SETTINGS.get(), _SOLVE.get()
    inside = solve is not None and solve.device == device
    free = solve.free if inside else free_memory(device)
    budget = int(free * (1.0 - s.headroom))
    if s.budget is not None:
        budget = min(budget, s.budget)
    if inside:
        budget -= solve.state
    one = max(like.numel() * like.element_size(), 1)
    missing = (vectors + OPERATOR_VECTORS) * one - budget
    for count, size in enumerate(parts):
        if missing <= 0:
            return count
        missing -= size * one
    return len(parts)


#: An image of this size does not wait on the card for its gradient.
_LARGE = 32 << 20


#: With this many times its size free, an image crosses to the host and back while the
#: card computes, which holds it on the card for a while longer.
_ROOMY = 16

#: By device: the stream of those copies.
_COPIES: dict = {}
#: By address: when the image there has left the card.
_LEAVING: dict[int, torch.cuda.Event] = {}


def _roomy(t: torch.Tensor, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return available(device) >= _ROOMY * t.numel() * t.element_size()


def _copies(device: torch.device) -> torch.cuda.Stream:
    if device not in _COPIES:
        _COPIES[device] = torch.cuda.Stream(device)
    return _COPIES[device]


def leaving(t: torch.Tensor) -> bool:
    """Whether a copy of ``t`` is still on its way, so that nobody may write there."""
    if not _LEAVING:
        return False
    for at in [at for at, left in _LEAVING.items() if left.query()]:
        del _LEAVING[at]
    return t.data_ptr() in _LEAVING


def aside(t: torch.Tensor) -> torch.Tensor | None:
    """A copy in host memory of an image that waits on a card for its gradient, where
    it is large: there is one of every iteration, and crossing takes a hundredth of
    the time of what is done with it.  None if it stays.  ``fetched`` brings it back.

    Where the card has room the copy is made beside the computing; PyTorch then gives
    the memory on once it is done, and ``leaving`` says if it still is not."""
    if not t.is_cuda or t.numel() * t.element_size() < _LARGE:
        return None
    try:
        held = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    except RuntimeError:  # the host is short of memory too
        return None
    if not _roomy(t, t.device):
        # The memory is given on in the order of this stream: nothing has to wait.
        return held.copy_(t, non_blocking=True)
    copies = _copies(t.device)
    copies.wait_stream(torch.cuda.current_stream(t.device))
    with torch.cuda.stream(copies):
        held.copy_(t, non_blocking=True)
    t.record_stream(copies)
    _LEAVING[t.data_ptr()] = copies.record_event()
    return held


def beside(t: torch.Tensor) -> torch.Tensor:
    """Room for a copy of ``t`` where ``aside`` would put it, or else beside it: the
    passes of a card read page-locked host memory where it is."""
    if t.is_cuda and t.numel() * t.element_size() >= _LARGE:
        try:
            return torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        except RuntimeError:  # the host is short of memory too
            pass
    return torch.empty(t.shape, dtype=t.dtype, device=t.device)


def fetched(held: torch.Tensor, device) -> torch.Tensor:
    """``held``, from ``aside``, on ``device`` again."""
    device = _device(torch.device(device))
    if device in _COPIES:  # it may have been a moment ago that it left
        torch.cuda.current_stream(device).wait_stream(_COPIES[device])
    return held.to(device, non_blocking=True, copy=True)


class Early:
    """``held``, from ``aside``, on its way back while the card computes something that
    is needed first."""

    def __init__(self, held: torch.Tensor, device: torch.device) -> None:
        self.t = torch.empty(held.shape, dtype=held.dtype, device=device)
        copies = _copies(device)
        # Whoever had this memory before is done with it.
        copies.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(copies):
            self.t.copy_(held, non_blocking=True)
        self.there = copies.record_event()

    @classmethod
    def start(cls, held: torch.Tensor, device) -> Early | None:
        """None where the card has no room for one more, or there is no card."""
        device = _device(torch.device(device))
        return cls(held, device) if held.is_pinned() and _roomy(held, device) else None

    def take(self) -> torch.Tensor:
        """The image, for what is computed from here on."""
        torch.cuda.current_stream(self.t.device).wait_event(self.there)
        self.there = None
        return self.t

    def __del__(self) -> None:
        if getattr(self, "there", None) is not None:  # nobody took it
            self.there.synchronize()


def release(op: LinearOperator) -> None:
    """Drop the staging buffers and slab operators ``op`` keeps on the device."""
    split = op._kept.get("split")
    if split is not None:
        split.cache.clear()


def _unregister(ptr: int, storage) -> None:
    try:
        torch.cuda.cudart().cudaHostUnregister(ptr)
    except Exception:  # the driver is gone already (interpreter exit)
        pass
    del storage  # held until here, so the memory outlives its registration


def _lock(t: torch.Tensor) -> bool:
    """Page-lock the memory of a host tensor where it is; False if refused.
    As bartorch does for what it streams from the host
    (``bartorch_cuda_host_register``, src/csrc/abi/cuda.c, used in
    src/csrc/substitute/nufft_finufft.c)."""
    if t.is_pinned():
        return True
    if t.device.type != "cpu" or not t.is_contiguous() or not t.numel():
        return False
    try:
        ptr = t.data_ptr()
        code = torch.cuda.cudart().cudaHostRegister(
            ptr, t.numel() * t.element_size(), 0
        )
        if int(code) != 0:
            return False
        weakref.finalize(t, _unregister, ptr, t.untyped_storage())
        return True
    except Exception:
        return False


def pin(t: torch.Tensor, copy: bool = False) -> torch.Tensor:
    """``t`` in page-locked host memory, which the card can read while it
    computes.

    The memory of ``t`` is page-locked where it is, without a copy, and
    released when ``t`` is collected (on an RTX 4060 laptop: 6 to 19 ms for
    96 MiB, against 108 ms for a page-locked copy).  Where that is refused,
    or with ``copy=True``, a page-locked copy is returned instead.
    """
    if t.device.type != "cpu" or t.is_pinned() or not torch.cuda.is_available():
        return t  # nothing to lock it for without a card
    if not copy and _lock(t):
        return t
    return t.pin_memory()


def available(device: torch.device) -> int:
    """Bytes a schedule may plan with: what is free less the headroom, or the
    budget set by hand where that is less."""
    s = _SETTINGS.get()
    budget = int(free_memory(device) * (1.0 - s.headroom))
    return budget if s.budget is None else min(budget, s.budget)


def free_memory(device: torch.device) -> int:
    """Bytes an operator could take on ``device`` now."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(free + idle)
    if sys.platform == "win32":
        return _free_windows()
    if sys.platform == "darwin":
        return _free_macos()
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _allowed(free: int, settings) -> int:
    """What of ``free`` bytes may be taken: less the headroom, or as set by hand."""
    budget = int(free * (1.0 - settings.headroom))
    return budget if settings.budget is None else min(budget, settings.budget)


def budget(device: torch.device) -> int:
    """Bytes a step that is no operator (a denoiser, a learned prior) may take on
    ``device`` now, inside a solver less what its vectors will."""
    settings, solve = _SETTINGS.get(), _SOLVE.get()
    left = _allowed(free_memory(device), settings)
    if solve is not None and solve.device == device:
        left = min(left, _allowed(solve.free, settings) - solve.state)
    return max(left, 0)


def _free_windows() -> int:
    """Physical memory available, from GlobalMemoryStatusEx."""

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64)
            for name in (
                "total",
                "available",
                "total_page",
                "available_page",
                "total_virtual",
                "available_virtual",
                "extended",
            )
        ]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return int(status.available)


def _free_macos() -> int:
    """Free, inactive and speculative pages, as vm_stat counts them."""
    text = subprocess.run(
        ["/usr/bin/vm_stat"], capture_output=True, text=True, check=True
    ).stdout
    page = int(text.split("page size of ")[1].split()[0])
    pages = 0
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name in ("Pages free", "Pages inactive", "Pages speculative"):
            pages += int(value.strip().rstrip("."))
    return pages * page


# --- how each operator restricts to a slab of its leading axis ----------------


def _clone(op: LinearOperator, **changes) -> LinearOperator:
    new = object.__new__(type(op))
    new.__dict__.update({k: v for k, v in op.__dict__.items() if k not in _DERIVED})
    new.__dict__.update(changes)
    return new


def _here(take, w: torch.Tensor) -> torch.Tensor:
    """A weight that is not sliced, where the arithmetic runs."""
    return getattr(take, "whole", lambda t: t)(w)


def _restrict(f: LinearOperator, present: bool):
    """How ``f`` acts on a slab of the leading axis.

    ``present``: whether ``f``'s input carries the axis.  Returns None when
    ``f`` mixes the axis (or does not say), else ``(present_out, build)``
    with ``build(n, take)`` the operator for a slab of ``n`` entries, where
    ``take(w)`` gives that slab of a weight that covers the axis.
    """
    custom = getattr(f, "_split", None)
    if custom is not None:
        return custom(present)
    if isinstance(f, _Adjoint):
        inner = f.op
        if isinstance(inner, Multiply) and len(inner.ishape) < len(inner.oshape):
            got = _restrict(inner, False) if present else None  # sums the axis away
            return None if got is None else (False, lambda n, take: got[1](n, take).H)
        got = _restrict(inner, True) if present else None
        return None if got is None else (True, lambda n, take: got[1](n, take).H)
    if isinstance(f, Multiply):
        orank = len(f.oshape)
        covers = as_given(f).dim() - int(f.pairs) == orank
        fan_out = len(f.ishape) < orank
        if fan_out == present or (fan_out and not covers):
            return None

        def build(n, take, f=f):
            return _clone(
                f,
                weights=take(f.weights) if covers else _here(take, f.weights),
                ishape=f.ishape if fan_out else (n, *f.ishape[1:]),
                oshape=(n, *f.oshape[1:]),
            )

        return True, build
    if not present:
        return None
    if isinstance(f, FFT) and 0 not in f.axes:
        # The slabs' transforms share the phase weights of an odd size (they
        # do not span the leading axis), so that a transform and its adjoint
        # in one slab pass one array, as in the whole operator's kernel.
        f.__dict__.setdefault("_phase_cache", {})
        return True, lambda n, take, f=f: _clone(
            f, ishape=(n, *f.ishape[1:]), oshape=(n, *f.oshape[1:])
        )
    if isinstance(f, Pad) and f.ishape[0] == f.oshape[0]:
        return True, lambda n, take, f=f: _clone(
            f, ishape=(n, *f.ishape[1:]), oshape=(n, *f.oshape[1:])
        )
    if isinstance(f, Mix) and f.axis != 0:
        return True, lambda n, take, f=f: _clone(
            f,
            weights=_here(take, f.weights),
            places=None if f.places is None else _here(take, f.places),
            ishape=(n, *f.ishape[1:]),
            oshape=(n, *f.oshape[1:]),
        )
    if isinstance(f, Dwt) and f.axis != 0 and f.extents[0] == f.ishape[0]:
        return True, lambda n, take, f=f: _clone(
            f,
            ishape=(n, *f.ishape[1:]),
            oshape=(n, *f.oshape[1:]),
            extents=(n, *f.extents[1:]),
        )
    return None


@dataclasses.dataclass
class Split:
    """``post @ core @ pre`` with ``core`` separable along an axis of ``count``
    entries: its input is sliced (``sliced``) or shared by the slabs, and its
    output is summed over the slabs (``summed``) or laid out along the axis."""

    pre: list[LinearOperator]
    core: list[LinearOperator]
    builders: list
    post: list[LinearOperator]
    count: int
    sliced: bool
    summed: bool
    cache: dict = dataclasses.field(default_factory=dict)

    # Both are asked for whenever a plan is made, which every solve does.
    @functools.cached_property
    def per_entry(self) -> int:
        """Elements of the largest array a slab of one entry passes through."""
        sizes = []
        last = len(self.core) - 1
        for i, f in enumerate(self.core):
            if i > 0 or self.sliced:
                sizes.append(math.prod(f.ishape[1:]))
            if i < last or not self.summed:
                sizes.append(math.prod(f.oshape[1:]))
        return max(sizes, default=1)

    @functools.cached_property
    def zero_filled(self) -> bool:
        """Whether the core is a zero-filled convolution, which on a card
        the compiler writes as one kernel of line passes."""
        ops = (f.op if isinstance(f, _Adjoint) else f for f in self.core)
        return any(getattr(f, "corner", False) for f in ops)

    @functools.cached_property
    def weights(self) -> list[torch.Tensor]:
        """The weights that are sliced with the slab."""
        seen: list[torch.Tensor] = []

        def take(w):
            if not any(w is s for s in seen):
                seen.append(w)
            return w[:1]

        take.probe = True  # only asking which weights: nothing need be made
        for build in self.builders:
            build(1, take)
        return seen


def find_split(op: LinearOperator) -> Split | None:
    if "split" in op._kept:
        return op._kept["split"]
    # In order of application; the split is kept, so not ``op`` itself.
    order = [bare(f) if f is op else f for f in reversed(op._factors())]
    found = None
    for start, present in _starts(order):
        builders, state, stop = [], present, start
        while stop < len(order):
            got = _restrict(order[stop], state)
            if got is None:
                break
            state = got[0]
            builders.append(got[1])
            stop += 1
            if not state:  # the axis has been summed away
                break
        if not builders:
            continue
        core = order[start:stop]
        # Pointwise factors in front of something that is not separable (the
        # ramps of a frequency set before its transform of a single volume):
        # slabs of those save nothing, the transform holds the volume whole.
        if stop < len(order) and all(f.ishape == f.oshape for f in core):
            continue
        count = core[0].ishape[0] if present else core[0].oshape[0]
        if count > 1:
            pre, post = order[:start], order[stop:]
            if found is not None:
                # Maps in front of the coils' (segments): they go into every
                # coil, as in the kernel of the whole operator.
                into = pre if state else (*pre, *post)
                if any(_transforms(f) for f in post) or not all(
                    isinstance(f.op if isinstance(f, _Adjoint) else f, Multiply)
                    for f in into
                ):
                    continue
                # The samples of the coils are laid out one behind the other;
                # that is only better than slabs with a transform in them if
                # the first one has none.
                if state and any(_transforms(f) for f in found.core):
                    continue
                same = [lambda n, take, f=f: f for f in into]
                builders = [*same[: len(pre)], *builders, *same[len(pre) :]]
                core, pre = [*pre, *core], []
                if not state:
                    core, post = [*core, *post], []
            elif (
                not state
                and len(post) == 1
                and isinstance(post[0], _Adjoint)
                and isinstance(post[0].op, Multiply)
                and len(post[0].op.ishape) < len(post[0].op.oshape)
            ):
                # The segments' maps after the coils', on the way back: into
                # every coil too, and the slabs add up one image, not one a
                # segment.
                last = post[0]
                builders = [*builders, lambda n, take, f=last: f]
                core, post = [*core, last], []
            found = Split(pre, core, builders, post, count, present, not state)
            if not any(_transforms(f) for f in post):
                break
            # An axis that ends before the way back (segments, summed on the
            # samples) leaves half an operator behind: see if another goes on
            # to the end.
    op._kept["split"] = found
    return found


def _transforms(f: LinearOperator) -> bool:
    return isinstance(f.op if isinstance(f, _Adjoint) else f, FFT)


def _starts(order: list[LinearOperator]):
    """Where a separable run may start: at a factor that creates a leading
    axis, or at the input if it carries one already."""
    made = [
        i
        for i, f in enumerate(order)
        if isinstance(f, Multiply) and len(f.ishape) < len(f.oshape)
    ]
    for i in made[:1]:
        yield i, False
    if order and order[0].ishape:
        yield 0, True
    for i in made[1:]:
        yield i, False


# --- the planner --------------------------------------------------------------


@dataclasses.dataclass
class Choice:
    device: torch.device  # where the arithmetic runs
    slab: int
    slabs: int
    streams: int
    host: list[torch.Tensor]  # sliced weights that stay in host memory
    input_on_host: bool
    working: int  # bytes, expected peak beyond what is resident
    budget: int
    free: int
    headroom: float
    why: str
    state: int = 0  # bytes set aside for the vectors of the solver in progress

    @property
    def whole(self) -> bool:
        return self.slabs == 1 and not self.host and not self.input_on_host


def choose(split: Split, input_device: torch.device, lock: bool = True) -> Choice:
    s = _SETTINGS.get()
    input_device = _device(input_device)
    device = _device(torch.device(s.device) if s.device else input_device)
    solve = _SOLVE.get()
    if solve is not None and solve.device != device:
        solve = None
    if solve is not None:
        key = (id(split), input_device, s, lock)
        if key in solve.choices:
            return solve.choices[key]
    else:
        # Outside a solve the plan of an operator is kept for a moment:
        # asking the driver for free memory and working the plan out on
        # every application cost a 2-D SENSE normal on an RTX 4060 four to
        # seven times its own 0.3 ms.  A loop of applications reuses it; a
        # card that fills up meanwhile is seen at the next look.
        kept_key = ("choice", input_device, s, lock)
        kept = split.cache.get(kept_key)
        now = time.monotonic()
        if kept is not None and now - kept[0] < RECHECK:
            return kept[1]
    host = [w for w in split.weights if w.device != device]
    input_on_host = input_device != device and split.sliced
    free = solve.free if solve is not None else free_memory(device)
    state = solve.state if solve is not None else 0
    budget = _allowed(free, s)
    budget = max(budget - state, 0)  # what the solver's vectors leave
    # What is streamed from the host is page-locked where it lies, so that
    # its crossings overlap the arithmetic without the user asking.
    # (Not with ``streams=1``, which asks for no overlap.)
    if device.type == "cuda" and s.streams != 1:
        if lock:
            pinned = all(_lock(w) for w in host)
        else:  # only describing the plan: nothing is locked for that
            pinned = all(w.is_pinned() or w.is_contiguous() for w in host)
    else:
        pinned = all(w.is_pinned() for w in host)
    overlap = device.type == "cuda" and (bool(host) or input_on_host) and pinned
    streams = 1 if not overlap else (s.streams or 2)
    buffers = 2 if streams == 2 else 1
    per = 8 * split.per_entry  # complex64
    staged = sum(w[:1].numel() * w.element_size() for w in host) * buffers
    if input_on_host:
        staged += 8 * math.prod(split.core[0].ishape[1:]) * buffers
    # A fused slab kernel keeps one temporary; two arrays are live between
    # the steps of one that is not fused.  Two is the safe count.  On a card
    # cuFFT works in an area as large as what it transforms.
    area = device.type == "cuda" and any(map(_transforms, split.core))
    each = (3 if area else 2) * per + staged
    # Maps a slab inflates from k-space kernels (CoilKernels).
    made = {}
    bases = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
    # Along a trajectory, or places of the grid: all threads work on one coil.
    gridding = any(hasattr(f, "traj") or hasattr(f, "_on_grid") for f in bases)
    for f in bases:
        made[id(f.__dict__)] = getattr(f, "_inflated_bytes", 0)
    made_later = sum(made.values())
    each += made_later
    walks = s.slab is None and _walks(split, device, host, input_on_host)
    # What the plan takes with all the memory there could be: a card runs in
    # slabs that stay small whatever is free.
    most = split.count
    if device.type == "cuda" and per * most > WHOLE_UP_TO:
        most = max(1, min(most, SLAB_TARGET // per))
    wanted = _line_volumes(split, device) if walks else each * most
    if solve is None and wanted > budget:
        # Before memory is called short: an operator goes when it is dropped,
        # but one in a reference cycle of the user's own (a module, a closure)
        # keeps its weights until Python's collector runs.  Run it now, so
        # that such memory is never the reason for slabs or streaming.
        # Only where free memory is what binds: under a budget set by hand
        # neither the collector nor the kernels' volumes give anything back
        # to it, and the two cost every plan made over the budget about
        # 45 ms (A40, 192^3, rank 4, budget 8 GB: 109, 155, 109, 155 ms).
        # Nor where a coil at a time fits and more would not be taken (256^3,
        # rank 4, 6 coils as kernels, 8 GB free: 106 ms once, 150 mostly).
        by_hand = s.budget is not None and s.budget <= int(free * (1.0 - s.headroom))
        freed = 0 if by_hand else gc.collect()
        if device.type in ("cpu", "cuda") and not by_hand:
            # And the scratch volumes the kernels keep between calls.
            from . import _runtime

            freed += _runtime.release_scratch(device)
        if freed:
            free = free_memory(device)
            budget = _allowed(free, s)
    if s.slab is not None:
        slab, why = max(1, min(s.slab, split.count)), "slab size set by hand"
    elif walks and made_later * split.count > _ALL_MADE:
        # Making a map takes a write of a volume, little beside its transforms,
        # and a line kernel has all threads, or the card, at work on one coil.
        slab, why = 1, "coil maps made from their kernels a coil at a time"
    elif walks:
        # bartorch's pair kernels take every coil in one call for the same
        # reason (paired.cu): the volumes held are those of one entry
        # however many there are, and a unit of the function that is one
        # call adds into the answer.  A40, 192^3, rank 4, 4 coils, four
        # units: 115 ms and 2006 MiB whole against 136 ms and 2438 MiB a
        # coil at a time.
        slab, why = split.count, _WALKS
    elif each * split.count <= budget and (
        per * split.count <= WHOLE_UP_TO
        or (device.type != "cuda" and not (made_later or _saves(split, gridding)))
    ):
        slab, why = split.count, "fits the budget whole"
    elif each * split.count <= budget:
        # It would fit, but on a card a smaller working set was measured
        # faster as well as leaner (RTX 4060, 48 coils of 512 x 512: 4.6 ms
        # in slabs of 12 MiB against 7.1 ms whole at 96 MiB).  On a CPU it is
        # as fast (4 cores, 16 coils of 96^3 along a trajectory, rank 4:
        # adjoint 2.2 s and 666 MiB whole, 2.4 s and 135 MiB a coil at a time;
        # samples on the grid, 160^3, 6 coils, rank 4: 0.77 s and 1614 MiB in
        # slabs of 4, 1.0 s and 569 MiB).
        slab = max(1, SLAB_TARGET // per)
        if device.type != "cuda" and not gridding:
            # A compiled kernel gives every thread a coil of its own; gridding
            # has them all at one (32 coils of 200 x 256^2 on a mask, adjoint:
            # 19.3 s a coil at a time, 4.9 s whole).
            slab = max(slab, torch.get_num_threads())
        slab = min(slab, split.count)
        why = "a smaller working set is as fast as the whole operator"
    else:
        slab = max(1, min(split.count, budget // max(each, 1)))
        if device.type == "cuda":  # nor larger than where there is room
            slab = max(1, min(slab, SLAB_TARGET // per))
        why = (
            "the largest slab within the budget"
            if each <= budget
            else "one entry at a time; even that exceeds the budget"
        )
    if any(getattr(f, "_split_divides", False) for f in split.core):
        while split.count % slab:
            slab -= 1
    slabs = -(-split.count // slab)
    working = each * slab
    if why == _WALKS:
        working = _line_volumes(split, device)
    elif walks:  # a coil at a time, for its map
        working = _line_volumes(split, device) + slab * made_later
    c = Choice(
        device, slab, slabs, streams, host, input_on_host, working, budget, free,
        s.headroom, why, state,
    )  # fmt: skip
    if solve is not None:
        solve.choices[key] = c
    else:
        split.cache[kept_key] = (now, c)
    return c


def _saves(split: Split, gridding: bool) -> bool:
    """Whether slabs hold much less than the whole operator: not where the
    largest array is what it returns (samples or images of every coil), nor
    where the images it adds up are few beside its input and answer.  Adding up
    the coils of a masked series, a compiled kernel never holds the frames (32
    coils, 200 x 256^2, rank 4: 64 MiB of images beside 3.2 GiB of samples)."""
    first, last = split.core[0], split.core[-1]
    if not split.summed:
        return split.per_entry > 2 * math.prod(last.oshape[1:])
    if gridding:
        return True
    given = math.prod(first.ishape)
    return 8 * math.prod(last.ishape) > given + math.prod(last.oshape)


_WALKS = "one line kernel walks the entries itself"


#: ``MRLANG_LINES_OWN`` of lines.cuh.
_OWN = 5 * 512 * 1024


#: ``MRLANG_FOLD_CACHE`` of fold.cuh.
_FOLD_CACHE = 512 * 1024


def _fold_volumes(folds: list) -> int:
    """Bytes the CPU's kernels of a regular pattern hold (fold.cuh): for each
    thread the places of the image that fall on some short lines, before and
    after, and those lines.  A plane at a time where the plane is innermost, else
    as many places along the readout as a core's cache holds, 16 at least."""
    spans = [(f.axis, f.axis + f.onto.shape[-1], f) for f in folds]
    plane = max(math.prod(f.ishape[a:b]) for a, b, f in spans)
    inside = any(b == len(f.ishape) for _, b, f in spans)
    held = 4 * 8 * plane if inside else max(_FOLD_CACHE, 3 * 8 * 16 * plane)
    return torch.get_num_threads() * held


def _line_volumes(split: Split, device: torch.device) -> int:
    """Bytes the generated line kernel of a zero-filled convolution keeps
    between its passes, whatever the number of entries: the volume after
    the pass along the first axis and, in 3-D, a quarter of the one after
    the second (lines.cuh, ``slabs()``), as ``_cost.between`` counts them.
    On the CPU the inner axes go a plane at a time, one a thread
    (``pass_planes``)."""
    if not split.zero_filled:
        plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
        folds = [f for f in plain if type(f).__name__ == "Fold"]
        if folds and device.type == "cpu":
            return _fold_volumes(folds)
        from ._counts import callback_volumes

        return callback_volumes(_product(split.core))
    ops = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
    fill = next(f for f in ops if getattr(f, "corner", False))
    small, big = fill.ishape, fill.oshape
    if device.type == "cuda":
        from ._cost import between

        d = next(len(f.axes) for f in ops if hasattr(f, "axes"))
        lead = math.prod(big[1 : len(big) - d])
        return lead * between(small[-d:], big[-d:])
    ndim = sum(1 for a, b in zip(small[1:], big[1:], strict=True) if a != b)
    lead = math.prod(big[1 : len(big) - ndim])
    n, long = small[len(small) - ndim :], big[len(big) - ndim :]
    if ndim == 0:
        # Every axis taken by parity (eight units in 3-D): nothing is
        # zero-filled, and the passes run in place in one volume.
        return 8 * math.prod(big[1:])
    held = long[0] * math.prod(n[1:])
    threads, held_each = torch.get_num_threads(), held
    held += threads * math.prod(long[1:])
    if ndim == len(n) == 2:
        # Each thread has whole images, and a sum of its own, while they fit
        # its cache (lines.cuh, ``planes_apart``).
        if 8 * lead * held_each <= _OWN:
            held += (threads - 1) * (held_each + math.prod(n))
    return 8 * lead * held


def _walks(split: Split, device, host, input_on_host: bool) -> bool:
    """Whether the split's core runs here as one generated line kernel,
    which loops over the entries itself with one entry's volumes."""
    if host or input_on_host:
        return False
    from . import _runtime

    if device.type == "cuda" and not split.zero_filled:
        return _inside(split, device)
    if not split.zero_filled:
        return device.type == "cpu" and _in_lines(split, device)
    if device.type == "cuda":
        return _runtime.lines() is not None
    if device.type != "cpu" or _runtime.cpu_lines() is None:
        return False
    if "panels" not in split.cache:
        # Not every form has one: the catalog is the host's own.
        op = _product(split.core)
        split.cache["panels"] = _runtime.line_kernel(op, device)
    return split.cache["panels"]


def _in_lines(split: Split, device: torch.device) -> bool:
    """Whether a volume at its own size goes through the CPU's line kernel,
    which puts all threads to work on one coil (160^3, rank 4, 6 coils as
    kernels, 4 cores: 0.65 s and 727 MiB in slabs of 4, 0.63 s and 431 MiB a
    coil at a time), or a regular pattern, whose kernel holds a few lines of it."""
    if ("lines", device) not in split.cache:
        from ._apply import _step

        plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
        volume = any(len(getattr(f, "axes", ())) > 2 for f in plain)
        volume = volume or any(type(f).__name__ == "Fold" for f in plain)
        step = None
        if split.summed and volume and not any(map(_is_native, plain)):
            step = _step(_product(split.core), device, torch.complex64)
        split.cache["lines", device] = getattr(step and step.fn, "fused", False)
    return split.cache["lines", device]


def _is_native(f: LinearOperator) -> bool:
    return getattr(f, "_native", False)


def _inside(split: Split, device: torch.device) -> bool:
    """Whether the core runs inside the library's transform
    (runtime/cuda/lines/callbacks.cuh), one coil and coefficient at a time
    in one volume."""
    from . import _runtime

    if _runtime.callback_lines() is None or not any(map(_transforms, split.core)):
        return False
    # Maps kept as k-space kernels are made a coil at a time: slabs of one.
    plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
    if any(
        getattr(f, "_native", False) or hasattr(f, "_inflated_bytes") for f in plain
    ):
        return False
    if ("inside", device) not in split.cache:
        from ._apply import _step

        op = _product(split.core)
        split.cache["inside", device] = False  # what is asked while a trial runs
        step = _step(op, device, torch.complex64)
        split.cache["inside", device] = getattr(step and step.fn, "inside", False)
    return split.cache["inside", device]


def _mib(n: int) -> str:
    return f"{n / 2**20:.1f} MiB" if n < 2**30 else f"{n / 2**30:.2f} GiB"


def explain(op: LinearOperator, device: torch.device) -> list[str]:
    """The lines ``plan()`` adds about slabs, streams and memory."""
    split = find_split(op)
    if split is None:
        return []
    try:
        c = choose(split, device, lock=False)
    except Exception as err:  # no such device here
        return [f"  memory: not planned ({err})"]
    kept = f"{c.headroom:.0%} of {_mib(c.free)} free is kept as headroom"
    if c.state:
        kept += f", {_mib(c.state)} is set aside for the solver's vectors"
    if c.whole:
        return [
            f"  memory: runs whole ({c.why}): about {_mib(c.working)} of working memory, budget "  # noqa: E501
            f"{_mib(c.budget)} ({kept})"
        ]
    where = []
    if c.host:
        locked = "page-locked" if c.streams == 2 else "pageable"
        where.append(
            f"{len(c.host)} weight array(s) stay in {locked} host memory and cross a slab at a time"  # noqa: E501
        )
    if c.input_on_host:
        where.append("the input stays in host memory")
    lines = [
        f"  memory: {c.slabs} slab(s) of {c.slab} along the leading axis of {split.count} ({c.why}), "  # noqa: E501
        f"{c.streams} stream(s); about {_mib(c.working)} of working memory, budget {_mib(c.budget)} "  # noqa: E501
        f"({kept})"
    ]
    if where:
        lines.append("  " + "; ".join(where))
    if any(type(getattr(f, "op", f)).__name__ == "Coils" for f in split.core):
        maps = sum(w.numel() * w.element_size() for w in split.weights)
        if 8 * maps > c.budget:
            lines.insert(
                0,
                f"  the coil maps and what is sliced with them take {_mib(maps)}: "
                "kernels=24 in mr.Sense keeps the maps in less than 1 MiB a coil "
                "and smooths them slightly",
            )
    if c.host and c.streams == 1 and c.device.type == "cuda":
        lines.append(
            "  transfers do not overlap the arithmetic: page-lock the host arrays with mr.pin(...)"  # noqa: E501
        )
    return lines


# --- running ------------------------------------------------------------------


def _mark(op: LinearOperator) -> LinearOperator:
    op.__dict__["_whole"] = True  # planned already: never split again
    return op


def _product(factors: list[LinearOperator]) -> LinearOperator:
    return _mark(factors[0] if len(factors) == 1 else _Compose(list(reversed(factors))))


def _added(op: LinearOperator, x: torch.Tensor, acc: torch.Tensor, run_whole) -> None:
    """``acc += op(x)`` inside the kernel, for an ``op`` whose kernel can."""
    from . import _runtime

    before = dict(_runtime.LINE_CALLS)
    with _runtime.adding(acc.device):
        y = run_whole(op, x, out=acc)
    ran = {k: n - before[k] for k, n in _runtime.LINE_CALLS.items()}
    if y is not acc or ran != {"fused": 1, "plain": 0}:
        raise RuntimeError("a slab did not add into the answer")


def _takes(acc: torch.Tensor | None) -> bool:
    """Whether a library's step can add into this answer of earlier slabs."""
    return acc is not None and acc.dtype == torch.complex64 and acc.is_contiguous()


def run(op: LinearOperator, x: torch.Tensor, run_whole, into=None):
    """Apply ``op`` in slabs if the plan says so; None if it runs whole.
    ``run_whole(op, x, out=None)`` applies an operator without splitting it.
    ``into``: where a sum over the slabs is made, if it can be.  The answer is
    then that tensor, and no slab has a volume of its own beside it where
    its kernel adds (bartorch's coils add into one image, ``ZOut::store`` in
    src/csrc/ops/paired.cu)."""
    if op.__dict__.get("_whole") or x.dtype != torch.complex64:
        return None
    split = find_split(op)
    if split is None:
        return None
    c = choose(split, x.device)
    if c.whole:
        return None
    device, home = c.device, x.device
    cuda = device.type == "cuda"
    if split.pre or not split.sliced:
        x = x.to(device)
    if split.pre:
        x = run_whole(_cached(split, "pre", lambda: _product(split.pre)), x)
    two = c.streams == 2
    buffers = 2 if two else 1
    # Staging buffers on the device for what stays on the host.  They are
    # kept between applications (a solver applies the operator again at
    # once), and with them the slab operators bound to them.
    skey = (
        "stage",
        c.slab,
        device,
        tuple(id(w) for w in c.host),
        buffers,
        c.input_on_host,
    )
    if skey not in split.cache:
        split.cache[skey] = (
            [
                [
                    torch.empty((c.slab, *w.shape[1:]), dtype=w.dtype, device=device)
                    for w in c.host
                ]
                for _ in range(buffers)
            ],
            (
                [
                    torch.empty((c.slab, *x.shape[1:]), dtype=x.dtype, device=device)
                    for _ in range(buffers)
                ]
                if c.input_on_host
                else None
            ),
            # As bartorch's `struct bartorch_stage` (src/csrc/abi/cuda.c) and
            # `struct slab_walk` (src/csrc/ops/sense.c): the copy stream and
            # the events that say a buffer is no longer read belong to the
            # operator and last from one application to the next, and so
            # does the record of which slab each buffer holds.
            {
                "stream": torch.cuda.Stream(device) if two else None,
                "released": [None] * buffers,
                "holds": [-1] * buffers,
                "reverse": False,
            },
        )
    stage_w, stage_x, kept = split.cache[skey]
    copies = kept["stream"]
    main = torch.cuda.current_stream(device) if cuda else None
    if two:
        # Whatever is queued on the main stream comes first.  New staging
        # buffers may be memory that queued work has not finished with:
        # without this wait the copies were overwritten (wrong results in
        # about 1 application in 5,000 on an RTX 4060, 19 in 20 when forced).
        # bartorch does the same on entry (`bartorch_cuda_wait_for_stream`,
        # src/csrc/abi/cuda.c).
        copies.wait_stream(main)
    ready: list = [None] * buffers
    released, holds = kept["released"], kept["holds"]
    # Every application walks the same slabs, so one that starts where the
    # one before ended finds that slab of the weights already on the card:
    # taken in alternate directions, each application after the first saves
    # one crossing (bartorch's slab walk, src/csrc/ops/sense.c).
    order = list(range(c.slabs))
    if kept["reverse"]:
        order.reverse()
    if c.slabs > 1 and (c.host or stage_x is not None):
        kept["reverse"] = not kept["reverse"]

    def bounds(k):
        return k * c.slab, min((k + 1) * c.slab, split.count)

    def stage(k):
        a, b = bounds(k)
        buf = k % buffers
        if not (c.host or stage_x):
            return
        # The weights of this slab are there already, unless they have been
        # written to since (PyTorch counts its own in-place writes; after a
        # write it cannot see, through NumPy for one, call mr.release).
        mark = (k, *(w._version for w in c.host))
        here = holds[buf] == mark
        ready[buf] = None
        if here and stage_x is None:
            return
        holds[buf] = mark
        if two:
            with torch.cuda.stream(copies):
                if released[buf] is not None:
                    copies.wait_event(released[buf])  # the slab that used it is done
                if not here:
                    for dst, src in zip(stage_w[buf], c.host, strict=True):
                        dst[: b - a].copy_(src[a:b], non_blocking=True)
                if stage_x is not None:
                    stage_x[buf][: b - a].copy_(x[a:b], non_blocking=True)
                ready[buf] = torch.cuda.Event()
                ready[buf].record(copies)
        else:
            if not here:
                for dst, src in zip(stage_w[buf], c.host, strict=True):
                    dst[: b - a].copy_(src[a:b])
            if stage_x is not None:
                stage_x[buf][: b - a].copy_(x[a:b])

    def whole(w):  # small weights without the axis: moved once and kept
        if w.device == device:
            return w
        key = ("moved", id(w), device)
        if key not in split.cache:
            split.cache[key] = (
                w,
                w.to(device),
            )  # keeps w alive, so its id stays its own
        return split.cache[key][1]

    def slab_op(k):
        a, b = bounds(k)
        buf = k % buffers
        key = (c.slab, k, device, tuple(id(w) for w in c.host), buffers)
        if key not in split.cache:
            taken = {}

            def take(w):
                # One slice for one weight, however many factors hold it
                # (a map and its adjoint): the slab's kernel is then the
                # whole operator's, with one operand for both.
                if id(w) not in taken:
                    for i, h in enumerate(c.host):
                        if h is w:
                            taken[id(w)] = stage_w[buf][i][: b - a]
                            break
                    else:
                        taken[id(w)] = w[a:b]
                return taken[id(w)]

            take.whole = whole

            split.cache[key] = _product(
                [build(b - a, take) for build in split.builders]
            )
        return split.cache[key]

    out = None
    if not split.summed:
        tail = split.core[-1].oshape[1:]
        out = torch.empty(
            (split.count, *tail),
            dtype=torch.complex64,
            device=home,
            pin_memory=bool(cuda and home.type == "cpu"),
        )
    acc, sure = None, False
    if into is not None:
        there = into.device == device and into.is_contiguous() and not split.post
        into = into if there and split.summed else None
    from ._apply import add_last, last_adds, one_kernel
    from ._runtime import LINE_CALLS, can_add

    calls = kept["calls"] = kept.get("calls", 0) + 1
    pending: list = []  # slabs on their way back to the host
    if two:
        stage(order[0])
    for t, k in enumerate(order):
        a, b = bounds(k)
        buf = k % buffers
        if not two:
            stage(k)  # one buffer: filled when the slab before it is done with it
        elif t + 1 < c.slabs:
            stage(order[t + 1])  # crosses while slab k is computed
        if two and ready[buf] is not None:
            main.wait_event(ready[buf])
        if split.sliced:
            xin = stage_x[buf][: b - a] if stage_x is not None else x[a:b]
        else:
            xin = x
        op_k = slab_op(k)
        for f in op_k._factors():  # maps kept as kernels: this slab's, made now
            f = f.op if isinstance(f, _Adjoint) else f
            if hasattr(f, "_inflate"):
                f._inflate((id(c), calls, k))
        piece = None
        if split.summed and sure and b - a == c.slab:
            _added(op_k, xin, acc, run_whole)
        elif split.summed and _takes(acc) and last_adds(op_k, xin):
            add_last(op_k, xin, acc)
        else:
            can_add(device)  # what earlier kernels said is forgotten
            ran = LINE_CALLS["fused"], LINE_CALLS["plain"]
            piece = run_whole(op_k, xin, out=into if acc is None else None)
            if split.summed and acc is None and b - a == c.slab:
                # The next slabs of this size are the same kernel, which has
                # said whether it can add to what is there.
                now = LINE_CALLS["fused"], LINE_CALLS["plain"]
                once = now == (ran[0] + 1, ran[1]) and one_kernel(op_k, xin)
                sure = once and piece.is_contiguous() and can_add(device)
        if two:
            released[buf] = torch.cuda.Event()
            released[buf].record(main)
        if piece is None:
            pass  # in ``acc`` already
        elif split.summed:
            acc = piece if acc is None else acc.add_(piece)
        elif out.device == piece.device:
            out[a:b] = piece
        else:
            if len(pending) >= 2:
                pending.pop(0)[1].synchronize()
            out[a:b].copy_(piece, non_blocking=True)
            done = torch.cuda.Event()
            done.record(main)
            pending.append((piece, done))
        del piece
    for _, done in pending:
        done.synchronize()
    if two:
        copies.synchronize()
    result = acc if split.summed else out
    if split.post:
        result = run_whole(
            _cached(split, "post", lambda: _product(split.post)), result.to(device)
        )
    return result.to(home)


def _cached(split: Split, key: str, make):
    if key not in split.cache:
        split.cache[key] = make()
    return split.cache[key]
