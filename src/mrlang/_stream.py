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
import threading
import time
import warnings
import weakref
from collections.abc import Sequence
from typing import NamedTuple

import torch

from ._call import extension
from ._carried import Carried
from ._linop import (
    _DERIVED,
    FFT,
    Coils,
    Dwt,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    _Adjoint,
    _Compose,
    as_given,
    bare,
    fleeting,
)

RECHECK = 0.25  # seconds a plan stands before free memory is read again
HEADROOM = 0.2  # the share of memory that is never planned for, see _allowed
#: An operator whose largest intermediate is beyond WHOLE_UP_TO runs in slabs of
#: about SLAB_TARGET even when it would fit whole, on a CPU where that saves
#: memory (runtime/common/slabs.h, ``Cut::saves``).  Measured on an RTX 4060:
#: whole is faster at 25 MiB (32 x 320^2), slabs are faster at 96 MiB (48 x
#: 512^2) and level in time at 54 and 64 MiB (3-D Toeplitz sets, 8 x 96^3 and 8
#: x 4 x 64^3) for well under two thirds of the memory.
WHOLE_UP_TO = 32 << 20
SLAB_TARGET = 16 << 20
#: A solver with less state than this leaves PyTorch's free blocks alone.
KEPT_FROM = 64 << 20


@dataclasses.dataclass(frozen=True)
class Settings:
    budget: int | None = None  # bytes of working memory; None: from free memory
    headroom: float = HEADROOM
    slab: int | None = None  # entries per slab; None: chosen
    streams: int | None = None  # 1 or 2; None: 2 where transfers can overlap
    device: str | None = None  # where the arithmetic runs; None: where the input is
    copies: bool = False  # large arrays held twice where that is faster
    lend: bool = True  # a solve may turn what it is given, and turn it back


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
_SETTINGS = Carried("memory", default=_DEFAULT)

# One idle offer per execution context, always owned by an operator.
# No numerical data or address lookup table lives here. Give the room
# back before another reservation can plan with it.
_IDLE: contextvars.ContextVar = contextvars.ContextVar("mrlang_idle", default=None)


def _evict(reason):
    ref = _IDLE.get()
    if ref is not None:
        _IDLE.set(None)
        if (offer := ref()) is not None:
            offer.drop(reason)


def claim(offer):
    """Stop offering the room for eviction while the caller reads the data."""
    ref = _IDLE.get()
    if ref is None or ref() is not offer:
        offer.drop("scope changed")
        return False
    _IDLE.set(None)
    return bool(offer.entries)


def retain(offer, workspace, inspect, work, hits, attempts):
    """Offer an otherwise dead CPU result to the next normal of its owner."""
    device = torch.device("cpu")
    planner = getattr(extension(), "retain", None)
    if planner is None or _SOLVE.get() is not None:
        return False
    if not planner(
        _allowed(free_memory(device), _own(device), _SETTINGS.get()),
        workspace,
        offer.size,
        inspect,
        work,
        hits,
        attempts,
    ):
        return False
    _evict("replaced")
    _IDLE.set(weakref.ref(offer))
    return True


@contextlib.contextmanager
def memory(
    budget: int | str | None = None,
    headroom: float | None = None,
    slab: int | None = None,
    streams: int | None = None,
    device: str | None = None,
    copies: bool | None = None,
    lend: bool | None = None,
):
    """Manual control of what is otherwise planned automatically.

    ``budget``: working memory an operator may use on the device it runs on
    (bytes, or text such as ``"512MiB"``); by default the memory free at the
    time, less the headroom. The input and result do not count as scratch.
    If an indivisible pass or required staging buffers cannot fit a manual
    budget, execution raises MemoryError. Slab estimates can exceed the
    budget at the minimum granularity, reported as a RuntimeWarning.
    ``headroom``: the share of memory left unused
    (default 0.2), on a card of what is free and what the program holds.
    ``slab``: entries of the split axis per slab.  ``streams``: 1 disables the
    overlap of transfers and arithmetic.
    ``lend``: a solve on a card may turn the coil maps and the data where they lie, for
    its own time, and turn them back at its end, to the bit (the default, where no
    monitor or function of yours is called in between and no other thread runs).  On an
    A40 with 8 coils five iterations of ``fista`` at 256^3 take 70 ms for 86, both with
    402 MiB.  False: for a program that reads them meanwhile.
    ``copies``: a solve may hold the maps a second time instead, where the card has room
    for that eight times over: 63 ms with 1682 MiB.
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
        copies=old.copies if copies is None else bool(copies),
        lend=old.lend if lend is None else bool(lend),
    )
    _evict("scope changed")
    token = _SETTINGS.set(new)
    try:
        yield new
    finally:
        _evict("scope ended")
        _SETTINGS.reset(token)


@dataclasses.dataclass
class _Solve:
    device: torch.device
    free: int  # as found when the outermost solver started
    own: int  # and what PyTorch had handed out there by then
    state: int  # bytes the solvers in progress hold or will hold there
    choices: dict  # by the id of a split: the split, not held, and its Choice
    lent: list = dataclasses.field(default_factory=list)  # to be called at the end


_SOLVE: contextvars.ContextVar[_Solve | None] = contextvars.ContextVar(
    "mrlang_solve", default=None
)


_SHARED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "mrlang_shared", default=False
)


def _device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


#: By device: when its memory was read for a small solve, what was free, and PyTorch's.
_FOUND: dict[torch.device, tuple[float, int, int]] = {}


def _found(device: torch.device, state: int) -> tuple[int, int]:
    """What is free on ``device`` and what PyTorch has handed out there, for a solve
    that holds ``state`` bytes.  A small one takes what was found a moment ago, as
    ``choose`` does: a network may be 17 of them in 5 ms, each with one product."""
    now, small = time.monotonic(), state < KEPT_FROM and device.type == "cuda"
    if small and device in _FOUND and now - _FOUND[device][0] < RECHECK:
        return _FOUND[device][1:]
    found = free_memory(device), _own(device)
    if small:
        _FOUND[device] = (now, *found)
    return found


@contextlib.contextmanager
def reserve(like: torch.Tensor, vectors: float, device=None):
    """Around an iteration: the memory of ``vectors`` arrays like ``like``
    (the iterate, residuals, search directions) is taken out of the budget of
    every operator applied inside, so operators and solver state share one
    budget.  Free memory is read once, at the start, and the plan of each
    operator is made once and kept for the iteration.  The solvers of this
    package do this themselves; a hand-written loop can.  Nested uses add up.
    ``device``: where they are, if not where ``like`` is.

    When the outermost one ends, blocks that PyTorch keeps free on a card may
    go back to it (``tidy``): what follows a solve (FFT plans, another library,
    a denoiser's process) cannot use them.  mri2qmap-bartorch does so after each
    solve (``_release`` in its recon.py): 2.5 GB, and not slower.
    """
    device = _device(like.device if device is None else device)
    if device.type == "cpu":
        _evict("solve")
    state = int(vectors * like.numel() * like.element_size())
    outer = _SOLVE.get()
    if outer is not None and outer.device == device:
        new = _Solve(device, outer.free, outer.own, outer.state + state, {}, outer.lent)
    else:
        new = _Solve(device, *_found(device, state), state, {})
    token = _SOLVE.set(new)
    try:
        yield
    finally:
        _SOLVE.reset(token)
        if outer is None:
            for back in new.lent:
                back()
        if outer is None and device.type == "cuda" and state >= KEPT_FROM:
            tidy(device)


def tidy(device: torch.device) -> None:
    """Blocks that PyTorch keeps free go back to a card on which they are more than
    what is free for everybody else, or on which less than the headroom is: those of
    one stage may have sizes that the next cannot use."""
    free, (pool, used) = torch.cuda.mem_get_info(device)[0], _pool(device)
    idle = pool - used
    least = _SETTINGS.get().headroom * (free + pool)
    if idle > free or (idle >= KEPT_FROM and free < least):
        torch.cuda.empty_cache()


def alone(device: torch.device) -> _Solve | None:
    """The solver in progress, if it has the card for itself and its operators."""
    solve = _SOLVE.get()
    if solve is None or _SHARED.get() or solve.device != _device(device):
        return None
    return solve


@contextlib.contextmanager
def sharing(on: bool = True):
    """Around a solver whose operators take turns on the card with something of which
    nobody here knows what it needs: a network, a prior in Python, what a gradient
    keeps.  A function in host memory then has one part on the card, not two, where two
    take more than half of the memory."""
    token = _SHARED.set(on or _SHARED.get())
    try:
        yield
    finally:
        _SHARED.reset(token)


def to_come(like: torch.Tensor, *ops) -> float:
    """What the operators ``ops`` take on a card when they first run and keep, in arrays
    like ``like``: the parts of a function that waits in host memory.  A schedule counts
    on them (runtime/common/schedules.h), and until then they look free."""

    def of(op) -> int:
        own = getattr(op, "_to_come", None)
        if own is not None:
            return own(not _SHARED.get())
        inside = [term for _, term in getattr(op, "terms", ())]
        if not inside and hasattr(op, "_factors"):
            inside = op._factors()
            inside = inside if len(inside) > 1 else []
        return sum(map(of, inside))

    return sum(map(of, ops)) / max(like.numel() * like.element_size(), 1)


def needed(op, device: torch.device) -> int:
    """Bytes that ``op`` takes on a card beside its input and output, where they are
    counted: samples gridded back and forth, a coil and a coefficient at a time on one
    fine grid; and the general passes, by their plan.  Otherwise -1, and two arrays of
    the solver are assumed.  That is far more than a grid with a basis of rank 4 needs,
    or transforms of a volume, which work in a MiB or so."""
    from . import _composed
    from ._nufft import NUFFT

    if device.type != "cuda" or not isinstance(op, LinearOperator):
        return -1
    if op.__dict__.get("_whole"):  # never in slabs
        return _composed.needed(op, device)
    if (split := find_split(op)) is None:
        return -1
    core = list(_plain(split.core))
    grids = [f for f in core if isinstance(f, NUFFT)]
    maps = [f for f in core if isinstance(f, Coils)]
    if not grids:
        return _composed.needed(op, device) if whole(split, device) else -1
    if len(grids) != 2 or len(core) > len(grids) + len(maps):
        return -1
    if any(len(f.spatial) < 3 for f in grids):  # planes: many in one call
        return -1
    made = max((getattr(f, "_inflated_bytes", 0) for f in maps), default=0)
    return grids[0].gridded.held + made


def apart(
    like: torch.Tensor, vectors: float, device: torch.device, parts, need: int = -1
) -> int:
    """How many of a solver's arrays stay in host memory while it runs on the
    card ``device``: none where its ``vectors`` arrays like ``like`` fit beside
    the bytes the operator needs (``needed``), else the first of ``parts``, sizes in
    arrays like ``like``, until the rest does (``waiting`` in runtime/common/budget.h).
    """
    if device.type != "cuda":
        return 0
    s, solve = _SETTINGS.get(), _SOLVE.get()
    inside = solve is not None and solve.device == device
    free, own = (
        (solve.free, solve.own) if inside else (free_memory(device), _own(device))
    )
    budget = _allowed(free, own, s) - (solve.state if inside else 0)
    one = max(like.numel() * like.element_size(), 1)
    return extension().waiting(vectors, tuple(parts), one, budget, need)


#: An image of this size does not wait on the card for its gradient.
_LARGE = 32 << 20


#: With this many times its size free, an image crosses to the host and back while the
#: card computes, which holds it on the card for a while longer.
_ROOMY = 16

#: Whether what waits for its gradient is of one step alone, see ``one_step``.
_ONE_STEP: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_ONE_STEP", default=False
)

# Serialize host submissions only. Device work continues asynchronously.
_COPY_LOCK = threading.Lock()
#: By device: the stream of those copies.
_COPIES: dict = {}
#: By storage: views at different offsets can overlap the same pending copy.
_LEAVING: dict[int, torch.cuda.Event] = {}


def _roomy(t: torch.Tensor, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return available(device) >= _ROOMY * t.numel() * t.element_size()


def _copies(device: torch.device) -> torch.cuda.Stream:
    with _COPY_LOCK:
        if device not in _COPIES:
            _COPIES[device] = torch.cuda.Stream(device)
        return _COPIES[device]


def leaving(t: torch.Tensor) -> bool:
    """Whether a copy of ``t`` is still on its way, so that nobody may write there."""
    if not t.is_cuda:
        return False
    with _COPY_LOCK:
        if not _LEAVING:
            return False
        events = tuple(_LEAVING.items())
    # query can release the GIL. Do not retire a newer submission, nor
    # delete an event another caller has already retired.
    done = [(at, left) for at, left in events if left.query()]
    storage = t.untyped_storage().data_ptr()
    with _COPY_LOCK:
        for at, left in done:
            if _LEAVING.get(at) is left:
                del _LEAVING[at]
        return storage in _LEAVING


def large(t: torch.Tensor) -> bool:
    """Whether an image that waits for its gradient is worth some work to hold less."""
    return t.numel() * t.element_size() >= _LARGE


def aside(t: torch.Tensor, size: int | None = None) -> torch.Tensor | None:
    """A copy in host memory of an image that waits on a card for its gradient, where
    it is large: there is one of every iteration, and crossing takes a hundredth of
    the time of what is done with it.  None if it stays.  ``fetched`` brings it back.
    ``size``: the bytes of the image, where ``t`` is a smaller form of it.

    Where the card has room the copy is made beside the computing; PyTorch then gives
    the memory on once it is done, and ``leaving`` says if it still is not.  Within
    ``one_step`` it stays then."""
    size = t.numel() * t.element_size() if size is None else size
    if not t.is_cuda or size < _LARGE:
        return None
    if _ONE_STEP.get() and _roomy(t, t.device):
        return None
    try:
        held = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    except RuntimeError:  # the host is short of memory too
        return None
    copies = _copies(t.device)
    producer = torch.cuda.current_stream(t.device)
    room = _roomy(t, t.device)
    # Enqueue and publish together, so the last published event is also
    # the last enqueued. A consumer cannot see a half-submitted transfer.
    with _COPY_LOCK:
        if not room:
            # Do not keep the source alive on a second stream under pressure. Publish
            # completion to the copy queue: backward may run on another stream.
            held.copy_(t, non_blocking=True)
            copies.wait_stream(producer)
        else:
            copies.wait_stream(producer)
            with torch.cuda.stream(copies):
                held.copy_(t, non_blocking=True)
            t.record_stream(copies)
        # This event covers any earlier transfers from the same storage too.
        _LEAVING[t.untyped_storage().data_ptr()] = copies.record_event()
    return held


@contextlib.contextmanager
def one_step():
    """Within, one step is recorded for a whole solve.  Its gradient reads what it
    keeps from the first turn on, so the most that the solve holds is the same if that
    waits in host memory, and both copies are time on top."""
    token = _ONE_STEP.set(True)
    try:
        yield
    finally:
        _ONE_STEP.reset(token)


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
        consumer = torch.cuda.current_stream(self.t.device)
        consumer.wait_event(self.there)
        # A wait orders reads, but cannot delay reuse on the allocating stream.
        self.t.record_stream(consumer)
        self.there = None
        return self.t

    def __del__(self) -> None:
        if getattr(self, "there", None) is not None:  # nobody took it
            self.there.synchronize()


def release(op: LinearOperator) -> None:
    """Drop idle rewrite results, staging buffers and retained slab operators."""
    if (offer := op._kept.get("idle")) is not None:
        offer.drop("released")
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


def copies() -> bool:
    """Whether a solve may hold large arrays twice to be faster (``memory``)."""
    return _SETTINGS.get().copies


def lends() -> bool:
    """Whether a solve may turn its coil maps where they lie (``memory``)."""
    return _SETTINGS.get().lend


def available(device: torch.device) -> int:
    """Bytes a schedule may plan with: what is free less the headroom, or the
    budget set by hand where that is less."""
    if device.type == "cpu" and _SETTINGS.get().budget is not None:
        _evict("workspace")
    return _allowed(free_memory(device), _own(device), _SETTINGS.get())


def least(split: Split | None) -> int:
    """Bytes of a slab of one entry, less than which no budget brings."""
    if split is None:
        return 0
    return 8 * max(math.prod(f.oshape) for f in split.core) // split.count


class WorkspaceError(MemoryError):
    """A known allocation would itself exceed the requested budget."""


def manual(device: torch.device) -> int | None:
    """A user limit less solver vectors on this device. No driver query."""
    asked = _SETTINGS.get().budget
    if asked is not None and device.type == "cpu":
        _evict("workspace")
    if asked is None:
        return None
    solve = _SOLVE.get()
    if solve is not None and solve.device == _device(device):
        asked -= solve.state
    return max(asked, 0)


def share(device: torch.device, split: Split | None) -> int:
    """Bytes that one way through what ``split`` divides may work in: a quarter of what
    a schedule may plan with, or all of a budget set by hand where that is less."""
    settings = _SETTINGS.get()
    asked = manual(device)
    if asked is None:
        return budget(device) // 4
    free = dataclasses.replace(settings, budget=None)
    room = _allowed(free_memory(device), _own(device), free) // 4
    # Search below the one-slab estimate too. A generated way may need
    # less than a slab. The minimum applies only after search fails.
    return min(room, asked)


def _pool(device: torch.device) -> tuple[int, int]:
    """``torch.cuda.memory_reserved`` and ``memory_allocated``.  Each of those writes a
    table of all statistics by name to read one, and we ask several times a product."""
    found = torch.cuda.memory_stats_as_nested_dict(device)
    if not found:  # nothing has run on the card yet
        return 0, 0
    kinds = ("reserved_bytes", "allocated_bytes")
    pool, used = (found[kind]["all"]["current"] for kind in kinds)
    return pool, used


def free_memory(device: torch.device) -> int:
    """Bytes an operator could take on ``device`` now."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        pool, used = _pool(device)
        return int(free + pool - used)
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


def resident() -> tuple[int, int]:
    """Bytes of host memory that this program has now, and the most it has had; zeros
    where the system does not tell."""
    try:
        import resource

        with open("/proc/self/statm") as f:
            now = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        # In KiB on Linux, which is where there is a /proc.
        return now, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError):
        return 0, 0


def _own(device: torch.device) -> int:
    """Bytes of a card in PyTorch's arrays, the caller's and ours."""
    return _pool(device)[1] if device.type == "cuda" else 0


def _allowed(free: int, own: int, settings) -> int:
    """What of ``free`` bytes may be taken beside its ``own``: less the headroom, or as
    set by hand (``mrlang::budget::allowed``)."""
    asked = -1 if settings.budget is None else settings.budget
    return extension().allowed(free, own, settings.headroom, asked)


def by_hand(device: torch.device) -> bool:
    """Whether the budget is the one set by hand, not what is free on ``device``."""
    s = _SETTINGS.get()
    free = free_memory(device) if s.budget is not None else 0
    return s.budget is not None and _allowed(free, _own(device), s) == s.budget


def budget(device: torch.device) -> int:
    """Bytes a step that is no operator (a denoiser, a learned prior) may take on
    ``device`` now, inside a solver less what its vectors will."""
    settings, solve = _SETTINGS.get(), _SOLVE.get()
    if device.type == "cpu" and settings.budget is not None:
        _evict("workspace")
    left = _allowed(free_memory(device), _own(device), settings)
    if solve is not None and solve.device == device:
        left = min(left, _allowed(solve.free, solve.own, settings) - solve.state)
    return max(left, 0)


def given_budget() -> int | None:
    """The bytes that the program allows by itself (``mr.memory(budget=)``), or None."""
    return _SETTINGS.get().budget


def spare(device: torch.device) -> int:
    """Bytes that may be taken for speed alone: they leave the whole headroom, of which
    ``budget`` gives up to half where little is left."""
    s, solve = _SETTINGS.get(), _SOLVE.get()
    free, own = free_memory(device), _own(device)
    left = free - s.headroom * (free + own)
    if solve is not None and solve.device == device:
        most = solve.free - s.headroom * (solve.free + solve.own)
        left = min(left, most - solve.state)
    return max(int(left if s.budget is None else min(left, s.budget)), 0)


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


def _unsliced(f: LinearOperator, take) -> LinearOperator:
    """A factor that goes into every slab whole, where the arithmetic runs."""
    if isinstance(f, _Adjoint):
        return _unsliced(f.op, take).H
    spread = fleeting(f)
    if spread is not None:
        there = spread.of(_here(take, spread.compact))
        return f if there is spread else _clone(f, _spread=there)
    if isinstance(f, Multiply):
        w = _here(take, f.weights)
        return f if w is f.weights else _clone(f, weights=w)
    if getattr(take, "device", None) is not None and any(
        isinstance(v, torch.Tensor) for v in f.__dict__.values()
    ):
        raise ValueError(f"{f!r} cannot be moved to a card on its own")
    return f


def _across(f: LinearOperator) -> bool:
    """Whether ``f`` is a matrix across the leading axis."""
    return isinstance(f, Mix) and f.axis == 0 and not f.packed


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
        if _across(inner):  # sums the axis away
            got = _restrict(inner, False) if present else None
            return None if got is None else (False, lambda n, take: got[1](n, take).H)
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
            spread = fleeting(f)
            if spread is not None and hasattr(take, "rows"):
                # Written out for the slab, not to slice what is written out.
                if covers:
                    spread = spread.part(n, take)
                else:
                    spread = spread.of(take.whole(spread.compact))
                return _clone(
                    f,
                    _spread=spread,
                    ishape=f.ishape if fan_out else (n, *f.ishape[1:]),
                    oshape=(n, *f.oshape[1:]),
                )
            return _clone(
                f,
                weights=take(f.weights) if covers else _here(take, f.weights),
                ishape=f.ishape if fan_out else (n, *f.ishape[1:]),
                oshape=(n, *f.oshape[1:]),
            )

        return True, build
    if _across(f) and not present:
        # A row of the matrix for each entry: the maps of slices excited together,
        # (coils, slices, ...), a coil at a time.
        return True, lambda n, take, f=f: _clone(
            f, weights=take(f.weights), oshape=(n, *f.oshape[1:])
        )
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
    cut: object  # what the planner makes of it (runtime/common/slabs.h, ``Cut``)
    cache: dict = dataclasses.field(default_factory=dict)

    # These are asked for whenever a plan is made, which every solve does.
    @functools.cached_property
    def per_entry(self) -> int:
        """Elements of the largest array a slab of one entry passes through."""
        return self.cut.per_entry()

    @functools.cached_property
    def zero_filled(self) -> bool:
        """Whether the core is a zero-filled convolution, which on a card
        the compiler writes as one kernel of line passes."""
        return self.cut.zero_filled()

    @functools.cached_property
    def weights(self) -> list[torch.Tensor]:
        """The weights that are sliced with the slab."""
        seen: list[torch.Tensor] = []

        def take(w):
            if not any(w is s for s in seen):
                seen.append(w)
            return w[:1]

        take.probe = True  # only asking which weights: nothing need be made
        take.rows, take.whole = lambda w: w[:1], lambda w: w
        for build in self.builders:
            build(1, take)
        return seen


def _is_sum(f: LinearOperator) -> bool:
    return hasattr(f, "terms") and hasattr(f, "iaxis")


def _plain(factors):
    """The factors, less that one is an adjoint, and those of a sum's terms."""
    for f in factors:
        f = f.op if isinstance(f, _Adjoint) else f
        yield f
        if _is_sum(f):
            for _, term in f.terms:
                yield from _plain(term._factors())


def _described(f: LinearOperator, ways: tuple) -> tuple:
    """A factor as the planner reads it (slabs.h, ``Factor``); ``ways``: how it
    acts on a slab without and with the leading axis."""
    g, adjoint = (f.op, True) if isinstance(f, _Adjoint) else (f, False)
    if isinstance(g, Multiply):
        kind = 1
    elif isinstance(g, FFT):
        kind = 2
    else:
        kinds = getattr(g, "corner", False), _across(g), getattr(g, "_view", False)
        kind = 3 + kinds.index(True) if True in kinds else 6 * _is_sum(g)
    after = (-1 if way is None else int(way[0]) for way in ways)
    axes = len(g.axes) if kind == 2 else 0
    return kind, adjoint, tuple(f.ishape), tuple(f.oshape), *after, axes


def find_split(op: LinearOperator) -> Split | None:
    if "split" in op._kept:
        return op._kept["split"]
    # In order of application; the split is kept, so not ``op`` itself.
    order = [bare(f) if f is op else f for f in reversed(op._factors())]
    ways = [(_restrict(f, False), _restrict(f, True)) for f in order]
    from ._rewrite import slab_loop

    described = tuple(map(_described, order, ways))
    native = extension()
    loop = slab_loop(described)
    cut = native.scheduled_cut(described, loop) if loop else None
    found = None
    if cut is not None:
        begin, end, first, last, count, sliced, summed = cut.places()
        builders, there = [], sliced
        for i in range(begin, end):
            if first <= i < last:
                there, build = ways[i][there]
            else:  # a map for every coil

                def build(n, take, f=order[i]):
                    return f

            builders.append(build)
        core = order[begin:end]
        found = Split(
            order[:begin], core, builders, order[end:], count, sliced, summed, cut
        )
    op._kept["split"] = found
    return found


def _transforms(f: LinearOperator) -> bool:
    return isinstance(f.op if isinstance(f, _Adjoint) else f, FFT)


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


class Limit(NamedTuple):
    """Under which budget set by hand a way through an operator was chosen."""

    usual: int  # bytes it might have worked in without one
    least: int  # those it may work in under any (``least``)
    budget: int | None

    def _at(self, budget: int | None) -> int:
        return self.usual if budget is None else min(self.usual, budget)

    def passed(self, work: int | None, device: torch.device) -> bool:
        """Whether the budget of now asks for another choice: it leaves more than there
        was, or less than the way works in (None: not known)."""
        now, then = self._at(manual(device)), self._at(self.budget)
        return now > then or (now < then and (work is None or work > now))


class Passes:
    """The passes of a product that could go in slabs.  They hold little by themselves,
    so only what the user sets by hand is asked: entries of a slab, a budget, or
    another device for the arithmetic."""

    def __init__(
        self,
        split: Split | None,
        work: int,
        limit: Limit | None = None,
        *,
        scratch: int | None = None,
    ) -> None:
        self.work, self.least = work, least(split)
        self.limit = limit
        self.divisible = split is not None
        self.scratch = work if scratch is None else scratch

    def whole(self, device: torch.device) -> bool:
        s = _SETTINGS.get()
        if self.divisible:
            if s.slab is not None:
                return False
            if s.device and _device(torch.device(s.device)) != _device(device):
                return False
        if self.limit is not None and self.limit.passed(self.work, device):
            return False
        left = manual(device)
        if left is None or self.work <= left:
            return True
        if self.divisible and self.work > self.least:
            return False
        # A divisible way can be kept at the one-entry floor when only the
        # solver's estimated reservations cross the limit. The pass scratch
        # itself must still fit even if all those vectors could be lent.
        if self.scratch > (s.budget if self.divisible else left):
            raise WorkspaceError(
                f"selected passes require {self.scratch} bytes of scratch, "
                f"mr.memory budget leaves {left} bytes after solver reservations"
            )
        _over(self.work, left, "passes")
        return True


def _over(working: int, left: int, what: str) -> None:
    warnings.warn(
        f"{what} estimated working memory {working} bytes exceeds the "
        f"remaining mr.memory budget of {left} bytes. The budget cannot be "
        "guaranteed at this granularity.",
        RuntimeWarning,
        stacklevel=3,
    )


@dataclasses.dataclass
class Kernels:
    """A kernel fallback can lose to passes when the budget changes."""

    split: Split | None
    limit: Limit


def whole(split: Split | Passes | Kernels, device: torch.device) -> bool:
    """Whether what ``split`` divides runs in one go now."""
    if type(split) is Passes:
        return split.whole(device)
    if type(split) is Kernels:
        if split.limit.passed(None, device):
            return False
        split = split.split
        if split is None:
            return True
    return choose(split, device).whole


def stands(splits, device: torch.device) -> float | None:
    """For how many seconds all of ``splits`` run in one go without another look,
    outside a solve and with the settings of now; None where one does not."""
    if not all(whole(split, device) for split in splits):
        return None
    if _SOLVE.get() is not None:
        return 0.0
    now, seconds = time.monotonic(), math.inf
    for split in splits:
        if type(split) is Kernels:
            split = split.split
        if split is not None and type(split) is not Passes:
            kept = split.cache.get(_kept_key(_device(device), _SETTINGS.get(), True, 0))
            seconds = min(seconds, 0.0 if kept is None else kept[0] + RECHECK - now)
    return seconds


def _kept_key(input_device: torch.device, s: Settings, lock: bool, state: int):
    return "choice", input_device, s, lock, state


def choose(split: Split, input_device: torch.device, lock: bool = True) -> Choice:
    s = _SETTINGS.get()
    input_device = _device(input_device)
    device = _device(torch.device(s.device) if s.device else input_device)
    solve = _SOLVE.get()
    if solve is not None and solve.device != device:
        solve = None
    if solve is not None:
        key = (id(split), input_device, s, lock)
        # By the split itself: a solve makes and drops operators, and a new one may lie
        # where another was, whose slabs are not its own.
        of, c = solve.choices.get(key, (None, None))
        if of is not None and of() is split:
            return c
    lasting = solve is None or solve.state < KEPT_FROM
    if lasting:
        # Outside a solve, and in a small one (the steps of a network are solves
        # of one application each), the plan of an operator is kept for a moment:
        # asking the driver for free memory and working the plan out on
        # every application cost a 2-D SENSE normal on an RTX 4060 four to
        # seven times its own 0.3 ms.  A loop of applications reuses it; a
        # card that fills up meanwhile is seen at the next look.
        state = 0 if solve is None else solve.state
        kept_key = _kept_key(input_device, s, lock, state)
        kept = split.cache.get(kept_key)
        now = time.monotonic()
        if kept is not None and now - kept[0] < RECHECK:
            return kept[1]
    host = [w for w in split.weights if w.device != device]
    input_on_host = input_device != device and split.sliced
    free = solve.free if solve is not None else free_memory(device)
    own = solve.own if solve is not None else _own(device)
    state = solve.state if solve is not None else 0
    budget = _allowed(free, own, s)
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
    # Maps a slab inflates from k-space kernels (CoilKernels).
    bases = list(_plain(split.core))
    made = {id(f.__dict__): getattr(f, "_inflated_bytes", 0) for f in bases}
    # Masks that are written out for a slab, and those every slab reads whole.
    masks = {}
    for f in bases:
        spread = fleeting(f)
        if spread is None:
            continue
        if len(spread.shape) - int(f.pairs) == len(f.oshape):
            made[id(spread)] = spread.bytes // spread.shape[0]
        else:
            masks[id(spread)] = spread.bytes
    budget = max(budget - sum(masks.values()), 0)
    walks = s.slab is None and _walks(split, device, host, input_on_host)

    def planned(walks: bool = walks):
        return split.cut.plan(
            device.type == "cuda",
            torch.get_num_threads(),
            # Along a trajectory, or places of the grid.
            any(hasattr(f, "traj") or hasattr(f, "_on_grid") for f in bases),
            any(getattr(f, "_split_divides", False) for f in [*split.core, *bases]),
            walks,
            _line_volumes(split, device) if walks else 0,
            sum(made.values()),
            sum(w[:1].numel() * w.element_size() for w in host),
            input_on_host,
            pinned,
            # On a card, two arrays and what cuFFT works in: the safe count.
            device.type == "cpu" and _one_kernel(split, device, bases),
            s.slab or 0,
            s.streams or 0,
            WHOLE_UP_TO,
            SLAB_TARGET,
            budget,
        )

    if walks and device.type == "cpu" and _flat(split):
        # An image a thread: with too little room for those, slabs of the coils, unless
        # one of these holds more.
        held = _line_volumes(split, device)
        walks = held <= budget or held <= planned(False)[3]
    slab, slabs, streams, working, wanted, why = planned(walks)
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
        most = _allowed(free, own, dataclasses.replace(s, budget=None))
        by_hand = s.budget is not None and s.budget <= most
        freed = 0 if by_hand else gc.collect()
        if device.type in ("cpu", "cuda") and not by_hand:
            # And the scratch volumes the kernels keep between calls.
            from . import _runtime

            freed += _runtime.release_scratch(device)
        if freed:
            free, own = free_memory(device), _own(device)
            budget = max(_allowed(free, own, s) - sum(masks.values()), 0)
            slab, slabs, streams, working, wanted, why = planned(walks)
    if s.budget is not None and streams == 2 and working > budget and s.streams is None:
        # A second staging buffer is optional. Try one before reporting a shortfall.
        pinned = False
        slab, slabs, streams, working, wanted, why = planned(walks)
    if s.budget is not None and working > budget:
        why += (
            f", estimated working memory exceeds remaining budget by "
            f"{working - budget} bytes"
        )
    c = Choice(
        device, slab, slabs, streams, host, input_on_host, working, budget, free,
        s.headroom, why, state,
    )  # fmt: skip
    if solve is not None:
        # A choice owns the staged tensors. Their last consumer may go
        # away long before an outer solve ends. Do not retain the solve
        # in its own callback or evict a replacement at a reused address.
        owner = weakref.ref(solve)

        def expire(ref):
            active = owner()
            if active is not None:
                entry = active.choices.get(key)
                if entry is not None and entry[0] is ref:
                    del active.choices[key]

        solve.choices[key] = weakref.ref(split, expire), c
    if lasting:
        split.cache[kept_key] = (now, c)
    return c


def _flat(split: Split) -> bool:
    """Whether a line kernel gives the images of this split to a thread each: at
    their own size, transformed along two axes."""
    plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
    if split.zero_filled or any(type(f).__name__ == "Fold" for f in plain):
        return False
    return all(len(getattr(f, "axes", ())) < 3 for f in plain)


def _line_volumes(split: Split, device: torch.device) -> int:
    """Bytes the one line kernel of a split keeps between its passes, whatever
    the number of entries."""
    plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
    folds = [f for f in plain if type(f).__name__ == "Fold"]
    if folds or not split.zero_filled:
        threads = torch.get_num_threads()
        # A convolution along the readout (``_lattice._convolved``) is of the sums.
        if folds and split.zero_filled and device.type == "cpu":
            first, other = folds[0], folds[1] if len(folds) > 2 else None
            readout, last = first.oshape[-1], first.axis + first.onto.shape[-1] - 1
            axes = [f.axes[0] for f in plain if isinstance(f, FFT)]
            along = next((a for a in axes if a + 1 < len(first.oshape)), last)
            lines = first.oshape[along] * (other.many if other else 1)
            return extension().fold_sums(lines, readout, split.count, threads)
        if folds and device.type == "cpu":
            spans = [(f.ishape, f.axis, f.axis + f.onto.shape[-1]) for f in folds]
            planes = tuple(shape[a:b] for shape, a, b in spans)
            inside = any(b == len(shape) for shape, _, b in spans)
            return extension().fold_volumes(planes, inside, threads)
        if folds:  # ``in_three`` of fold.cuh: the sums of a few coils, else nothing
            first = folds[0]  # and its adjoint, or two and theirs
            short = split.zero_filled or any(isinstance(f, FFT) for f in plain)
            if len(folds) > 2 and split.zero_filled:  # the acquired lines, of a few
                sets = folds[1].many
                some = min(max(first.many * sets, 4), split.count)
                return 8 * math.prod(first.oshape) // (split.count * sets) * some
            if len(folds) > 2 or not short:
                return 0
            some = first.many // 2 if first.many >= 4 else 1
            return 8 * math.prod(first.oshape) // split.count * min(some, split.count)
        from ._counts import callback_volumes, host_volumes

        if device.type == "cpu":
            return host_volumes(_product(split.core), split.count)
        return callback_volumes(_product(split.core))
    return split.cut.volumes(device.type == "cuda", torch.get_num_threads())


def _walks(split: Split, device, host, input_on_host: bool) -> bool:
    """Whether the split's core runs here as one generated line kernel,
    which loops over the entries itself with one entry's volumes."""
    if host or input_on_host:
        return False
    from . import _runtime

    if device.type == "cuda" and not split.zero_filled:
        return _in_one(split, device)
    if not split.zero_filled:
        return device.type == "cpu" and _in_lines(split, device)
    if device.type == "cuda":
        return _runtime.lines() is not None
    if device.type != "cpu" or _runtime.cpu_lines() is None:
        return False
    if "panels" not in split.cache:
        # Not every form has one: the catalog is the host's own.
        # What only moves elements (`Reshape`, `Permute`) has no place in a kernel.
        from ._shape import _Moves

        op = _product(split.core)
        views = any(isinstance(f, _Moves) for f in op._factors())
        split.cache["panels"] = not views and _runtime.line_kernel(op, device)
    return split.cache["panels"]


def _in_lines(split: Split, device: torch.device) -> bool:
    """Whether the core goes through the CPU's line kernel, which walks the coils
    itself: a volume at its own size, where all threads work on one coil (160^3,
    rank 4, 6 coils as kernels, 4 cores: 0.65 s and 727 MiB in slabs of 4, 0.63 s
    and 431 MiB a coil at a time), a regular pattern, whose kernel holds a few lines
    of it, or flat images, of which each thread holds one.  Those the kernel leaves
    to the plain one if few of them meet many threads."""
    threads = torch.get_num_threads()
    if ("lines", device, threads) not in split.cache:
        from . import _host, _runtime
        from ._apply import _step

        plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
        alone = split.summed and not any(map(_is_native, plain))
        volume = any(len(getattr(f, "axes", ())) > 2 for f in plain)
        volume = volume or any(type(f).__name__ == "Fold" for f in plain)
        if alone and not volume:
            op = _product(split.core)
            # A generated kernel: the passes, which take one axis too, are no step.
            alone = _runtime.compiled(op, device)
            alone = alone and _host.lines(op, threads) != _host.plain(op, threads)
        step = _step(_product(split.core), device, torch.complex64) if alone else None
        split.cache["lines", device, threads] = getattr(
            step and step.fn, "fused", False
        )
    return split.cache["lines", device, threads]


def _one_kernel(split: Split, device: torch.device, plain: list) -> bool:
    """Whether the split's core is one compiled kernel here."""
    if "fused" not in split.cache:
        from ._runtime import has_kernel

        alone = not any(map(_is_native, plain))
        split.cache["fused"] = alone and any(has_kernel(_product(split.core), device))
    return split.cache["fused"]


def _is_native(f: LinearOperator) -> bool:
    return getattr(f, "_native", False)


def _in_one(split: Split, device: torch.device) -> bool:
    """Whether a card's kernel walks the coils of the core itself: inside the
    library's transform (runtime/cuda/lines/callbacks.cuh), one coil and coefficient
    at a time in one volume, by lines (lines.cuh), a few images at a time, or for a
    regular pattern (fold.cuh).

    The last two read the image once for a few coils and add these up before they
    write it.  Given the coils one by one they read and write the image for each: 256
    slices of 256^2, 8 coils, with a plane in the card's cache, 16.3 ms on an A40 where
    the same by hand, all coils in one call, took 9.7.  And the formula, asked about
    one coil of a regular pattern, takes the plain kernel instead: 32 x 432 x 496, 12
    coils, 12.3 ms for 8.1."""
    from . import _runtime

    # Maps kept as k-space kernels are made a coil at a time: slabs of one.
    plain = [f.op if isinstance(f, _Adjoint) else f for f in split.core]
    if any(_is_native(f) or hasattr(f, "_inflated_bytes") for f in plain):
        return False
    folds = any(type(f).__name__ == "Fold" for f in plain)
    if not folds and not any(map(_transforms, split.core)):
        return False
    if _runtime.lines() is None and _runtime.callback_lines() is None:
        return False
    key = "one", device, manual(device)  # which ways fit depends on it
    if key not in split.cache:
        from ._apply import _step

        op = _product(split.core)
        split.cache[key] = False  # what is asked while a trial runs
        fn = getattr(_step(op, device, torch.complex64), "fn", None)
        split.cache[key] = any(getattr(fn, name, False) for name in ("inside", "fused"))
    return split.cache[key]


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
    kept = f"{_mib(c.free)} free, a headroom of {c.headroom:.0%} is left"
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
                "and smooths them slightly"
                + (
                    ""
                    if c.host
                    else "; maps given in host memory cross a part at a time"
                ),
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


def _moved_version(w: torch.Tensor) -> int | None:
    return None if w.is_inference() else w._version


def _moved_weights(split: Split, device: torch.device) -> dict:
    """The unsliced weights on this device, valid for this application."""
    moved = split.cache.setdefault(("moved", device), {})
    changed = [
        k
        for k, (w, _, version) in moved.items()
        if version is None or _moved_version(w) != version
    ]
    if changed:
        # A slab can hold a row of the copy, or an array made from it (a
        # broadcast weight, for example). Its native launch can also outlive
        # the Python callback. Rebind both, rather than update the copy alone.
        for key in list(split.cache):
            if isinstance(key, tuple) and key:
                if key[0] == "slab" and key[3] == device:
                    del split.cache[key]
                elif key[0] == "stage" and key[2] == device:
                    kept = split.cache[key][2]
                    for name in ("launches", "made"):
                        kept[name][:] = [None] * len(kept[name])
        for k in changed:
            del moved[k]
    return moved


def _whole_weight(moved: dict, w: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move a weight once while its value is known unchanged."""
    if w.device == device:
        return w
    key = id(w)
    if key not in moved:
        version = _moved_version(w)
        # Keep w alive, so its id stays its own.
        moved[key] = (w, w.to(device), version)
    return moved[key][1]


@functools.cache
def _driver() -> tuple[int, ...]:
    """The addresses of the driver's functions in ``Driver`` (runtime/python/walk.h)."""
    lib = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    names = (
        "cuEventCreate",
        "cuEventDestroy_v2",
        "cuEventRecord",
        "cuStreamWaitEvent",
        "cuEventSynchronize",
        "cuStreamSynchronize",
        "cuMemcpyHtoDAsync_v2",
        "cuMemcpyDtoHAsync_v2",
    )
    return tuple(ctypes.cast(lib[name], ctypes.c_void_p).value for name in names)


def _takes(acc: torch.Tensor | None) -> bool:
    """Whether a library's step can add into this answer of earlier slabs."""
    return acc is not None and acc.dtype == torch.complex64 and acc.is_contiguous()


def _stage_mark(kept: dict, weights: Sequence[torch.Tensor]) -> int:
    """Generation of staged weights for Walk.  An unversioned tensor must
    cross again, since we cannot establish that it has not changed."""
    versions = [None if w.is_inference() else w._version for w in weights]
    if None in versions or versions != kept["versions"]:
        kept["versions"], kept["mark"] = versions, kept["mark"] + 1
    return kept["mark"]


def run(op: LinearOperator, x: torch.Tensor, run_whole, into=None, onto=None):
    """Apply ``op`` in slabs if the plan says so; None if it runs whole.
    ``run_whole(op, x, out=None)`` applies an operator without splitting it.
    ``into``: where a sum over the slabs is made, if it can be.  The answer is
    then that tensor, and no slab has a volume of its own beside it where
    its kernel adds (bartorch's coils add into one image, ``ZOut::store`` in
    src/csrc/ops/paired.cu).
    ``onto``: what a sum over the slabs is added to, if it can be: then that tensor
    comes back, else an answer of its own and ``onto`` is as it was."""
    if op.__dict__.get("_whole") or x.dtype != torch.complex64:
        return None
    split = find_split(op)
    if split is None:
        return None
    c = choose(split, x.device)
    if (left := manual(c.device)) is not None:
        if c.host or c.input_on_host:
            one = sum(w[:1].nbytes for w in c.host)
            if c.input_on_host:
                one += x[:1].nbytes
            staged = one * c.slab * c.streams
            if staged > left:
                raise WorkspaceError(
                    f"slab staging requires {staged} bytes, mr.memory budget "
                    f"leaves {left} bytes after solver reservations"
                )
        if c.whole and c.working > c.budget:
            _over(c.working, c.budget, "whole kernel")
    if c.whole:
        return None
    device, home = c.device, x.device
    moved = _moved_weights(split, device)
    cuda = device.type == "cuda"
    if split.pre or not split.sliced:
        x = x.to(device)
    if split.pre:
        x = run_whole(_cached(split, "pre", lambda: _product(split.pre)), x)
    if (inside := _core_whole(split, c)) is not None:
        x = run_whole(inside, x)
        if split.post:
            x = run_whole(_cached(split, "post", lambda: _product(split.post)), x)
        return x.to(home)
    if left is not None and c.working > c.budget:
        _over(c.working, c.budget, "slab")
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
        stream = torch.cuda.Stream(device) if two else None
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
            # The copy stream, the events that say a buffer is no longer read, and
            # which slab each buffer holds, belong to the operator and last from
            # one application to the next (runtime/python/walk.h).
            {
                "stream": stream,
                "walk": extension().Walk(
                    c.slabs,
                    c.slab,
                    split.count,
                    split.sliced,
                    buffers,
                    stream.cuda_stream if two else None,
                    _driver() if cuda else (),
                    (),  # what waits here may be maps, which the first pass reads
                ),
                "launches": [None] * c.slabs,
                "made": [None] * c.slabs,  # what those have the addresses of
                "calls": 0,
                "versions": None,
                "mark": 0,
            },
        )
    stage_w, stage_x, kept = split.cache[skey]

    def bounds(k):
        return k * c.slab, min((k + 1) * c.slab, split.count)

    def whole(w):
        return _whole_weight(moved, w, device)

    def slab_op(k):
        a, b = bounds(k)
        buf = k % buffers
        key = ("slab", c.slab, k, device, tuple(id(w) for w in c.host), buffers)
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
            take.rows = lambda w: whole(w)[a:b]

            made = _product([build(b - a, take) for build in split.builders])
            if split.summed and c.slabs > 1:
                made.__dict__["_added"] = True  # timed together with the sum
            split.cache[key] = made
        return split.cache[key]

    out = None
    if into is not None and (
        into.device != device or not into.is_contiguous() or split.post
    ):
        into = None
    if not split.summed and into is not None and into.dtype == torch.complex64:
        out = into.view(split.core[-1].oshape)
    elif not split.summed:
        tail = split.core[-1].oshape[1:]
        out = torch.empty(
            (split.count, *tail),
            dtype=torch.complex64,
            device=home,
            pin_memory=bool(cuda and home.type == "cpu"),
        )
    acc = None
    if onto is not None and split.summed and not split.post and _takes(onto):
        acc = onto if onto.device == device else None
    from . import _apply

    # What runs a slab without this module: known once it has run, and only for
    # slabs whose kernels take the same weights every time.
    short = run_whole is _apply._run
    launches = kept["launches"] if short else [None] * c.slabs
    kept["calls"] += 1
    calls = kept["calls"]

    def slab(k, xin, target, add):
        op_k = slab_op(k)
        made = [f for f in _plain(op_k._factors()) if hasattr(f, "_inflate")]
        for f in made:  # maps kept as kernels: made now
            f._inflate((id(c), calls, k))
        if add and _apply.last_adds(op_k, xin):
            _apply.add_last(op_k, xin, target)
            return target
        y = run_whole(op_k, xin, out=target, add=add)
        if short and not made and "again" in op_k._kept:
            again = op_k._kept["again"]
            launches[k], kept["made"][k] = again[0], again[-1]
        return y

    # The weights of a slab are there already, unless they have been written to
    # since (PyTorch counts its own in-place writes; after a write it cannot see,
    # through NumPy for one, call mr.release).
    mark = _stage_mark(kept, c.host)
    places = tuple(
        (*w, *(stage_x[i : i + 1] if stage_x else ())) for i, w in enumerate(stage_w)
    )
    with torch.cuda.device(device) if cuda else contextlib.nullcontext():
        made = kept["walk"].run(
            x,
            out,
            acc,
            into if split.summed else None,
            out is not None and out.device != device,
            (*c.host, x) if stage_x else tuple(c.host),
            places,
            launches,
            slab,
            mark,
            torch.cuda.current_stream(device).cuda_stream if cuda else None,
        )
    result = made if split.summed else out
    if split.post:
        result = run_whole(
            _cached(split, "post", lambda: _product(split.post)), result.to(device)
        )
    return result.to(home)


def _core_whole(split: Split, c: Choice) -> LinearOperator | None:
    """What lies between the ends of ``split``, where passes take it whole now.  They
    were not asked for before: with its ends, a signal model's Jacobian and its adjoint,
    the product has none.  Echoes of 24 x 64^2, 8 coils, under half of what the fit
    takes: a slab for each coil, 1.4 times the time without a budget."""
    s = _SETTINGS.get()
    if not (split.pre or split.post) or c.host or c.input_on_host or s.slab:
        return None
    from . import _composed

    op = _cached(split, "whole core", lambda: _product(split.core))
    passes = _composed.chosen(op, c.device, torch.complex64)
    if passes is None:
        return None
    asked = _composed.allowed(op, passes, c.device)
    return op if asked is None or asked.whole(c.device) else None


def entries(split: Split, first: int, count: int) -> LinearOperator:
    """The core of ``split`` for some entries of its axis, with weights that are where
    it runs; kept."""

    def make():
        taken: dict = {}

        def take(w):  # one slice for one weight, however many factors hold it
            return taken.setdefault(id(w), w[first : first + count])

        take.whole = lambda w: w
        take.rows = lambda w: w[first : first + count]
        return _product([build(count, take) for build in split.builders])

    return _cached(split, ("entries", first, count), make)


def inflate(op: LinearOperator, token) -> None:
    """Maps that ``op``, some entries of another, keeps as kernels: made now."""
    for f in _plain(op._factors()):
        if hasattr(f, "_inflate"):
            f._inflate(token)


@contextlib.contextmanager
def within_budget(device: torch.device, what: str, instead: str):
    """Around work on a card whose memory is not planned as a whole: says so where it
    took more than the budget set by hand.  ``instead``: what takes less."""
    most = given_budget()
    if most is None or device.type != "cuda":
        yield
        return
    held, before = _own(device), torch.cuda.max_memory_allocated(device)
    yield
    peak = torch.cuda.max_memory_allocated(device)
    # A higher peak from before hides this one: PyTorch's count is the program's own.
    if peak > before and peak - held > most:
        warnings.warn(
            f"{what} took {_mib(peak - held)} beside what was held, over the "
            f"{_mib(most)} of mr.memory(budget=): {instead}",
            stacklevel=4,
        )


def _cached(split: Split, key, make):
    if key not in split.cache:
        split.cache[key] = make()
    return split.cache[key]
