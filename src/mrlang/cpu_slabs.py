"""Opt-in CPU schedules for a through-plane separable Cartesian SENSE normal."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from itertools import product
from threading import Lock

import torch

from . import _composed, _lattice, _stream, _wisdom
from ._autograd import tracked
from ._encodings import Sense

__all__ = ["plan_sense_slabs", "SenseSlabs", "Slab", "Schedule"]

_CPU = torch.device("cpu")


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _context(width):
    if torch.get_num_threads() != 1 or _wisdom.on():
        raise ValueError(
            "use one CPU worker and disable wisdom for fixed slab schedules"
        )
    if os.environ.get("MRLANG_COMPOSED") == "0":
        raise ValueError("CPU pass selection is disabled")
    if torch._C._are_functorch_transforms_active() or torch.is_autocast_enabled("cpu"):
        raise ValueError("slab plans require fixed precision and no transforms")
    settings = _stream._SETTINGS.get()
    if settings.device is not None and torch.device(settings.device).type != "cpu":
        raise ValueError("slab plans run on CPU")
    if settings.slab is not None and (
        not _integer(settings.slab) or settings.slab < width
    ):
        raise ValueError("two-slab plan exceeds the requested slab width")
    return _stream.budget(_CPU)


def _check(t, dtype, ndim):
    if (
        not isinstance(t, torch.Tensor)
        or t.device != _CPU
        or t.dtype != dtype
        or t.layout != torch.strided
        or t.ndim != ndim
        or not t.numel()
        or not t.is_contiguous()
        or t.is_conj()
        or t.is_neg()
        or tracked(t)
    ):
        raise ValueError(f"need a fixed contiguous {ndim}D {dtype} CPU tensor")


def _pins(value, choices):
    pair = (value, value) if isinstance(value, str) else value
    if (
        not isinstance(pair, tuple | list)
        or len(pair) != 2
        or any(v not in choices for v in pair)
    ):
        raise ValueError(f"give one or two of {choices}")
    return tuple(pair)


@dataclass(frozen=True)
class Slab:
    """One exact native route and one map storage decision."""

    start: int
    stop: int
    name: str
    retain: bool
    map_bytes: int
    work_bytes: int

    @property
    def route(self):
        return "kernels" if self.name == _composed.PARTS else "passes"


@dataclass(frozen=True)
class Schedule:
    """Byte estimates include expanded maps, output and local work."""

    slabs: tuple[Slab, Slab]
    retained_bytes: int
    peak_bytes: int


def _normal(weights, interval):
    base, modulation, mask = weights
    maps = base[:, None] * modulation[interval]
    if not torch.isfinite(torch.linalg.vector_norm(maps, ord=math.inf)):
        raise ValueError("nonfinite coil maps")
    op = Sense(maps, mask=mask).N
    # This is already a slab. Preserve its axes even when a flat kernel
    # would let without_ones wrap a singleton plane in two reshapes.
    op._whole = True
    if _lattice.stand_in(op, _CPU) is not op:
        raise ValueError("a rewritten sampling layout needs its own slab plan")
    return op


def _options(weights, interval, route, storage, refusals):
    # Inspect one slab's actual executable forms without running a timing vote.
    op = _normal(weights, interval)
    modes = []
    if route != "kernels":
        candidates = [
            (way.moved, way.work, name)
            for name, way in _composed._every_way(op, _CPU, False).items()
            if name.endswith(" / passes")
        ]
        if candidates:
            _, work, name = min(candidates)
            modes.append((name, 8 * work))
        else:
            refusals.append(f"{interval}: no executable passes")
    if route != "passes":
        apart = _composed._apart_from(op, _CPU, within=0)
        if apart is not None and apart[1] >= 0:
            modes.append((_composed.PARTS, apart[1]))
        else:
            refusals.append(f"{interval}: no separate kernels")
    base, modulation, _ = weights
    return tuple(
        Slab(
            interval.start,
            interval.stop,
            name,
            retain,
            len(base) * modulation[interval].nbytes,
            work,
        )
        for name, work in modes
        for retain in (True, False)
        if storage == "auto" or retain == (storage == "retain")
    )


def _schedule(slabs, output_bytes, plane_bytes):
    retained = sum(s.map_bytes for s in slabs if s.retain)
    work = max(
        (s.stop - s.start) * plane_bytes
        + s.work_bytes
        + (0 if s.retain else s.map_bytes)
        for s in slabs
    )
    return Schedule(slabs, retained, output_bytes + retained + work)


def _rank(schedule):
    # Building a fresh operator and binding maps on every replay dominated
    # the small-grid measurements. Avoid these builds before ranking traffic.
    return (
        sum(not s.retain for s in schedule.slabs),
        sum(s.map_bytes for s in schedule.slabs if not s.retain),
        sum(s.route == "kernels" for s in schedule.slabs),
        schedule.peak_bytes,
    )


def _bind(weights, s):
    op = _normal(weights, slice(s.start, s.stop))
    _composed.force(op, _CPU, s.name)
    handle = op._kept["composed", _CPU]
    if handle is None:
        if s.route != "kernels":
            raise RuntimeError("CPU passes unavailable")
        parts = _composed._apart_from(op, _CPU, within=0)
        if parts is None or parts[1] != s.work_bytes:
            raise RuntimeError("kernel workspace changed")
    elif s.route != "passes" or 8 * handle.work != s.work_bytes:
        raise RuntimeError("pass workspace changed")
    return op, handle


def _apply(weights, s, held, x):
    op, handle = held if held is not None else _bind(weights, s)
    y = op(x)
    if (
        op._kept.get(("composed", _CPU), False) is not handle
        or op._kept.get(("choice", _CPU)) != {"selected": s.name, "decision": "forced"}
        or (handle is not None and op._kept["again"][3] is not handle)
    ):
        raise RuntimeError("scheduled normal changed during execution")
    return y


def _versions(weights):
    if any(w.is_inference() or tracked(w) for w in weights):
        raise ValueError("need fixed, versioned coefficient tensors")
    return tuple(w._version for w in weights)


@dataclass(frozen=True, eq=False)
class SenseSlabs:
    """A fixed callable normal. Replan after any coefficient edit."""

    chosen: Schedule
    candidates: tuple[Schedule, ...]
    refusals: tuple[str, ...]
    budget: int
    shape: tuple[int, ...]
    _weights: tuple = field(repr=False)
    _versions: tuple = field(repr=False)
    _held: tuple = field(repr=False)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def _fresh(self):
        if _versions(self._weights) != self._versions:
            raise ValueError("slab coefficients changed, replan")

    def __call__(self, x):
        """Apply A.H @ A to one contiguous complex64 CPU image."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("use a separate slab plan per concurrent caller")
        try:
            a, b = self.chosen.slabs
            if _context(max(a.stop, b.stop - b.start)) < self.chosen.peak_bytes:
                raise MemoryError("slab plan exceeds remaining budget")
            _check(x, torch.complex64, 3)
            if tuple(x.shape) != self.shape:
                raise ValueError("image shape differs from plan")
            self._fresh()
            y = torch.empty_like(x)
            for s, held in zip(self.chosen.slabs, self._held, strict=True):
                slab = slice(s.start, s.stop)
                y[slab] = _apply(self._weights, s, held, x[slab])
            self._fresh()
            return y
        finally:
            self._lock.release()


def plan_sense_slabs(
    base,
    modulation,
    mask,
    *,
    cut=None,
    route="auto",
    storage="auto",
    max_retained_bytes=None,
):
    """Plan a fixed 3D Cartesian SENSE normal in two independent CPU slabs.

    The complex64 maps are base[:,None]*modulation with base shaped
    (coils,H,W) and modulation (D,H,W). A float32 mask of shape (H,W)
    is essential. It commutes with the through-plane FFT, which cancels
    its inverse in the normal. Each slab may therefore use its own FFT.
    Floating-point results may differ from a full volume.

    cut gives the first slab's depth. Pin route to 'passes' or 'kernels'
    and storage to 'retain' or 'recompute', globally or as two entries.
    'auto' prefers fewer rebindings and then fewer separate kernel routes.
    The mr.memory budget includes the result, retained maps, and the largest
    local output with its reported work and regenerated maps. It excludes
    caller inputs, opaque library allocations and planning metadata.
    max_retained_bytes limits expanded map storage independently.

    Use one CPU thread with wisdom off. Coefficients must stay unchanged.
    No autograd, autocast, concurrent calls, or non-CPU memory settings.
    """
    _check(base, torch.complex64, 3)
    _check(modulation, torch.complex64, 3)
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        raise ValueError("a through-plane coupled mask is not supported")
    _check(mask, torch.float32, 2)
    if mask.shape != base.shape[1:] or mask.shape != modulation.shape[1:]:
        raise ValueError("mask, base and modulation must share the in-plane grid")
    depth = len(modulation)
    cut = (depth + 1) // 2 if cut is None else cut
    if not _integer(cut) or not 0 < cut < depth:
        raise ValueError("split into two nonempty slabs")
    if max_retained_bytes is not None and (
        not _integer(max_retained_bytes) or max_retained_bytes < 0
    ):
        raise ValueError("need a nonnegative retained map allowance")
    width = max(cut, depth - cut)
    budget = _context(width)
    routes = _pins(route, ("auto", "passes", "kernels"))
    stores = _pins(storage, ("auto", "retain", "recompute"))
    weights = base, modulation, mask
    versions = _versions(weights)
    plane = modulation[0].nbytes
    if budget < modulation.nbytes + width * plane * (len(base) + 1):
        raise MemoryError("budget cannot hold output and one slab with maps")
    if not torch.isfinite(torch.linalg.vector_norm(mask, ord=math.inf)):
        raise ValueError("nonfinite mask")
    refusals = []
    options = [
        _options(weights, part, r, s, refusals)
        for part, r, s in zip(
            (slice(0, cut), slice(cut, depth)), routes, stores, strict=True
        )
    ]
    if not all(options):
        raise ValueError("; ".join(refusals))
    candidates = []
    for pair in product(*options):
        candidate = _schedule(pair, modulation.nbytes, plane)
        if candidate.peak_bytes > budget or (
            max_retained_bytes is not None
            and candidate.retained_bytes > max_retained_bytes
        ):
            refusals.append(f"{candidate}: exceeds memory allowance")
        else:
            candidates.append(candidate)
    if not candidates:
        raise MemoryError("no slab schedule fits working and retained memory limits")
    chosen = min(candidates, key=_rank)
    held = tuple(_bind(weights, s) if s.retain else None for s in chosen.slabs)
    plan = SenseSlabs(
        chosen,
        tuple(candidates),
        tuple(refusals),
        budget,
        tuple(modulation.shape),
        weights,
        versions,
        held,
    )
    plan._fresh()
    return plan
