"""Plan whole or streaming execution of synchronous scalar stencils."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import torch

from . import _runtime, _stream
from ._autograd import tracked
from ._distributed import Part
from ._stencil import _bundle, stencil
from ._stencil_steps import _description, _integer, _window


@dataclass(frozen=True)
class Schedule:
    representation: str
    parts: int
    block: int
    evaluated_sites: int
    halo_bytes: int
    traffic_bytes: int
    tile_bytes: int
    peak_bytes: int
    score: float


def _separate(w, shifts):
    """Factor an exact Cartesian product of fixed real taps along two axes."""
    if len(shifts[0]) != 2 or w.ndim != 1 or w.is_complex() or tracked(w):
        return None
    if torch._C._are_functorch_transforms_active() or len(shifts) > 4096:
        return None
    a, b = (sorted(set(column)) for column in zip(*shifts, strict=True))
    if min(len(a), len(b)) < 2 or len(a) * len(b) != len(shifts):
        return None
    table = dict(zip(shifts, w.tolist(), strict=True))
    if len(table) != len(shifts) or not all(map(math.isfinite, table.values())):
        return None
    # Prefer powers of two to avoid introducing an odd denominator
    # (e.g. binomial filters whose largest tap is divisible by three).
    pivot = min(
        table,
        key=lambda p: (
            Fraction(table[p]).numerator.bit_count() if table[p] else math.inf,
            -abs(table[p]),
        ),
    )
    if not table[pivot]:
        return None
    i, j = pivot
    u = w.new_tensor([table[row, j] for row in a])
    v = w.new_tensor([table[i, col] / table[pivot] for col in b])
    if not torch.isfinite(v).all():
        return None
    # Require the represented factors themselves to multiply exactly.
    # A numerical rank cutoff could change both support and coefficients.
    for row, left in zip(a, u.tolist(), strict=True):
        for col, right in zip(b, v.tolist(), strict=True):
            if Fraction(left) * Fraction(right) != Fraction(table[row, col]):
                return None
    return ((u, tuple((row, 0) for row in a)), (v, tuple((0, col) for col in b)))


def _derivative(x, w):
    return torch.autograd.forward_ad._current_level >= 0 or (
        torch.is_grad_enabled() and (tracked(x) or tracked(w))
    )


def _fft(x, w, shifts, steps):
    # The gather x[p + d] is convolution by a delta at -d.
    index = tuple(
        torch.tensor([(-delta) % n for delta in column], device=x.device)
        for column, n in zip(zip(*shifts, strict=True), x.shape, strict=True)
    )
    kernel = w.new_zeros(x.shape).index_put(index, w, accumulate=True)
    response = torch.fft.fftn(kernel)
    for _ in range(steps):
        y = torch.fft.ifftn(torch.fft.fftn(x) * response)
        x = y if x.is_complex() else y.real.contiguous()
    return x


def _energy(y):
    # Avoid the singular derivative of abs at zero in a second pass.
    components = torch.view_as_real(y) if y.is_complex() else y
    return components.square().sum() / 2


@dataclass(frozen=True, eq=False)
class StencilPlan:
    """Immutable schedule. Call with a field of the planned shape and dtype."""

    chosen: Schedule
    candidates: tuple[Schedule, ...]
    refusals: tuple[str, ...]
    budget: int
    cache_bytes: int
    reach: tuple[tuple[int, int], ...]
    derivative: bool
    reduction: str
    steps: int
    offsets: tuple[tuple[int, ...], ...]
    boundary: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    weights: torch.Tensor = field(repr=False)
    _separated: tuple | None = field(repr=False)
    _version: int = field(repr=False)

    def __call__(self, x):
        """Apply the planned linear map or its half squared norm."""
        w = self.weights
        c = self.chosen
        if (
            x.shape != self.shape
            or x.dtype != self.dtype
            or x.device != w.device
            or x.layout != torch.strided
        ):
            raise ValueError("field layout, shape, dtype or device differs from plan")
        if w._version != self._version:
            raise ValueError("stencil weights changed, replan")
        if w.requires_grad and self._separated is not None:
            raise ValueError("separable taps must remain fixed")
        if not self.derivative and _derivative(x, w):
            raise ValueError("replan for derivatives")
        limit = _slab(x.device)
        if limit is not None and (len(x) + c.parts - 1) // c.parts > limit:
            raise ValueError("stencil plan exceeds memory slab, replan")
        if c.peak_bytes > _stream.budget(x.device):
            raise MemoryError("stencil plan exceeds remaining budget, replan")
        if c.representation == "fft":
            y = _fft(x, w, self.offsets, self.steps)
        else:
            periodic = tuple(b == "periodic" for b in self.boundary)
            clamp = tuple(b == "clamp" for b in self.boundary)
            if c.parts > 1:
                return self._tiles(x, periodic, clamp)
            y = x
            for _ in range(self.steps):
                for taps, shifts in self._separated or ((w, self.offsets),):
                    y = stencil(y, taps, shifts, periodic, clamp=clamp)
        return _energy(y) if self.reduction == "energy" else y

    def _tiles(self, x, periodic, clamp):
        c, w = self.chosen, self.weights
        n = len(x)
        left, right = self.reach[0]
        for start in range(0, self.steps, c.block):
            depth = min(c.block, self.steps - start)
            reduce = self.reduction == "energy" and start + depth == self.steps
            out = x.real.new_zeros(()) if reduce else x.new_empty(x.shape)
            for i in range(c.parts):
                owner = Part(i, c.parts).range(n)
                rows = _window(owner, n, left, right, periodic[0], depth, x.device)
                y = x.index_select(0, rows)
                for k in reversed(range(depth)):
                    taps = w.index_select(1, rows) if w.ndim > 1 else w
                    target = _window(owner, n, left, right, periodic[0], k, x.device)
                    take = (target - rows[0]).remainder(n)
                    y = stencil(
                        y, taps, self.offsets, periodic, clamp=clamp
                    ).index_select(0, take)
                    rows = target
                if reduce:
                    out = out + _energy(y)
                else:
                    out[owner] = y
            x = out
        return x


def _slab(device):
    settings = _stream._SETTINGS.get()
    given = settings.device
    if given is not None and torch.device(given).type != device.type:
        raise ValueError("memory settings are for another device than the field's")
    limit = settings.slab
    if limit is not None and (not _integer(limit) or limit < 1):
        raise ValueError("slab must be a positive row limit")
    return limit


def _cached(cache_bytes, device):
    """The bytes a tile may have to stay in a cache.  What a card's cache keeps of a
    tile between two launches is not known: tiles there are for memory alone."""
    if cache_bytes is not None:
        return cache_bytes
    return 1 << 20 if device.type == "cpu" else 0


def _work(n, parts, steps, block, reach, wrap):
    """Exact total, largest window and extra input rows for balanced tiles."""
    if parts == 1:
        return n * steps, n, 0
    left, right = reach
    full, tail = divmod(steps, block)
    total = n * steps
    largest = extra = 0

    # Sum min(k * radius, room) over k=1..depth by splitting where
    # the growing interval first reaches the actual grid boundary.
    def series(radius, room, depth):
        m = min(depth, room // radius)
        return radius * m * (m + 1) // 2 + (depth - m) * room

    for i in range(parts):
        owner = Part(i, parts).range(n)
        size = owner.stop - owner.start
        sides = (
            ((left + right, n - size),)
            if wrap
            else ((left, owner.start), (right, n - owner.stop))
        )
        for radius, room in sides:
            if not radius:
                continue
            total += full * series(radius, room, block) + series(radius, room, tail)
            edge = min(radius * block, room)
            extra += full * edge + min(radius * tail, room)
            size += edge
        largest = max(largest, size)
    return total, largest, extra


def _cost(x, w, steps, parts, block, reach, wrap, cache, ad, energy, route, factors):
    size = x.element_size()
    n = len(x)
    row = x.numel() // n
    grid = x.nbytes
    terms = len(w)
    taps = terms * w.element_size() if w.ndim > 1 else 0
    constants = 0 if taps else w.nbytes
    total, largest, extra = _work(n, parts, steps, block, reach, wrap)
    sites = total * row
    halo = extra * row * size
    tile = largest * row * (2 * size + taps) + constants
    # Charge copies even for a contiguous first input. A locked schedule
    # can also receive strided solver vectors or logical conjugate views.
    # A second launch cost more than the saved arithmetic in a two-pass
    # 5x5 filter at 65x97, much less at 256x256 (bench_stencil_plan.py).
    dispatch = 1 << 17
    if route == "fft":
        # Complex spectra, transform workspace allowance and index arrays.
        tile = 16 * grid + terms * x.ndim * 8 + constants
        traffic = (steps * 10 + 4) * grid + constants
        peak = tile
        score = (steps * 2 + 1) * (
            math.log2(max(x.numel(), 2)) * x.numel() * 3 + dispatch
        ) + terms
    else:
        passes = 2 if factors else 1
        if factors:
            terms = sum(len(t) for t, _ in factors)
            tile += grid
        traffic = sites * ((terms + passes) * size + taps) + steps * parts * constants
        # A CPU working set larger than cache streams through memory each
        # update. Score units are tap-equivalents, not a time prediction.
        score = sites * (terms + passes) + dispatch * passes * steps * parts
        if not x.is_contiguous() or x.is_conj() or x.is_neg():
            traffic += 2 * grid
            score += x.numel()
        if not w.is_contiguous() or w.is_conj() or w.is_neg():
            traffic += 2 * w.nbytes * steps
            score += w.numel() * steps
        if parts == 1:
            peak = tile + (grid if energy else 0)
        else:
            # One block output and, after the first, the preceding block.
            # Account for packed field/coefficients, gather/crop, both
            # index sets and the current generated stencil's output.
            blocks = (steps + block - 1) // block
            full = min(2, blocks - int(energy))
            peak = (
                full * grid + largest * (row * (5 * size + 2 * taps) + 64) + constants
            )
            traffic += 2 * (total * row * (size + taps) + halo + blocks * grid)
            score += (sites - x.numel() * steps) * terms
        if tile > cache:
            score += traffic / size
    if energy:
        traffic += grid
    if ad:
        # First-order tape and work allowance, including gather indices,
        # adjoint scatters and coefficient gradients.
        peak += 3 * grid + 2 * w.nbytes + total * (row * (4 * size + 2 * taps) + 48)
        if route == "fft":
            peak += steps * 8 * grid
    return Schedule(route, parts, block, sites, halo, traffic, tile, peak, score)


def plan_stencil_steps(
    field,
    weights,
    offsets,
    *,
    boundary,
    steps,
    order="jacobi",
    representation="auto",
    parts=None,
    block=None,
    cache_bytes=None,
    reduction="none",
):
    """Choose a scalar stencil schedule without running or compiling it.

    Call the result with a same-shaped field. For a finite stencil use
    reduction="none", or "energy" to return half the squared output norm.
    Automatic representation selection permits equivalent FP reassociations.
    Pin "direct" to keep the specified sum. Use parts and block to fix
    the balanced first-axis partition and time block. The plan reports
    per-step reach, legal schedules, fallback reasons and modeled bytes
    under mr.memory and mr.reserve, including first derivatives when live.
    """
    info = _description(
        field,
        weights,
        offsets,
        boundary,
        steps,
        1 if block is None else block,
        order,
        False,
    )
    shifts, edges = info[:2]
    if weights.is_inference():
        raise ValueError("stencil planning requires versioned weights")
    if not steps:
        raise ValueError("planning requires at least one update")
    if parts is not None and (not _integer(parts) or not 1 <= parts <= len(field)):
        raise ValueError("parts must be between 1 and the number of rows")
    if (
        cache_bytes is not None
        and (not _integer(cache_bytes) or cache_bytes < 1)
        or reduction not in ("none", "energy")
    ):
        raise ValueError("expected positive cache_bytes and reduction none or energy")
    if representation not in ("direct", "fft", "separable", "auto"):
        raise ValueError("unknown stencil representation")
    cache_bytes = _cached(cache_bytes, field.device)
    reach = tuple(
        (max(0, -min(col)), max(0, max(col))) for col in zip(*shifts, strict=True)
    )
    cap = _stream.budget(field.device)
    ad = _derivative(field, weights)
    n = len(field)
    limit = _slab(field.device)
    if limit is not None and parts and (n + parts - 1) // parts > limit:
        raise ValueError("pinned parts exceeds memory slab")
    minimum = 1 if limit is None else (n + limit - 1) // limit
    allowed = []
    refusals = []
    factors = None
    generated = _runtime.jit_enabled() or callable(_bundle.get())
    over_budget = False
    for route in ("direct", "separable", "fft"):
        if representation not in (route, "auto"):
            continue
        if route != "fft" and not generated:
            refusals.append(f"{route} requires a stencil bundle or JIT")
            continue
        if route != "direct" and (parts or minimum) > 1:
            refusals.append(f"{route} requires the whole grid")
            continue
        if route == "fft" and (
            weights.ndim != 1 or any(b != "periodic" for b in edges)
        ):
            refusals.append("fft needs periodic axes and shared weights")
            continue
        if route == "separable":
            factors = _separate(weights, shifts)
            if factors is None:
                refusals.append("separable needs an exact fixed real 2D product")
                continue
        blocks = [min(block or steps, steps)]
        if block is None and route == "direct":
            blocks = sorted({1, min(4, steps), min(steps, 8), steps})
        p = parts or minimum
        while True:
            for depth in blocks if p > 1 else blocks[:1]:
                candidate = _cost(
                    field,
                    weights,
                    steps,
                    p,
                    depth,
                    reach[0],
                    edges[0] == "periodic",
                    cache_bytes,
                    ad,
                    reduction == "energy",
                    route,
                    factors if route == "separable" else None,
                )
                if candidate.peak_bytes > cap:
                    over_budget = True
                    refusals.append(
                        f"{route} parts={p} block={depth} "
                        f"needs {candidate.peak_bytes} bytes"
                    )
                else:
                    allowed.append(candidate)
            if parts or p == n or route != "direct" or (allowed and p >= 64):
                break
            p = min(n, p * 2)
    if not allowed:
        error = MemoryError if over_budget else ValueError
        raise error("; ".join(refusals))
    chosen = min(allowed, key=lambda c: (c.score, c.peak_bytes))
    return StencilPlan(
        chosen,
        tuple(allowed),
        tuple(refusals),
        cap,
        cache_bytes,
        reach,
        ad,
        reduction,
        steps,
        shifts,
        edges,
        tuple(field.shape),
        field.dtype,
        weights,
        factors if chosen.representation == "separable" else None,
        weights._version,
    )
