"""Plan contiguous groups of different stencil stages over one grid."""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass, field

import torch

from . import _runtime, _stream
from ._distributed import Part
from ._stencil import _ELEMENT, _REAL, _bundle, _offset, _Spec, on_one, stencil
from ._stencil_operators import _Routes
from ._stencil_plan import (
    Schedule,
    _cached,
    _card,
    _derivative,
    _energy,
    _slab,
    _walk_schedule,
    _walks,
    launched,
)
from ._stencil_response import Pointwise, read
from ._stencil_steps import _integer, _window


@dataclass(frozen=True, eq=False)
class StencilStage:
    """One linear gather and optional scalar response.

    Each term has a full offset and optionally an (output, input, weight)
    route. Give channels=(inputs, outputs) for a leading channel axis.
    Weights have shape (slots,) or (slots, *spatial). response is a pure
    PyTorch scalar formula on the sum, preserving the field dtype.
    """

    weights: torch.Tensor
    offsets: tuple
    _: KW_ONLY
    boundary: tuple
    channels: tuple | None = None
    routes: tuple | None = None
    response: object = None

    def then(self, other: StencilStage) -> StencilStage:
        """Fuse two constant periodic gathers, retaining the final response.

        Multiplication and summation may round differently. The returned
        coefficients are a snapshot. Recompose after parameter updates and
        for each new training graph. Plan the result like any single stage.
        """
        if not isinstance(other, StencilStage):
            raise TypeError("expected another StencilStage")
        if self.response is not None:
            raise ValueError("cannot distribute a gather through a nonlinear response")
        if self.weights.ndim != 1 or other.weights.ndim != 1:
            raise ValueError("fusion needs spatially constant coefficients")
        rank = len(self.boundary)
        if (
            not rank
            or tuple(self.boundary) != ("periodic",) * rank
            or tuple(other.boundary) != tuple(self.boundary)
        ):
            raise ValueError("fusion requires identical periodic boundaries")
        scalar = self.channels is None
        if scalar != (other.channels is None):
            raise ValueError("use the same channel convention for both stages")
        dtype = torch.promote_types(self.weights.dtype, other.weights.dtype)
        if dtype not in _ELEMENT:
            raise ValueError("expected real or complex stencil weights")
        # No field or grid-dependent weights. Only the rank matters.
        grid = (1,) * rank
        a = _resolve(
            self, grid, 1 if scalar else self.channels[0], dtype, self.weights.device
        ).rule
        b = _resolve(other, grid, a.channels[1], dtype, self.weights.device).rule
        # Both maps index by output coordinate plus offset. Sum paths
        # arriving at the same route before allocating any field arrays.
        terms = {}
        for v, (out, middle, j) in zip(b.offsets, b.routes, strict=True):
            for u, (channel, source, i) in zip(a.offsets, a.routes, strict=True):
                if channel != middle:
                    continue
                shift = tuple(_offset(x + y) for x, y in zip(u, v, strict=True))
                key = (shift, out, source)
                product = self.weights[i] * other.weights[j]
                terms[key] = terms[key] + product if key in terms else product
        if not terms:
            raise ValueError("no connected routes")
        weights = torch.stack(tuple(terms.values()))
        if not bool(weights.isfinite().all()):
            raise ValueError("nonfinite fused stencil coefficients")
        return StencilStage(
            weights,
            tuple(shift for shift, _, _ in terms),
            boundary=a.boundary,
            channels=None if scalar else (a.channels[0], b.channels[1]),
            routes=(
                None
                if scalar
                else tuple((out, source, k) for k, (_, out, source) in enumerate(terms))
            ),
            response=other.response,
        )


@dataclass(frozen=True)
class _Stage:
    rule: _Routes
    response: Pointwise | None
    weight_shape: tuple
    weight_dtype: torch.dtype


def _resolve(s, grid, incoming, dtype, device):
    rank = len(grid)
    w = s.weights
    if (
        w.device != device
        or w.layout != torch.strided
        or w.dtype not in (dtype, _REAL.get(dtype, dtype))
        or not w.numel()
        or not w.ndim
        or w.shape[1:] not in ((), grid)
    ):
        raise ValueError("use weights per slot or per slot and site beside the field")
    shifts = tuple(tuple(_offset(i) for i in v) for v in s.offsets)
    edges = tuple(s.boundary)
    if not shifts or any(len(d) != rank for d in shifts):
        raise ValueError("choose a nonempty full-rank set of offsets")
    if len(edges) != rank or any(t not in ("zero", "periodic", "clamp") for t in edges):
        raise ValueError("choose a boundary per spatial axis")
    if s.channels is None:
        if s.routes is not None or len(w) != len(shifts):
            raise ValueError("scalar stages use one weight per tap")
        channels = (1, 1)
        routes = tuple((0, 0, t) for t in range(len(shifts)))
    else:
        channels = tuple(_offset(i) for i in s.channels)
        if len(channels) != 2 or min(channels) < 1 or s.routes is None:
            raise ValueError("declare positive input and output channels and routes")
        routes = tuple(tuple(_offset(i) for i in r) for r in s.routes)
        bounds = channels[1], channels[0], len(w)
        if len(routes) != len(shifts) or any(
            len(r) != 3 or any(not 0 <= i < n for i, n in zip(r, bounds, strict=True))
            for r in routes
        ):
            raise ValueError("invalid channel or coefficient route")
    if channels[0] != incoming:
        raise ValueError("incompatible adjacent channel counts")
    point = None if s.response is None else read(s.response, dtype)
    return _Stage(
        _Routes(channels, shifts, routes, edges, (1,) * rank),
        point,
        tuple(w.shape),
        w.dtype,
    )


def _spec(s, grid, dtype, kind):
    """The stage as a form of its own, channels in front."""
    a, b = s.rule.channels
    return _Spec(
        (a, *grid),
        dtype,
        s.weight_shape,
        s.weight_dtype,
        s.rule.offsets,
        tuple(mode == "periodic" for mode in s.rule.boundary),
        tuple(mode == "clamp" for mode in s.rule.boundary),
        (b, *grid),
        s.rule.routes,
        (),
        (),
        s.response,
        kind=kind,
    )


def _groups(stages, block):
    """Propagate the remaining reach backwards from each output tile."""
    for start in range(0, len(stages), block):
        part = stages[start : start + block]
        left = right = 0
        reach = [(left, right)]
        for s in reversed(part):
            before, after = s.rule.reach[0]
            left += before
            right += after
            reach.append((left, right))
        yield start, part, tuple(reversed(reach))


def _width(owner, n, reach, wrap):
    left, right = reach
    if wrap:
        return min(n, owner.stop - owner.start + left + right)
    return min(n, owner.stop + right) - max(0, owner.start - left)


def _cost(stages, grid, size, parts, block, cache, ad, energy, card, specs):
    n = grid[0]
    row = math.prod(grid[1:])
    peak = tile = traffic = work = halo = tape = score = seconds = 0
    for start, part, reach in _groups(stages, block):
        wrap = part[0].rule.boundary[0] == "periodic"
        if parts > 1 and any((s.rule.boundary[0] == "periodic") != wrap for s in part):
            return None
        first = part[0].rule.channels[0]
        last = part[-1].rule.channels[1]
        reduced = energy and start + len(part) == len(stages)
        live = n * row * size * ((first if start else 0) + (0 if reduced else last))
        # Spanning a group boundary writes the producer's global grid and
        # then rereads it. Local windows do not require this round trip.
        if start:
            score += 2 * n * row * first
        for i in range(parts):
            owner = Part(i, parts).range(n)
            rows = _width(owner, n, reach[0], wrap)
            halo += (rows - (owner.stop - owner.start)) * row * size * first
            if parts > 1:
                traffic += 2 * rows * row * size * first
            for k, s in enumerate(part):
                a, b = s.rule.channels
                keep = _width(owner, n, reach[k + 1], wrap)
                sites = rows * row
                work += sites * b
                coeff = s.weight_shape[0] * s.weight_dtype.itemsize
                if len(s.weight_shape) > 1:
                    coeff *= sites
                working = sites * (a + b) * size + coeff
                tile = max(tile, working)
                readwrite = sites * (len(s.rule.routes) + b) * size + coeff
                # A cropped derivative must not evaluate the response at
                # undefined outer sites. Price a second, valid-only call.
                split = ad and s.response is not None and keep != rows
                if card is not None:
                    seconds += card.alone(specs[start + k], sites, 1 + split)
                if parts > 1:
                    readwrite += 2 * keep * row * size * b + 2 * coeff
                if split:
                    readwrite += 2 * keep * row * size * b
                traffic += readwrite
                ops = 0 if s.response is None else len(s.response.ops)
                score += sites * (len(s.rule.routes) + b * (1 + ops)) + (1 + split) * (
                    1 << 17
                )
                if s.response is not None:
                    # Proxy for spill pressure, not an ISA register count.
                    score += 2 * sites * b * max(0, s.response.live_scalars - 16)
                if working > cache:
                    score += readwrite // size
                if parts == 1:
                    peak = max(peak, working + int(reduced) * b * sites * size)
                else:
                    peak = max(peak, live + 3 * working + 64 * rows)
                tape += 4 * working + rows * 48
                rows = keep
    return Schedule(
        "direct",
        parts,
        block,
        work,
        halo,
        traffic,
        tile,
        peak + (tape if ad else 0),
        (
            score
            if card is None
            else seconds + (parts > 1) * traffic / card.machine.memory
        ),
    )


@dataclass(frozen=True, eq=False)
class StagePlan:
    """Dry-run result. Call with the field, optionally replacing the weights."""

    chosen: Schedule
    candidates: tuple
    refusals: tuple
    reach: tuple
    budget: int
    derivative: bool
    reduction: str
    stages: tuple[_Stage, ...]
    weights: tuple = field(repr=False)
    shape: tuple
    dtype: torch.dtype
    scalar_in: bool
    scalar_out: bool

    def __call__(self, x, *, weights=None):
        own = weights is None
        weights = self.weights if own else tuple(weights)
        if (
            x.device != self.weights[0].device
            or x.layout != torch.strided
            or x.shape != self.shape
            or x.dtype != self.dtype
        ):
            raise ValueError("field must match the stage plan")
        if len(weights) != len(self.stages) or any(
            w.device != x.device
            or w.layout != torch.strided
            or w.shape != s.weight_shape
            or w.dtype != s.weight_dtype
            for w, s in zip(weights, self.stages, strict=True)
        ):
            raise ValueError("weights must match the stage plan")
        if not self.derivative and any(_derivative(x, w) for w in weights):
            raise ValueError("replan for derivatives")
        c = self.chosen
        x = x.unsqueeze(0) if self.scalar_in else x
        n = x.shape[1]
        limit = _slab(x.device)
        if limit is not None and (n + c.parts - 1) // c.parts > limit:
            raise ValueError("stage plan exceeds memory slab")
        if c.peak_bytes > _stream.budget(x.device):
            raise MemoryError("stage plan exceeds remaining budget")
        grid, kind = tuple(x.shape[1:]), x.device.type

        def steps():
            return [_spec(s, grid, x.dtype, kind) for s in self.stages], weights

        # Weights given with the call are not the plan's to keep.
        y = launched(self, x, weights, steps) if own and c.parts == 1 else None
        if y is not None:
            x = y
            if self.reduction == "energy":
                return _energy(x)
        elif c.representation == "walk":
            x = _walks(x, *steps(), c)
            if self.reduction == "energy":
                return _energy(x)
        elif c.parts == 1:
            for s, w in zip(self.stages, weights, strict=True):
                x = s.rule.apply(x, w, tuple(x.shape[1:]), response=s.response)
            if self.reduction == "energy":
                return _energy(x)
        else:
            x = self._stream(x, weights, n)
        return x[0] if self.scalar_out and self.reduction == "none" else x

    def _stream(self, x, weights, n):
        c = self.chosen
        for start, part, reach in _groups(self.stages, c.block):
            wrap = part[0].rule.boundary[0] == "periodic"
            reduced = self.reduction == "energy" and start + len(part) == len(
                self.stages
            )
            out = (
                x.real.new_zeros(())
                if reduced
                else x.new_empty(part[-1].rule.channels[1], *x.shape[1:])
            )
            for i in range(c.parts):
                owner = Part(i, c.parts).range(n)
                rows = _window(owner, n, *reach[0], wrap, 1, x.device)
                z = x.index_select(1, rows)
                for k, s in enumerate(part):
                    w = weights[start + k]
                    if w.ndim > 1:
                        w = w.index_select(1, rows)
                    target = _window(owner, n, *reach[k + 1], wrap, 1, x.device)
                    take = (target - rows[0]).remainder(n)
                    split = (
                        self.derivative
                        and s.response is not None
                        and len(rows) != len(target)
                    )
                    z = s.rule.apply(
                        z, w, tuple(z.shape[1:]), response=None if split else s.response
                    ).index_select(1, take)
                    if split:
                        z = stencil(
                            z,
                            z.real.new_ones(1),
                            [(0,) * z.ndim],
                            (False,) * z.ndim,
                            response=s.response,
                        )
                    rows = target
                if reduced:
                    out = out + _energy(z)
                else:
                    out[:, owner] = z
            x = out
        return x


def plan_stencil_stages(
    field,
    stages,
    *,
    parts=None,
    block=None,
    cache_bytes=None,
    reduction="none",
    derivatives=False,
    tile=None,
):
    """Plan a chain of different scalar and channel stencils on the same grid.

    Supply StencilStage entries in execution order. parts pins the number
    of first-axis tiles and block pins consecutive stages per tile. The
    plan respects mr.memory and mr.reserve. Set derivatives=True to plan
    for future JVPs even with fixed example inputs. Set reduction="energy"
    for half the squared norm. Pointwise responses use smooth scalar
    arithmetic and support first and second derivatives. On a card the
    stages of a block can share one launch that keeps the halos between them
    in shared memory. tile asks for that, and says what a block of threads
    owns along each axis. A processor runs the same stages in turn.
    """
    if not isinstance(derivatives, bool):
        raise ValueError("derivatives must be a boolean")
    stages = tuple(stages)
    if not stages or not all(isinstance(s, StencilStage) for s in stages):
        raise ValueError("expected one or more StencilStage objects")
    if (
        not on_one(field)
        or field.dtype not in _ELEMENT
        or not field.numel()
        or field.ndim <= int(stages[0].channels is not None)
    ):
        raise ValueError("need a nonempty real or complex field")
    scalar = stages[0].channels is None
    grid = tuple(field.shape) if scalar else tuple(field.shape[1:])
    n = grid[0]
    for v in (parts, block, cache_bytes):
        if v is not None and (not _integer(v) or v < 1):
            raise ValueError("expected positive integer schedule settings")
    if (parts and parts > n) or reduction not in ("none", "energy"):
        raise ValueError("invalid partition, cache size or reduction")
    if not _runtime.jit_enabled() and not callable(_bundle.get()):
        raise ValueError("stage execution requires a stencil bundle or JIT")
    cache_bytes = _cached(cache_bytes, field.device)
    limit = _slab(field.device)
    minimum = 1 if limit is None else (n + limit - 1) // limit
    if parts and parts < minimum:
        raise ValueError("parts exceeds memory slab")
    incoming = 1 if scalar else field.shape[0]
    resolved = []
    for s in stages:
        r = _resolve(s, grid, incoming, field.dtype, field.device)
        resolved.append(r)
        incoming = r.rule.channels[1]
    weights = tuple(s.weights for s in stages)
    ad = derivatives or any(_derivative(field, w) for w in weights)
    budget = _stream.budget(field.device)
    specs = [_spec(s, grid, field.dtype, field.device.type) for s in resolved]
    card = _card(field.device)
    choices = []
    refusals = []
    over = False
    count = len(stages)
    blocks = [min(block, count)] if block else sorted({1, min(4, count), count})
    p = parts or minimum
    if tile is not None:
        tile = tuple(tile)
        if len(tile) != len(grid) or not all(_integer(t) and t > 0 for t in tile):
            raise ValueError("tile has a positive extent for each axis")
        if p > 1:
            raise ValueError("stages of one launch need the whole grid")
    if p == 1 and (tile is not None or card is not None):
        curved = ad and any(s.response is not None for s in resolved)
        if curved or any(_derivative(w, w) for w in weights):
            refusals.append("one launch keeps nothing for these derivatives")
        else:
            across = max(
                math.prod(shape) for s in specs for shape in (s.shape, s.output_shape)
            )
            for depth in [min(block, count)] if block else range(2, count + 1):
                c = _walk_schedule(
                    specs,
                    depth,
                    tile or (),
                    field.device,
                    across * field.element_size(),
                )
                if isinstance(c, str):
                    refusals.append(f"tile block={depth}: {c}")
                elif c.peak_bytes > budget:
                    over = True
                    refusals.append(f"tile block={depth} needs {c.peak_bytes} bytes")
                else:
                    choices.append(c)
    while tile is None:
        for depth in blocks if p > 1 else blocks[:1]:
            c = _cost(
                resolved,
                grid,
                field.element_size(),
                p,
                depth,
                cache_bytes,
                ad,
                reduction == "energy",
                card,
                specs,
            )
            if c is None:
                refusals.append(
                    f"parts={p} block={depth} mixes wrapped and clipped tiles"
                )
            elif c.peak_bytes > budget:
                over = True
                refusals.append(f"parts={p} block={depth} needs {c.peak_bytes} bytes")
            else:
                choices.append(c)
        if parts or p == n or (choices and p >= 64):
            break
        p = min(n, p * 2)
    if not choices:
        error = MemoryError if over else ValueError
        raise error("; ".join(refusals))
    chosen = min(choices, key=lambda c: (c.score, c.peak_bytes))
    reach = tuple(
        tuple(map(sum, zip(*axis, strict=True)))
        for axis in zip(*(s.rule.reach for s in resolved), strict=True)
    )
    return StagePlan(
        chosen,
        tuple(choices),
        tuple(refusals),
        reach,
        budget,
        ad,
        reduction,
        tuple(resolved),
        weights,
        tuple(field.shape),
        field.dtype,
        scalar,
        stages[-1].channels is None,
    )
