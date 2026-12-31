"""Plan coefficient storage on the flat product shared by MLIR and CPU passes."""

import heapq
import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Context, Decimal, localcontext
from sys import float_info

import torch

from . import _composed, _runtime
from ._autograd import live, tracked
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    RealPart,
    Sampling,
    _Adjoint,
    _Compose,
    _once,
    as_given,
    form,
    refilled,
)


@dataclass(frozen=True)
class WeightPrecision:
    factors: tuple[int, ...]
    logical: torch.dtype
    storage: torch.dtype
    pairs: bool
    retained_bytes: int
    rounding_norm: float
    reason: str


@dataclass(frozen=True, eq=False)
class PrecisionPlan:
    operator: _composed.Composed
    weights: tuple[WeightPrecision, ...]
    error_bound: float
    retained_bytes: int
    workspace_bytes: int
    refusals: tuple[str, ...]
    arithmetic: torch.dtype = torch.float32
    accumulation: torch.dtype = torch.float32
    expected_uses: int | None = None

    @property
    def estimated_coefficient_traffic(self) -> int | None:
        """Estimated setup plus repeated coefficient reads, in bytes."""
        if self.expected_uses is None:
            return None
        return sum(
            _traffic(
                w.retained_bytes,
                w.storage == torch.bfloat16,
                len(w.factors) * self.expected_uses,
            )
            for w in self.weights
        )

    def mlir(self):
        """AOT form and arguments. Expansions and FFT phases stay deferred."""
        return form(self.operator.op, defer_phases=True)


def _diagonal(f):
    i = torch.arange(f.ishape[f.axis], device="cpu")
    return i + i * (i + 1) // 2


def _norm(f, w):
    if type(f) is Mix:
        # A direct sum of matrices up to permutations. Repeated samples
        # and leading batches do not increase the largest block norm.
        if not f.packed:
            return float(torch.linalg.vector_norm(w, dim=(0, 1)).max())
        # Off-diagonal entries occur twice. Count in packed order without
        # expanding either a square matrix or the broadcast dimensions.
        squares = w.abs().square()
        squares[_diagonal(f)] *= 0.5
        return float((2 * squares.sum(dim=0).max()).sqrt())
    # Each input column has disjoint support, also for broadcast weights.
    lead = len(f.oshape) - len(f.ishape)
    if lead:
        # Accumulate squared components in FP64, then take one square
        # root. The input is at most FP32, so its squares fit in FP64.
        # Broadcasts along the image axes just repeat identical columns.
        squares = w.real.square()
        if w.is_complex():
            squares.addcmul_(w.imag, w.imag)
        columns = _once(squares.expand(f.oshape), lead)
        return math.sqrt(float(columns.sum(dim=tuple(range(lead))).amax()))
    return float(w.abs().amax())


@dataclass
class _Group:
    factor: LinearOperator
    w: torch.Tensor
    positions: list[int]
    norm: float
    delta: float
    fixed: str
    compact: LinearOperator | None = None
    full: LinearOperator | None = None

    def make(self, narrow):
        cached = self.compact if narrow else self.full
        if cached is not None:
            return cached
        f = self.factor
        # The selected operator owns its storage, even at full precision.
        w = self.w if narrow else self.w.clone(memory_format=torch.contiguous_format)
        storage = torch.bfloat16 if narrow else None
        if type(f) is Mix:
            op = Mix(w, f.ishape, axis=f.axis, storage=storage, packed=f.packed)
        else:
            if f._asked:
                storage = torch.complex64
            op = type(f)(w, f.ishape, storage=storage)
        if not narrow:
            self.full = op
        return op

    def report(self, narrow, reason):
        if narrow:
            why = "rounded" if self.delta else "exact conversion"
        else:
            why = self.fixed or reason
        return WeightPrecision(
            tuple(self.positions),
            self.w.dtype,
            torch.bfloat16 if narrow else self.w.dtype,
            narrow and self.w.is_complex(),
            self.w.nbytes // (2 if narrow else 1),
            self.delta if narrow else 0.0,
            why,
        )


def _map_norms(w, stored):
    # A tile contains whole columns. Keep at most 16K complex coefficients
    # (256 KiB as doubles), or one column if larger, in the FP64 scratch.
    coils = w.shape[0]
    width = max(1, 16384 // coils)
    source = torch.view_as_real(w.resolve_conj().resolve_neg()).view(coils, -1, 2)
    if stored is not None:
        stored = stored.view_as(source)

    def peak(tile):
        re, im = tile.square().sum(0).unbind(-1)
        return float((re + im).amax())

    power = error = 0.0
    for start in range(0, source.shape[1], width):
        span = slice(start, start + width)
        tile = source[:, span].double()
        value = peak(tile)
        # Python max can silently skip a NaN in a later tile.
        if not math.isfinite(value):
            return value, 0.0
        power = max(power, value)
        if stored is not None:
            tile.sub_(stored[:, span].double())
            delta = peak(tile)
            if not math.isfinite(delta):
                error = math.inf
            else:
                error = max(error, delta)
    return math.sqrt(power), math.sqrt(error)


def _measure(f, w, stored):
    if (
        type(f) is Coils
        and w.is_complex()
        and w.shape == f.oshape
        and w.is_contiguous()
        and len(f.oshape) == len(f.ishape) + 1
    ):
        return _map_norms(w, stored)
    exact = w.cdouble() if w.is_complex() else w.double()
    norm = _norm(f, exact)
    if stored is None:
        return norm, 0.0
    # Reuse the private FP64 scratch for the perturbation.
    parts = torch.view_as_real(exact) if w.is_complex() else exact
    parts.sub_(stored)
    return norm, _norm(f, exact)


def _group(f, w, i):
    if (
        w.device.type != "cpu"
        or w.dtype not in (torch.float32, torch.complex64)
        or tracked(w)
    ):
        raise ValueError("need finite fixed FP32 or complex64 CPU weights")
    if type(f) is Mix and f.packed and w.is_complex() and w[_diagonal(f)].imag.any():
        raise ValueError("packed Hermitian matrices need a real diagonal")
    fixed = ""
    if type(f) is Mix and w.is_complex():
        fixed = "no complex BF16 matrix reader"
    elif getattr(f, "_asked", False):
        fixed = "explicit full precision"
    return _Group(f, w, [i], 0.0, 0.0, fixed)


def _prepare(group, narrow):
    f, w = group.factor, group.w
    stored = None
    if narrow:
        # Measure the actual candidate and reuse it during binding.
        group.compact = group.make(True)
        stored = as_given(group.compact)
        if type(f) is not Mix:
            stored = _once(stored)
    group.norm, group.delta = _measure(f, w, stored)
    if not math.isfinite(group.norm):
        raise ValueError("need finite fixed FP32 or complex64 CPU weights")
    if not math.isfinite(group.delta):
        group.fixed = "BF16 overflow"
        group.compact = None


def _traffic(size, narrow, reads):
    # In units of retained bytes, the full snapshot reads and writes once.
    # BF16 conversion reads two and writes one, then the perturbation scan
    # reads one BF16 copy and reads/writes/reads its FP64
    # scratch (four times the BF16 payload). Original norm work is common.
    return size * ((16 if narrow else 2) + reads)


def _premium(group, uses):
    # Extra cost of narrowing, negative for a saving. With no horizon the
    # objective remains just the retained payload.
    size = group.w.nbytes
    if uses is None:
        return -(size // 2)
    reads = len(group.positions) * uses
    return _traffic(size // 2, True, reads) - _traffic(size, False, reads)


def _collect(op, uses):
    groups, keys, factors, ffts = [], {}, [], {}
    for i, factor in enumerate(op._factors()):
        adjoint = type(factor) is _Adjoint
        f = factor.op if adjoint else factor
        if type(f) is FFT:
            key = (f.ishape, f.axes, f.centered)
            if key not in ffts:
                ffts[key] = FFT(f.ishape, f.axes, centered=f.centered)
            copy = ffts[key]
        elif type(f) is RealPart and f.scale is None:
            copy = RealPart(f.ishape, f.count)
        elif type(f) is Pad and not f.wraps:
            copy = Pad(f.ishape, f.oshape, corner=f.corner)
        else:
            if type(f) is Mix:
                if f.places is not None or f.runs or f.mirrored:
                    raise ValueError("need a direct matrix without mirror hints")
            elif (
                type(f) not in (Multiply, Diagonal, Coils, Sampling)
                or f.pairs
                or f._each
                or f._rounded
            ):
                raise ValueError(f"unsupported precision factor {type(f).__name__}")
            if refilled(f) or getattr(f, "times", None) is not None:
                raise ValueError("need fixed weights")
            w = as_given(f)
            if type(f) is Mix:
                # Mix aligns samples on the right. Drop repeated leading
                # sample axes. Interior broadcasts need dense MLIR arguments
                # so own and charge all their entries in the selected plan.
                first = 1 if f.packed else 2
                while w.ndim > first and w.stride(first) == 0:
                    w = w.select(first, 0)
            else:
                # Leading axes determine the output shape even when the
                # same coefficient is repeated across several outputs.
                w = _once(w, len(f.oshape) - len(f.ishape))
            if w.device.type != "cpu":
                raise ValueError("need CPU weights")
            key = (
                type(f),
                f.ishape,
                getattr(f, "axis", None),
                getattr(f, "packed", False),
                getattr(f, "_asked", False),
                w.data_ptr(),
                w.shape,
                w.stride(),
                w.dtype,
            )
            if key not in keys:
                keys[key] = len(groups)
                groups.append(_group(f, w, i))
            else:
                groups[keys[key]].positions.append(i)
            copy = keys[key]
        factors.append((copy, adjoint))
    for group in groups:
        _prepare(group, not group.fixed and _premium(group, uses) < 0)
    return groups, factors


def _bound_wide(groups, flags):
    # Only for a rare range failure: keep the positive recurrence in a
    # wider exponent range, rounding upward and never silently returning 0.
    with localcontext(Context(prec=40, rounding=ROUND_CEILING)):
        scale, error = Decimal(1), Decimal(0)
        for i, g in enumerate(groups):
            norm = Decimal.from_float(g.norm)
            delta = (
                Decimal.from_float(g.delta)
                if i < len(flags) and flags[i]
                else Decimal(0)
            )
            for _ in g.positions:
                error = (norm + delta) * error + delta * scale
                scale *= norm
        found = float(error)
        if not math.isfinite(float(scale)) or not math.isfinite(found):
            raise ValueError("operator bound overflow")
        if Decimal.from_float(found) < error:
            found = math.nextafter(found, math.inf)
        if not math.isfinite(found):
            raise ValueError("operator bound overflow")
        return found


def _bound(groups, flags):
    # ||Q B - A C|| <= (||A|| + delta) ||B-C|| + delta ||C||.
    # Grouping equal factors is valid for this scalar majorant only.
    scale, error = 1.0, 0.0
    for i, g in enumerate(groups):
        delta = g.delta if i < len(flags) and flags[i] else 0.0
        for _ in g.positions:
            new_error = (g.norm + delta) * error + delta * scale
            new_scale = scale * g.norm
            if not math.isfinite(new_scale) or not math.isfinite(new_error):
                raise ValueError("operator bound overflow")
            # A later factor can amplify a positive intermediate that
            # underflows. Re-evaluate the entire bound rather than losing it.
            if (new_scale < float_info.min and scale > 0 and g.norm > 0) or (
                new_error < float_info.min
                and ((error > 0 and g.norm + delta > 0) or (delta > 0 and scale > 0))
            ):
                return _bound_wide(groups, flags)
            scale, error = new_scale, new_error
    return error


def _choices(groups, limit, cap, uses):
    # Rank by extra cost above the cheapest assignment, then rounding
    # error. Unassigned factors add no penalty or error. Storage has its
    # own optimistic bound, independent of the cost ordering.
    # The optimistic base is fixed for this search. A deferred conversion
    # may discover BF16 overflow and set g.fixed after other states are
    # queued. Those states must still pay the original full-size increment.
    full_extra = tuple(0 if g.fixed else g.w.nbytes // 2 for g in groups)
    smallest = sum(
        g.w.nbytes - extra for g, extra in zip(groups, full_extra, strict=True)
    )
    if smallest > cap:
        return
    pending = [(0, 0.0, (), smallest, False)]
    while pending:
        cost, error, flags, size, deferred = heapq.heappop(pending)
        if deferred:
            # A more expensive BF16 choice can still be necessary to fit
            # memory or bind a kernel. Pay for it only when reached.
            g = groups[len(flags) - 1]
            if g.compact is None and not g.fixed:
                _prepare(g, True)
            if g.fixed or (not limit and g.delta):
                continue
            error = _bound(groups, flags)
            if error <= limit:
                heapq.heappush(pending, (cost, error, flags, size, False))
            continue
        if len(flags) == len(groups):
            yield flags, error
            continue
        g = groups[len(flags)]
        premium = _premium(g, uses) if not g.fixed else 0
        full = size + full_extra[len(flags)]
        if full <= cap:
            heapq.heappush(
                pending, (cost + max(0, -premium), error, flags + (False,), full, False)
            )
        if not g.fixed and (limit > 0 or g.delta == 0):
            narrow = flags + (True,)
            deferred = g.compact is None
            bound = error if deferred else _bound(groups, narrow)
            if bound <= limit:
                heapq.heappush(
                    pending, (cost + max(0, premium), bound, narrow, size, deferred)
                )


def _build(groups, factors, flags):
    copies = [g.make(flag) for g, flag in zip(groups, flags, strict=True)]
    made = []
    for index, adjoint in factors:
        op = copies[index] if isinstance(index, int) else index
        made.append(op.H if adjoint else op)
    product = made[0] if len(made) == 1 else _Compose(made, simple=True)
    # MLIR can require dense arguments for broadcasts. Keep these lazy
    # even for small masks, so exporting the form cannot grow a CPU plan.
    for factor in product._factors():
        f = factor.op if type(factor) is _Adjoint else factor
        if spread := f.__dict__.get("_spread"):
            spread.brief = True
    return _composed.composed(product, torch.device("cpu"))


def plan_precision(
    op: LinearOperator,
    *,
    max_error: float = 0.0,
    max_bytes: int | None = None,
    expected_uses: int | None = None,
) -> PrecisionPlan:
    """Choose storage jointly for a fixed CPU product and bind generated passes.

    max_error is an absolute induced L2 bound on coefficient rounding
    (per unit input norm), evaluated numerically. It excludes execution
    roundoff. Zero permits only exact conversions. max_bytes covers the
    selected weights plus reported pass workspace, excluding I/O and setup.
    By default minimize retained coefficient bytes. A positive integer
    expected_uses minimizes estimated setup and coefficient read traffic
    over that many applications, with the same error and memory limits.
    This is a traffic heuristic, with no wall-time guarantee.
    Use the returned operator on complex64 CPU data. Re-plan after edits.
    """
    plans, *_ = next(_stage_candidates((op,), max_error, max_bytes, expected_uses))
    return plans[0]


def _stage(op, uses):
    if not isinstance(op, LinearOperator):
        raise TypeError("expected a LinearOperator")
    op._renew()
    if (
        live(op)
        or torch._C._are_functorch_transforms_active()
        or not math.prod(op.ishape)
        or not math.prod(op.oshape)
    ):
        raise ValueError("need a fixed nonempty operator")
    return _collect(op, uses)


def _retained(*passes):
    # Odd centered transforms also hold phase tables. Count each
    # backing allocation once, including views reused by adjoints.
    allocations = {
        w.untyped_storage().data_ptr(): w.untyped_storage().nbytes()
        for result in passes
        for w in _composed._arrays(result._held, "cpu")
    }
    return sum(allocations.values())


class _NoKernel(RuntimeError):
    """No qualifying storage assignment could bind all required passes."""


def _stage_candidates(ops, max_error, max_bytes, expected_uses, *, prepared=None):
    """Rank stage snapshots jointly by cost and product perturbation.

    Stage boundaries may change representation, so callers must justify
    the local norm estimates and any intervening operations. Each stage
    owns its coefficients. Repeated factors within one stage still share.
    """
    if (
        type(max_error) not in (int, float)
        or not math.isfinite(max_error)
        or max_error < 0
    ):
        raise ValueError("need finite nonnegative max_error")
    if max_bytes is not None and (
        not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 0
    ):
        raise ValueError("need nonnegative integer max_bytes")
    if expected_uses is not None and (
        not isinstance(expected_uses, int)
        or isinstance(expected_uses, bool)
        or expected_uses <= 0
    ):
        raise ValueError("need positive integer expected_uses")
    # A single solve can search twice over the same private snapshot.
    # Preserve its FFT tables, measured bounds and coefficient copies.
    stages = (
        prepared if prepared is not None else [_stage(op, expected_uses) for op in ops]
    )
    groups = [g for stage, _ in stages for g in stage]
    if _runtime.cpu_lines() is None:
        raise RuntimeError("generated CPU passes require the lines library")
    cap = math.inf if max_bytes is None else max_bytes
    reasons = []
    over = False
    found = False
    for flags, error in _choices(groups, max_error, cap, expected_uses):
        results = []
        start = 0
        size = work = 0
        for stage, factors in stages:
            end = start + len(stage)
            selection = flags[start:end]
            result = _build(stage, factors, selection)
            if isinstance(result, str) or result.called is None:
                reasons.append(
                    result if isinstance(result, str) else "no native CPU call"
                )
                break
            retained = _retained(result)
            size += retained
            work = max(work, 8 * result.work)
            local = error if len(stages) == 1 else _bound(stage, selection)
            results.append((result, retained, local, start, end))
            start = end
        if len(results) != len(stages):
            continue
        if size + work > cap:
            over = True
            reasons.append(f"needs {size + work} bytes with workspace")
            continue
        report = []
        for i, g in enumerate(groups):
            reason = (
                "smaller format unavailable within workspace or backend constraints"
            )
            if not flags[i] and not g.fixed and _premium(g, expected_uses) >= 0:
                reason = f"full storage favored at expected_uses={expected_uses}"
            elif not flags[i] and not g.fixed:
                alt = flags[:i] + (True,) + flags[i + 1 :]
                bound = _bound(groups, alt)
                if not max_error and g.delta:
                    reason = "exact storage required"
                elif bound > max_error:
                    reason = (
                        f"joint rounding bound {bound:g} exceeds limit {max_error:g}"
                    )
            report.append(g.report(flags[i], reason))
        plans = tuple(
            PrecisionPlan(
                result,
                tuple(report[start:end]),
                local,
                retained,
                8 * result.work,
                tuple(reasons),
                expected_uses=expected_uses,
            )
            for result, retained, local, start, end in results
        )
        found = True
        yield plans, error, groups, flags
    if found:
        return
    if over or not reasons:
        raise MemoryError(
            "no qualifying precision fits the storage and workspace budget"
        )
    raise _NoKernel(f"generated CPU product unavailable: {reasons[0]}")
