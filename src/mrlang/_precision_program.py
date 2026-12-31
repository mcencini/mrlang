"""Cost a bounded set of CPU storage and scheduling choices on the actual product."""

import math
import statistics
import time
from dataclasses import asdict, dataclass

import torch

from . import _operator_precision as product
from . import _runtime
from ._linop import Mix
from ._tiled_mix import plan_tiled_mix


@dataclass(frozen=True)
class Conversion:
    """One shared operand in the flat product, before generated pass binding."""

    factors: tuple[int, ...]
    logical: str
    storage: str
    layout: str
    coefficient_bytes: int
    scaling: str | None = None
    scale_bytes: int = 0
    arithmetic: str = "fp32"
    accumulator: str = "fp32"

    def describe(self):
        fmt = self.storage
        integer = fmt == "int8"
        limit = (
            127
            if integer
            else torch.finfo(
                {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
                    fmt
                ]
            ).max
        )
        return dict(
            **asdict(self),
            max_finite_lane=limit,
            overflow=(
                "clamp symmetric codes, reject invalid scale"
                if integer
                else "reject nonfinite"
            ),
            rounding="identity" if fmt == "fp32" else "nearest even",
            zero_point=0 if integer else None,
        )


@dataclass(frozen=True)
class Schedule:
    operands: tuple[Conversion, ...]
    tile: int | None = None

    def lower(self, op, max_error, max_bytes):
        if (
            max_bytes is not None
            and sum(o.coefficient_bytes + o.scale_bytes for o in self.operands)
            > max_bytes
        ):
            raise MemoryError("coefficients and metadata exceed cap")
        if self.tile is not None:
            (operand,) = self.operands
            plan = plan_tiled_mix(
                op,
                storage=operand.storage,
                scaling=operand.scaling,
                tile=self.tile,
                max_bytes=max_bytes,
                max_error=max_error,
            )
            return plan, plan.retained_bytes, plan.workspace_bytes, plan.error_bound
        groups, factors = product._stage(op, 1)
        flags = tuple(o.storage == "bf16" for o in self.operands)
        for group, narrow in zip(groups, flags, strict=True):
            if narrow:
                if group.fixed:
                    raise ValueError(group.fixed)
                if group.compact is None:
                    product._prepare(group, True)
                if group.fixed:
                    raise ValueError(group.fixed)
        error = product._bound(groups, flags)
        if error > max_error:
            raise ValueError("coefficient error exceeds budget")
        plan = product._build(groups, factors, flags)
        if isinstance(plan, str) or plan.called is None:
            raise ValueError(plan if isinstance(plan, str) else "no generated CPU pass")
        held, work = product._retained(plan), 8 * plan.work
        if max_bytes is not None and held + work > max_bytes:
            raise MemoryError(f"requires {held+work} bytes")
        return plan, held, work, error


def _schedules(op, limit, uses, max_bytes, trials, tiles, exclusions):
    groups, _ = product._stage(op, uses)
    cap = math.inf if max_bytes is None else max_bytes

    def flat(flags):
        weights = []
        for group, narrow in zip(groups, flags, strict=True):
            w = group.w
            weights.append(
                Conversion(
                    tuple(group.positions),
                    "complex64" if w.is_complex() else "float32",
                    "bf16" if narrow else "fp32",
                    "interleaved pair" if w.is_complex() else "real",
                    w.nbytes // (2 if narrow else 1),
                )
            )
        return Schedule(tuple(weights))

    # Include the unchanged product regardless of heuristic rank.
    yield flat((False,) * len(groups))
    count = 1
    for flags, _ in product._choices(groups, limit, cap, uses):
        if count >= trials:
            break
        if any(flags):
            yield flat(flags)
            count += 1
    for i, group in enumerate(groups):
        if group.fixed:
            exclusions.append(dict(factors=tuple(group.positions), reason=group.fixed))
        elif group.delta:
            bound = product._bound(groups, tuple(j == i for j in range(len(groups))))
            if bound > limit:
                exclusions.append(
                    dict(
                        factors=tuple(group.positions),
                        reason="BF16 bound exceeds budget",
                        bound=bound,
                    )
                )
    if type(op) is not Mix or op.axis or op.packed or not tiles:
        return
    w = groups[0].w
    if (
        w.dtype != torch.float32
        or w.ndim < 3
        or tuple(w.shape[2:]) != tuple(op.ishape[1:])
    ):
        return
    sites = math.prod(w.shape[2:])
    if sites < 2:
        return
    for width in dict.fromkeys(min(t, (sites + 1) // 2) for t in tiles):
        for fmt, size, scale in [
            ("fp16", 2, None),
            ("bf16", 2, None),
            ("int8", 1, "global"),
            ("int8", 1, "row_block"),
        ]:
            metadata = (
                0
                if scale is None
                else (
                    4
                    if scale == "global"
                    else 4 * w.shape[0] * math.ceil(sites / width)
                )
            )
            operand = Conversion(
                (0,), "float32", fmt, "real", w.numel() * size, scale, metadata
            )
            yield Schedule((operand,), width)


def _sample(operator, x, samples):
    # Warm allocation and plan caches, then batch short calls. No graph retention.
    y = operator(x)
    if not y.isfinite().all():
        raise ValueError("nonfinite replay")
    del y

    def batch(n):
        start = time.perf_counter_ns()
        for _ in range(n):
            operator(x)
        return time.perf_counter_ns() - start

    n = 1
    while n < 256 and batch(n) < 500_000:
        n *= 2
    return n, [batch(n) / n for _ in range(samples)]


@dataclass(frozen=True, eq=False)
class PrecisionProgram:
    operator: object
    retained_bytes: int
    workspace_bytes: int
    error_bound: float
    report: dict

    def __call__(self, x):
        return self.operator(x)


@torch.inference_mode(False)
@torch.no_grad()
def tune_precision(
    op,
    x,
    *,
    expected_uses=1,
    max_error=0.0,
    max_bytes=None,
    trials=8,
    tiles=(256,),
    samples=5,
):
    """Measure fixed generated CPU products under a coefficient error budget.

    The byte cap includes the selected snapshot, staging and pass workspace.
    It excludes I/O, tuning, setup, autograd and library internals. trials
    bounds flat bindings, including the original. Each tile adds four trials
    for eligible dense voxelwise Mix. Use a representative complex64 input.
    Replan on coefficient, layout or deployment changes.
    """
    tiles = tuple(tiles)
    for v in (expected_uses, trials, samples, *tiles):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(
                "need positive integer uses, trials, samples and tile widths"
            )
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
    if (
        x.device.type != "cpu"
        or x.dtype != torch.complex64
        or tuple(x.shape) != tuple(op.ishape)
        or not x.is_contiguous()
        or not x.isfinite().all()
    ):
        raise ValueError(
            "need a finite contiguous complex64 CPU example of the input shape"
        )
    start = time.perf_counter_ns()
    rows = []
    schedules = []
    exclusions = []
    for spec in _schedules(
        op, max_error, expected_uses, max_bytes, trials, tiles, exclusions
    ):
        row = {"operands": [o.describe() for o in spec.operands], "tile": spec.tile}
        rows.append(row)
        schedules.append(spec)
        before = time.perf_counter_ns()
        try:
            candidate, held, work, error = spec.lower(op, max_error, max_bytes)
            setup = time.perf_counter_ns() - before
            batch, times = _sample(candidate, x, samples)
        except RuntimeError as exc:
            if str(exc) not in (
                "no paired generated CPU passes",
                "generated passes require private staging",
            ):
                raise
            row["refusal"] = str(exc)
        except (MemoryError, ValueError) as exc:
            row["refusal"] = str(exc)
        else:
            kernel = candidate if spec.tile is None else candidate._push
            row.update(
                forward_passes_per_panel=kernel.passes,
                staging_bytes=(
                    held
                    - sum(o.coefficient_bytes + o.scale_bytes for o in spec.operands)
                    if spec.tile is not None
                    else 0
                ),
                setup_ns=setup,
                batch=batch,
                samples_ns=times,
                retained_bytes=held,
                workspace_bytes=work,
                error_bound=error,
                approximate=error != 0,
                forecast_ns=setup + expected_uses * statistics.median(times),
            )
        finally:
            candidate = None
    eligible = [i for i, row in enumerate(rows) if "refusal" not in row]
    if not eligible:
        raise ValueError(
            "no legal CPU plan: " + "; ".join(dict.fromkeys(r["refusal"] for r in rows))
        )
    winner = min(
        eligible, key=lambda i: (rows[i]["forecast_ns"], rows[i]["error_bound"], i)
    )
    choice = schedules[winner]
    operator, held, work, error = choice.lower(op, max_error, max_bytes)
    selected = rows[winner]
    if (held, work, error) != (
        selected["retained_bytes"],
        selected["workspace_bytes"],
        selected["error_bound"],
    ):
        raise RuntimeError("precision binding changed during tuning")
    report = dict(
        cpu=_runtime.cpu_level(),
        threads=torch.get_num_threads(),
        expected_uses=expected_uses,
        max_error=max_error,
        max_bytes=max_bytes,
        selected=winner,
        excluded=exclusions,
        arithmetic="fp32",
        accumulator="fp32",
        arithmetic_reason="generated CPU passes widen before arithmetic and reduction",
        reason="minimum setup plus reuse times median forward",
        tuning_ns=time.perf_counter_ns() - start,
        candidates=rows,
    )
    return PrecisionProgram(operator, held, work, error, report)
