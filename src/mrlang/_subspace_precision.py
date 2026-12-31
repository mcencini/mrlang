"""Measure whole real temporal programs on fixed complex CPU examples."""

import math
from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter_ns

import torch

from . import _runtime
from ._autograd import live, tracked
from ._linop import Mix, _Compose, as_given, refilled
from ._operator_precision import plan_precision
from ._precision_policy import PrecisionPolicy


def _check(x, shape):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.dtype != torch.complex64
        or x.layout != torch.strided
        or tuple(x.shape) != shape
        or not x.numel()
        or not x.is_contiguous()
        or x.is_neg()
        or x.is_conj()
        or tracked(x)
        or torch._C._are_functorch_transforms_active()
    ):
        raise ValueError(f"need fixed contiguous complex64 CPU data of shape {shape}")
    if (
        torch.is_autocast_enabled("cpu")
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise ValueError("need highest FP32 precision and autocast off")


def _peak(x):
    low, high = torch.aminmax(x)
    value = max(abs(float(low)), abs(float(high)))
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite temporal data")
    return value


def _scale(peak):
    if peak == 0:
        return 1.0
    scale = peak / 127
    if scale < torch.finfo(torch.float32).tiny:
        raise FloatingPointError("subnormal INT8 scale")
    return scale


def _contract(weights, block, scales, destination):
    if scales is not None:
        gain = _scale(_peak(block))
        codes = (block / gain).round_().clamp_(-127, 127).to(torch.int8)
        try:
            sums = torch._int_mm(weights[0], codes)
        except RuntimeError as err:
            raise NotImplementedError(f"unavailable INT8 matmul: {err}") from err
        destination.copy_(sums).mul_(scales).mul_(gain)
        return
    if weights[0].dtype == torch.float32:
        value = torch.mm(weights[0], block) if len(weights) == 2 else block
        torch.mm(weights[-1], value, out=destination)
        return
    value = block.to(weights[0].dtype)
    for w in weights:
        value = torch.mm(w, value)
    destination.copy_(value)


@dataclass(frozen=True, eq=False)
class TemporalProduct:
    ishape: tuple
    oshape: tuple
    error_bound: float
    retained_bytes: int
    workspace_bytes: int
    report: dict
    _generated: object
    _weights: tuple = ()
    _scales: torch.Tensor | None = None
    _width: int = 0

    @torch.no_grad()
    def __call__(self, x):
        _check(x, self.ishape)
        parts = torch.view_as_real(x).flatten(1)
        _peak(parts)
        if self._generated is not None:
            out = self._generated(x)
        else:
            out = x.new_empty(self.oshape)
            dest = torch.view_as_real(out).flatten(1)
            for i in range(0, parts.size(1), 2 * self._width):
                span = slice(i, i + 2 * self._width)
                _contract(self._weights, parts[:, span], self._scales, dest[:, span])
        _peak(torch.view_as_real(out))
        return out


def _matrices(op):
    factors = list(op._factors())
    if not 1 <= len(factors) <= 2 or live(op):
        raise ValueError("need one or two fixed temporal Mix factors")
    matrices = []
    for f in reversed(factors):
        if (
            type(f) is not Mix
            or f.axis
            or f.packed
            or f.mirrored
            or f.places is not None
            or refilled(f)
            or getattr(f, "_asked", False)
        ):
            raise ValueError("need unpinned dense axis-zero Mix")
        w = as_given(f)
        if (
            w.device.type != "cpu"
            or w.dtype != torch.float32
            or w.ndim != 2
            or not w.numel()
            or tracked(w)
            or not w.isfinite().all()
        ):
            raise ValueError("need fixed finite real FP32 temporal matrices")
        matrices.append(w)
    return matrices


def _build(op, matrices, fmt, fold, width, cap, row):
    k, m = op.ishape[0], op.oshape[0]
    count = m * k if fold else sum(w.numel() for w in matrices)
    row["coefficient_bytes"] = count * {"int8": 1, "bf16": 2, "fp32": 4}[fmt]
    row["scale_bytes"] = 4 * m if fmt == "int8" else 0
    held = row["coefficient_bytes"] + row["scale_bytes"]
    if fmt == "int8":
        if k * 127**2 > 2**24:
            raise NotImplementedError(
                "INT8 reduction beyond exact FP32 conversion range"
            )
        work = max(k * 5, k + 4 * m) * 2 * width
    elif fmt == "bf16":
        pair = m + k if fold else max(sum(w.shape) for w in matrices)
        work = pair * 4 * width
    else:
        # Final FP32 mm writes straight to interleaved output channels.
        work = matrices[0].size(0) * 8 * width if len(matrices) == 2 and not fold else 0
    work = max(8, work)
    row.update(retained_bytes=held, workspace_bytes=work)
    if held + work > cap:
        raise MemoryError(f"needs {held+work} bytes")
    cpu = getattr(torch.cpu, "get_capabilities", lambda: {})()
    if fmt == "bf16" and not (
        torch.backends.mkldnn.enabled
        and (cpu.get("avx512_bf16") or cpu.get("amx_bf16"))
    ):
        raise NotImplementedError("native BF16 support unverified")
    if fmt == "int8" and not (
        hasattr(torch, "_int_mm")
        and torch.backends.mkldnn.enabled
        and (cpu.get("avx512_vnni") or cpu.get("amx_int8"))
    ):
        raise NotImplementedError("INT8 dot support unverified")
    # Only the folded candidate needs the potentially much larger
    # product. Check its execution budget before forming that matrix.
    source = matrices
    if fold:
        source = [matrices[1].double() @ matrices[0].double()]
    scales = None
    if fmt == "int8":
        basis = source[0].double()
        peak = basis.abs().amax(1, keepdim=True)
        scales = (peak / 127).float().masked_fill_(peak == 0, 1)
        if not (
            torch.isfinite(scales) & (scales >= torch.finfo(torch.float32).tiny)
        ).all():
            raise FloatingPointError("invalid row scale")
        weights = ((basis / scales).round().clamp_(-127, 127).to(torch.int8),)
        delta = float((weights[0].double() * scales - basis).norm())
    else:
        kind = torch.bfloat16 if fmt == "bf16" else torch.float32
        weights = tuple(
            w.to(kind, copy=True, memory_format=torch.contiguous_format) for w in source
        )
        delta, norm = 0.0, 1.0
        for wide, coded in zip(source, weights, strict=True):
            factor = float(wide.double().norm())
            change = float((coded.double() - wide.double()).norm())
            delta = (factor + change) * delta + change * norm
            norm *= factor
    if not math.isfinite(delta):
        raise FloatingPointError("nonfinite coefficient conversion")
    return TemporalProduct(
        op.ishape, op.oshape, delta, held, work, row, None, weights, scales, width
    )


@torch.inference_mode(False)
@torch.no_grad()
def tune_subspace(
    op,
    x,
    *,
    policy=None,
    target=None,
    expected_uses=1,
    max_bytes=None,
    tiles=(128,),
    samples=3,
):
    """Time one or two real temporal Mix factors on a complex64 CPU example.

    The default preserves generated FP32. An explicit positive output
    allowance admits alternate reductions. A target enables an additional
    absolute half-squared-residual change limit. These limits apply only
    at calibration. Check new inputs separately with policy.check.
    Plans are fixed evaluation snapshots and reject differentiation.

    max_bytes covers the selected tensors and explicit work arrays.
    It excludes I/O, calibration (including the generated FP32 reference),
    setup, allocator overhead and library internals.
    """
    tiles = tuple(tiles)
    if policy is None:
        policy = PrecisionPolicy(0)
    if any(
        isinstance(n, bool) or not isinstance(n, int) or n <= 0
        for n in (expected_uses, samples, *tiles)
    ):
        raise ValueError("need positive counts and tile sizes")
    if max_bytes is not None and (
        isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0
    ):
        raise ValueError("need nonnegative bytes")
    if not isinstance(policy, PrecisionPolicy) or policy.max_output_error is None:
        raise ValueError("need PrecisionPolicy with max_output_error")
    if policy.max_objective_error is not None and target is None:
        raise ValueError("objective limit requires a target")
    if type(op) not in (Mix, _Compose):
        raise ValueError("need a temporal Mix or pair")
    _check(x, op.ishape)
    matrices = _matrices(op)
    cap = math.inf if max_bytes is None else max_bytes
    start = perf_counter_ns()
    full = plan_precision(op, expected_uses=1)
    generated = TemporalProduct(
        op.ishape,
        op.oshape,
        0,
        full.retained_bytes,
        max(8, full.workspace_bytes),
        {},
        full.operator,
    )
    reference = generated(x)
    first = perf_counter_ns() - start
    sites = math.prod(x.shape[1:])
    options = [("generated", False, sites)]
    if policy.max_output_error:
        for fold in range(len(matrices)):
            options.append(("fp32", bool(fold), sites))
            for width in dict.fromkeys((sites, *[t for t in tiles if t < sites])):
                options.append(("bf16", bool(fold), width))
                if fold or len(matrices) == 1:
                    options.append(("int8", bool(fold), width))
    rows = []
    winner = None
    best = math.inf
    for fmt, fold, width in options:
        row = dict(
            storage=fmt if fmt != "generated" else "fp32",
            arithmetic=fmt if fmt != "generated" else "fp32",
            accumulator="int32" if fmt == "int8" else "fp32",
            folded=fold,
            layout="generated" if fmt == "generated" else "interleaved",
            scaling="row and input tile" if fmt == "int8" else None,
            matmul_output={"bf16": "bf16", "int8": "int32"}.get(fmt, "fp32"),
            output="complex64",
            activation_rounding=fmt in ("bf16", "int8"),
            tile=width,
        )
        rows.append(row)
        try:
            if fmt == "generated":
                row.update(
                    retained_bytes=full.retained_bytes,
                    workspace_bytes=max(8, full.workspace_bytes),
                )
                if row["retained_bytes"] + row["workspace_bytes"] > cap:
                    raise MemoryError("generated snapshot exceeds cap")
                candidate, cold = generated, first
            else:
                before = perf_counter_ns()
                candidate = _build(op, matrices, fmt, fold, width, cap, row)
                candidate(x)
                cold = perf_counter_ns() - before
            _, check = policy.check(candidate, x, target=target, reference=reference)
            row.update(
                cold_ns=cold,
                measured=check["measured"],
                coefficient_bound=candidate.error_bound,
            )
            if check["fallback"]:
                row["refusal"] = check["fallback"]
                continue
            batch, times = 1, []
            while len(times) < samples:
                before = perf_counter_ns()
                for _ in range(batch):
                    candidate(x)
                ns = perf_counter_ns() - before
                if not times and ns < 500_000 and batch < 256:
                    batch *= 2
                else:
                    times.append(ns / batch)
            score = cold + (expected_uses - 1) * median(times)
            row.update(batch=batch, warm_ns=times, forecast_ns=score)
            if score < best:
                winner, best, index = candidate, score, len(rows) - 1
        except (MemoryError, FloatingPointError, NotImplementedError) as error:
            row["refusal"] = str(error)
    if winner is None:
        raise ValueError(
            "no eligible temporal product: " + "; ".join(r["refusal"] for r in rows)
        )
    report = dict(
        selected=index,
        candidates=rows,
        expected_uses=expected_uses,
        max_bytes=max_bytes,
        max_output_error=policy.max_output_error,
        max_objective_error=policy.max_objective_error,
        cpu=_runtime.cpu_level(),
        threads=torch.get_num_threads(),
        tuning_ns=perf_counter_ns() - start,
        reason="lowest first plus repeat time among measured feasible programs",
        scope="example only, activation rounding excluded from coefficient bound",
    )
    return replace(winner, report=report)
