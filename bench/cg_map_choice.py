"""Smallest admitted CPU SENSE map representation, including failed attempts."""

import json
import math
import resource
from time import perf_counter_ns

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from bench.cg_map_budget import estimate, image_estimates
from bench.cg_map_formats import from_inputs, layout
from bench.cg_refinement import inputs, problem
from bench.toeplitz_guard import relative_bound


def order(shape, budget, *, reuse=False, three=False, extra=()):
    options = []
    names = ["int8", "int8x16", "fp16", "bf16", "fp32"]
    names.extend(extra)
    if three:
        names.append("three")
    for name in names:
        try:
            cost = sum(layout(shape, name, reuse=reuse))
        except ValueError:
            continue
        if cost <= budget:
            options.append((cost, name))
    return sorted(options, key=lambda item: item[0])


def original(maps, mask, data):
    import mrlang as mr

    op = mr.Sense(maps, mask=mask, storage=torch.complex64)
    return op, op.H(data)


def load(factory, shape):
    maps, mask, data = factory()
    if (
        maps.shape != shape
        or maps.dtype != torch.complex64
        or maps.device.type != "cpu"
        or maps.untyped_storage().nbytes() != maps.nbytes
        or not maps.is_contiguous()
        or mask.shape != shape[1:]
        or mask.dtype != torch.bool
        or data.shape != shape
        or data.dtype != torch.complex64
        or maps.requires_grad
    ):
        raise ValueError("unexpected source layout")
    return maps, mask, data


def admission_floor(meta, b, shift, data_norm, mismatch):
    """Lower bound on the tolerance needed by the spatial estimate.

    data_norm is ||y|| for masked y, mismatch is ||b-Q.H y||.
    """
    codes, scale, _, q, _ = meta
    q = max(q, float(codes.max()) * scale)  # Also bound the weighted residual.
    root = math.sqrt(shift)
    upper = data_norm / (2 * root) + mismatch / shift
    # Maximize a + q*(1-a²/(4*shift)) over [0,2*sqrt(shift)].
    factor = q + shift / q if q >= root else 2 * root
    if not math.isfinite(upper) or upper <= 0:
        return 0.0
    return float((codes.double() * scale * b.cdouble()).norm()) / (
        upper * shift * factor
    )


def attempt(
    factory, shape, shift, cost, name, live, *, tolerance=None, reuse=False, screen=None
):
    if name == "fp32":
        meta = mask = data = None
        op, b = original(*load(factory, shape))
    else:
        try:
            maps, mask, data = load(factory, shape)
            op, b, meta, _, source = from_inputs(
                maps, mask, data, cost, name, reuse=reuse
            )
            del maps
        except ValueError as exc:
            return None, dict(reason=str(exc), products=0)
        live.extend(
            StorageWeakRef(t.untyped_storage())
            for t in (op.codes, op.buffer, op.scales, op.unit, meta[0])
            if t is not None
        )
        if not source.expired():
            raise AssertionError("FP32 maps still live")
    return prepared_trial(op, b, name, shift, meta, mask, data, tolerance, screen)


def prepared_trial(op, b, name, shift, meta, mask, data, tolerance, screen=None):
    """Run one verified trial from a prepared representation and original RHS."""
    import mrlang as mr

    if not torch.isfinite(b).all() or not b.any():
        return None, dict(reason="invalid or zero RHS", products=0)
    if name != "fp32" and screen is not None and not screen(meta, mask, shift):
        return None, dict(reason="prefer fallback", products=0)
    extra = {}
    if tolerance is not None and name != "fp32":
        y = data * mask
        floor = admission_floor(
            meta,
            b,
            shift,
            float(y.cdouble().norm()),
            float((b.cdouble() - op.H(y)).norm()),
        )
        extra = dict(floor=floor, extra_adjoints=1)
        if math.isfinite(floor) and floor > tolerance * 1.0001:
            return None, dict(reason="estimate floor", products=0, **extra)
    normal = op.N
    products = 0

    def counted(v):
        nonlocal products
        products += 1
        return normal(v)

    x = mr.cg(counted, b, lam=shift, iters=250, tol=2.5e-6, check=1)
    qx = op(x)
    r = b - op.H(qx) - shift * x
    if not torch.isfinite(r).all():
        return None, dict(reason="nonfinite residual", products=products + 1, **extra)
    if name == "fp32":
        bound = relative_bound(
            float(r.cdouble().norm()), shift, float(x.cdouble().norm())
        )
    else:
        _, _, local = estimate(meta, x, b, qx, r)
        bound = image_estimates(meta, x, b, qx, r, shift, local)["spatial"]
    return x, dict(bound=bound, products=products + 1, **extra)


@torch.no_grad()
def choose(
    factory,
    shape,
    shift,
    budget,
    tolerance,
    *,
    prune=False,
    reuse=False,
    three=False,
    extra=(),
    preferred=None,
):
    """Regenerate the identical fixture on demand, retaining one operator."""
    if not (
        math.isfinite(shift)
        and shift > 0
        and 0 < tolerance < 1
        and isinstance(budget, int)
        and not isinstance(budget, bool)
        and budget >= 0
    ):
        raise ValueError("need positive shift, fractional tolerance and byte budget")
    history = []
    options_by_size = order(shape, budget, reuse=reuse, three=three, extra=extra)
    if preferred is not None:
        options_by_size.sort(key=lambda pair: pair[1] != preferred)
    for cost, name in options_by_size:
        start = perf_counter_ns()
        live = []
        options = dict(tolerance=tolerance) if prune else {}
        if reuse:
            options["reuse"] = True
        x, row = attempt(factory, shape, shift, cost, name, live, **options)
        if not all(token.expired() for token in live):
            raise AssertionError("packed storage retained between attempts")
        row.update(storage=name, bytes=cost, ms=(perf_counter_ns() - start) / 1e6)
        history.append(row)
        value = row.get("bound")
        if value is not None and 0 <= value <= tolerance:
            row["reason"] = "accepted"
            return x, history
        row.setdefault(
            "reason", "no positive floor" if value is None else "over tolerance"
        )
        del x
    return None, history


def study(
    seed,
    rate,
    shift,
    *,
    prune=False,
    reuse=False,
    three=False,
    extra=(),
    budgets=None,
    preferred=None,
):
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")

    def factory():
        return inputs(seed, rate)

    outcomes = []
    if budgets is None and three:
        budgets = [(sum(layout((4, 16, 16), "three", reuse=reuse)), 0.01)]
    if budgets is None:
        coil = 16 * 16 * 8 if reuse else 0
        budgets = [
            (4400 - coil, 0.05),
            (4896 - coil, 0.03),
            (6432 - coil, 0.01),
            (8192, 0.01),
        ]
    for budget, tolerance in budgets:
        start = perf_counter_ns()
        x, history = choose(
            factory,
            (4, 16, 16),
            shift,
            budget,
            tolerance,
            prune=prune,
            reuse=reuse,
            three=three,
            extra=extra,
            preferred=preferred,
        )
        elapsed = (perf_counter_ns() - start) / 1e6
        outcomes.append(
            (
                x,
                dict(
                    seed=seed,
                    rate=rate,
                    shift=shift,
                    budget=budget,
                    tolerance=tolerance,
                    selected=history[-1]["storage"] if x is not None else None,
                    history=history,
                    total_ms=elapsed,
                    products=sum(r["products"] for r in history),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ),
            )
        )

    # Rebuild the original dense system only after every decision.
    _, _, b, gram, _ = problem(seed, rate)
    ref = torch.linalg.solve(
        gram + shift * torch.eye(len(gram), dtype=gram.dtype), b.flatten().cdouble()
    )
    for x, row in outcomes:
        if x is not None:
            err = float((x.flatten().cdouble() - ref).norm() / ref.norm())
            if not err <= row["history"][-1]["bound"]:
                raise AssertionError("dense audit exceeded estimate")
            row["image_error"] = err
        yield row


def main():
    torch.set_num_threads(1)
    list(study(254, 0.5, 0.1))
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in study(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
