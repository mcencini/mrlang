"""Estimate original residuals after releasing FP32 Cartesian SENSE maps."""

import json
import math
import resource
from time import perf_counter_ns

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from bench.cg_refinement import inputs, problem


def envelope(maps, stored):
    """Measure per-site Euclidean error across coils, rounded up to byte bins."""
    decoded = torch.view_as_complex(stored.float())
    exact = maps.cdouble()
    err = (exact - decoded).norm(dim=0)
    delta = float(err.max())
    a = float(exact.norm(dim=0).max())
    q = float(decoded.cdouble().norm(dim=0).max())
    if not all(map(math.isfinite, (delta, a, q))):
        raise ValueError("nonfinite maps or BF16 overflow")
    scale = math.nextafter(delta / 255, math.inf) if delta else 0.0
    codes = (
        (err / scale).ceil().byte()
        if scale
        else torch.zeros_like(err, dtype=torch.uint8)
    )
    if not (codes.double() * scale >= err).all():
        raise ValueError("inward rounding of error envelope")
    return codes, scale, a, q, delta


@torch.no_grad()
def prepare(seed, rate, budget):
    import mrlang as mr

    maps, mask, data = inputs(seed, rate)
    if maps.nbytes // 2 + mask.numel() + 4 * 8 > budget:
        raise MemoryError("need BF16 maps, one byte per site and four doubles")
    source = StorageWeakRef(maps.untyped_storage())
    b = mr.Sense(maps, mask=mask, storage=torch.complex64).H(data)
    op = mr.Sense(maps, mask=mask, storage=torch.bfloat16)
    stored = next(f for f in op._factors() if isinstance(f, mr.Coils)).weights
    meta = envelope(maps, stored)
    payload = (
        stored.untyped_storage().nbytes() + meta[0].untyped_storage().nbytes() + 4 * 8
    )
    if payload > budget:
        raise MemoryError("unexpected storage capacity")
    return op, b, meta, payload, source


def estimate(meta, x, b, qx, r):
    codes, scale, full, rounded, delta = meta
    norm = float(b.cdouble().norm())
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("need finite nonzero RHS")
    u = x.cdouble().abs()
    raw = float(r.cdouble().norm()) / norm
    coarse = raw + (full + rounded) * delta * float(u.norm()) / norm
    local = (
        raw
        + (
            full * float((codes.double() * scale * u).norm())
            + delta * float(qx.cdouble().norm())
        )
        / norm
    )
    if not all(map(math.isfinite, (raw, coarse, local))):
        raise ValueError("nonfinite estimate")
    return raw, coarse, local


@torch.no_grad()
def measure(seed, rate, shift):
    import mrlang as mr
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    start = perf_counter_ns()
    op, b, meta, payload, source = prepare(seed, rate, 4384)
    setup = (perf_counter_ns() - start) / 1e6
    if not source.expired():
        raise AssertionError("FP32 maps still live")
    normal = op.N
    times = []
    checks = []
    for _ in range(4):
        calls = 0

        def counted(p):
            nonlocal calls
            calls += 1
            return normal(p)

        start = perf_counter_ns()
        x = mr.cg(counted, b, lam=shift, iters=250, tol=2.5e-6, check=1)
        check = perf_counter_ns()
        qx = op(x)
        raw, coarse, local = estimate(meta, x, b, qx, b - op.H(qx) - shift * x)
        end = perf_counter_ns()
        times.append((end - start) / 1e6)
        checks.append((end - check) / 1e6)
    # Recreate the original maps only after timing and estimation.
    _, _, rhs, gram, size = problem(seed, rate)
    torch.testing.assert_close(b, rhs)
    system = gram + shift * torch.eye(len(gram), dtype=gram.dtype)
    v = x.flatten().cdouble()
    y = b.flatten().cdouble()
    ref = torch.linalg.solve(system, y)
    actual = float((system @ v - y).norm() / y.norm())
    if not actual <= min(coarse, local):
        raise AssertionError("dense residual exceeded estimate")
    return dict(
        seed=seed,
        rate=rate,
        shift=shift,
        rounded_residual=raw,
        global_estimate=coarse,
        local_estimate=local,
        actual=actual,
        image_error=float((v - ref).norm() / ref.norm()),
        products=calls + 1,
        map_bytes=payload,
        original_bytes=size,
        setup_ms=setup,
        solve_ms=times[1:],
        check_ms=checks[1:],
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    torch.set_num_threads(1)
    prepare(254, 0.5, 4384)
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                print(
                    json.dumps(measure(seed, rate, shift), allow_nan=False), flush=True
                )


if __name__ == "__main__":
    main()
