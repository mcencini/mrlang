"""Estimate original residuals after releasing FP32 Cartesian SENSE maps."""

import json
import math
import resource
from time import perf_counter_ns

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from bench.cg_refinement import compact_sense, inputs, problem
from bench.toeplitz_guard import relative_bound


def envelope(maps, stored):
    """Measure per-site Euclidean error across coils, rounded up to byte bins."""
    decoded = torch.view_as_complex(stored.float())
    exact = maps.cdouble()
    err = (exact - decoded).norm(dim=0)
    a = float(exact.norm(dim=0).max())
    q = float(decoded.cdouble().norm(dim=0).max())
    return round_envelope(err, a, q)


def round_envelope(err, a, q):
    delta = float(err.max())
    if not all(map(math.isfinite, (delta, a, q))):
        raise ValueError("nonfinite maps or storage overflow")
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
    op = compact_sense(maps, mask)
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


def image_estimates(meta, x, b, qx, r, shift, local):
    """Image error relative to the original shifted solution, for binary masks.

    qx is the masked output of the centered unitary two-dimensional encoding.
    None means the lower bound on the solution norm is not positive.
    """
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("need a positive finite shift")
    codes, scale, _, _, delta = meta
    d = codes.double() * scale
    norm = float(x.cdouble().norm())
    alpha = float((d * x.cdouble().abs()).norm())
    raw = float(r.cdouble().norm())

    def bound(adjoint):
        beta = raw + adjoint
        return relative_bound(
            (beta + math.hypot(beta, math.sqrt(shift) * alpha)) / 2, shift, norm
        )

    # Qx is already masked. Apply the adjoint FFT one coil at a time.
    squares = torch.zeros_like(d)
    for y in qx:
        spatial = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(y.cdouble()), norm="ortho")
        )
        squares.add_(spatial.abs().square())
    return dict(
        residual_only=relative_bound(local * float(b.cdouble().norm()), shift, norm),
        energy=bound(delta * float(qx.cdouble().norm())),
        spatial=bound(float((d * squares.sqrt()).norm())),
    )


@torch.no_grad()
def measure(seed, rate, shift, *, image=False, prepare_operator=prepare, budget=4384):
    import mrlang as mr
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    start = perf_counter_ns()
    op, b, meta, payload, source = prepare_operator(seed, rate, budget)
    setup = (perf_counter_ns() - start) / 1e6
    if not source.expired():
        raise AssertionError("FP32 maps still live")
    normal = op.N
    times = []
    checks = []
    image_checks = []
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
        r = b - op.H(qx) - shift * x
        raw, coarse, local = estimate(meta, x, b, qx, r)
        if image:
            t = perf_counter_ns()
            estimates = image_estimates(meta, x, b, qx, r, shift, local)
            image_checks.append((perf_counter_ns() - t) / 1e6)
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
    record = dict(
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

    if image:
        for value in estimates.values():
            if value is not None and not record["image_error"] <= value:
                raise AssertionError("image error exceeded estimate")
        record.update(estimates=estimates, image_check_ms=image_checks[1:])
    return record


def main(image=False):
    torch.set_num_threads(1)
    prepare(254, 0.5, 4384)
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                print(
                    json.dumps(
                        measure(seed, rate, shift, image=image), allow_nan=False
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", action="store_true")
    main(parser.parse_args().image)
