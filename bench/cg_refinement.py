"""CPU Cartesian SENSE with native CG corrections using BF16 map storage."""

import json
import math
import resource
from time import perf_counter_ns

import torch

TOL = 1e-5


@torch.no_grad()
def solve(
    full, low, b, shift, *, rounds=3, inner=20, limit=250, bound=False, early=False
):
    """Only an original shifted FP32 residual can accept a candidate."""
    import mrlang as mr
    from mrlang import _runtime

    if b.dtype != torch.complex64 or b.device.type != "cpu":
        raise ValueError("need CPU complex64 data")
    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    norm = float(b.cdouble().norm())
    if not (math.isfinite(norm) and norm > 0 and math.isfinite(shift) and shift > 0):
        raise ValueError("need finite nonzero data and a positive shift")
    trace = []

    def attempt(op, r, x, steps, tol, kind):
        products = 0

        def counted(p):
            nonlocal products
            products += 1
            return op(p)

        start = perf_counter_ns()
        dx = mr.cg(
            op if bound else counted, r, lam=shift, iters=steps, check=1, tol=tol
        )
        stop = perf_counter_ns()
        y = dx if x is None else x + dx
        residual = b - full(y) - shift * y
        ratio = float(residual.cdouble().norm()) / norm
        trace.append(
            dict(
                kind=kind,
                products=None if bound else products,
                residual=ratio if math.isfinite(ratio) else None,
            )
        )
        if bound:
            trace[-1].update(
                cg_us=(stop - start) / 1000, check_us=(perf_counter_ns() - stop) / 1000
            )
        return y, residual, ratio

    reason = "control"
    if low is not None:
        x, r, prev = None, b, 1.0
        reason = "round limit"
        for _ in range(rounds):
            x, r, current = attempt(low, r, x, inner, 1e-3, "bf16")
            if not math.isfinite(current):
                reason = "nonfinite"
                break
            if current <= TOL:
                return x, "refined", trace
            if current >= 0.9 * prev:
                reason = "stagnation"
                break
            # A second correction at the first round's contraction would
            # miss the target. An optional cost heuristic, never acceptance.
            if early and len(trace) == 1 and current > math.sqrt(TOL):
                reason = "slow first round"
                break
            prev = current
        del x, r
    # Always restart the control from zero. Never return an unchecked image.
    x, _, current = attempt(full, b, None, limit, TOL / 4, "fp32")
    if not current <= TOL:
        return None, "unverified", trace
    return x, reason, trace


def inputs(seed, rate, n=16):
    gen = torch.Generator().manual_seed(seed)
    maps = torch.randn(4, n, n, dtype=torch.complex64, generator=gen)
    maps /= maps.norm(dim=0)
    mask = torch.rand(n, n, generator=gen) < rate
    return maps, mask, torch.randn(4, n, n, dtype=torch.complex64, generator=gen)


def compact_sense(maps, mask):
    """Keep immutable Cartesian factors and release the construction recipe."""
    import mrlang as mr

    # For small inputs the Sense recipe holds original maps for future updates.
    # This bench freezes the packed representation after construction.
    sampling, fft, coils = mr.Sense(maps, mask=mask, storage=torch.bfloat16)._factors()
    return sampling @ fft @ coils


def problem(seed, rate, n=16, *, profile=False):
    import mrlang as mr

    maps, mask, data = inputs(seed, rate, n)
    full = mr.Sense(maps, mask=mask, storage=torch.complex64)
    start = perf_counter_ns()
    low = mr.Sense(maps, mask=mask, storage=torch.bfloat16)
    setup = (perf_counter_ns() - start) / 1000
    for op, dtype in ((full, torch.complex64), (low, torch.bfloat16)):
        coils = next(f for f in op._factors() if isinstance(f, mr.Coils))
        if coils.weights.dtype != dtype:
            raise AssertionError("unexpected coil storage")
    b = full.H(data)
    # Independent centered unitary Fourier matrix and original sensitivities.
    axes = (-2, -1)
    eye = torch.eye(n * n, dtype=torch.complex128).reshape(-1, n, n)
    waves = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(eye, dim=axes), norm="ortho"), dim=axes
    )
    a = (waves[:, mask].T[None] * maps.flatten(1)[:, None]).flatten(0, 1)
    torch.testing.assert_close(
        b.flatten().cdouble(),
        a.mH @ data[:, mask].flatten().cdouble(),
        rtol=2e-5,
        atol=2e-6,
    )
    base = full.N, low.N, b, a.mH @ a, maps.nbytes
    if profile:
        widened = torch.view_as_complex(torch.view_as_real(maps).bfloat16().float())
        return (*base, mr.Sense(widened, mask=mask, storage=torch.complex64).N, setup)
    return base


def measure(seed, rate, shift):
    full, low, b, gram, size = problem(seed, rate)
    system = gram + shift * torch.eye(len(gram), dtype=gram.dtype)
    rhs = b.flatten().cdouble()
    ref = torch.linalg.solve(system, rhs)
    for mixed in (False, True):
        elapsed = []
        for _ in range(4):
            start = perf_counter_ns()
            x, status, trace = solve(full, low if mixed else None, b, shift)
            elapsed.append((perf_counter_ns() - start) * 1e-6)
        error = audit = None
        if x is not None:
            v = x.flatten().cdouble()
            audit = float((system @ v - rhs).norm() / rhs.norm())
            error = float((v - ref).norm() / ref.norm())
            if audit > TOL:
                raise AssertionError("independent residual check failed")
        yield dict(
            seed=seed,
            rate=rate,
            shift=shift,
            mixed=mixed,
            status=status,
            trace=trace,
            image_error=error,
            independent_residual=audit,
            map_bytes=size + (size // 2 if mixed else 0),
            full_products=len(trace)
            + sum(row["products"] for row in trace if row["kind"] == "fp32"),
            low_products=sum(row["products"] for row in trace if row["kind"] == "bf16"),
            solve_ms=elapsed[1:],
            process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )


def main():
    torch.set_num_threads(1)
    for seed in (254, 255, 256):
        for rate, shift in ((0.5, 0.1), (0.2, 0.001), (0.5, 0.001), (0.2, 0.1)):
            for row in measure(seed, rate, shift):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
