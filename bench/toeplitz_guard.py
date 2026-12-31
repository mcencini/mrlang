"""Conditional storage perturbation guard for the tiny #254 CPU fixtures.

PYTHONPATH=src python -m bench.toeplitz_guard
"""

import json
import math

import torch

from bench.toeplitz_int8 import SIZE, apply, cg, expand, formats, matrix, problem, rel

TOLERANCE = 1e-3
CORRECTIONS = 2


def grid_bound(full, decoded):
    """Spectral error bound from the symmetric storage difference at each frequency."""
    if (
        full.shape != decoded.shape
        or not torch.isfinite(decoded).all()
        or not torch.isfinite(full).all()
    ):
        raise ValueError("invalid decoded weights")
    delta = expand(decoded.double() - full.double())
    return float(delta.abs().sum(0).amax())


def contraction(alpha, delta):
    """Require a positive shifted reference floor and contractive exact correction."""
    return math.isfinite(alpha) and math.isfinite(delta) and 0 <= delta < alpha / 2


def relative_bound(residual, alpha, norm):
    """||x-x*||/||x*|| from original residual, reference floor and ||x||."""
    if (
        not all(map(math.isfinite, (residual, alpha, norm)))
        or min(norm, alpha) <= 0
        or residual < 0
    ):
        return None
    if residual >= alpha * norm:
        return None
    return residual / (alpha * norm - residual)


def solve(kernel, shift, rhs):
    # Each correction uses 40-step complex64 CG. Normalize its right hand
    # side so small corrections do not vanish in squared residuals.
    scale = rhs.norm()
    if scale == 0:
        return torch.zeros_like(rhs), 0, "zero"
    x, steps, status = cg(
        lambda z: apply(kernel, z) + shift * z, (rhs / scale).cfloat()
    )
    return x.cdouble() * scale, steps, status


def guarded(full, decoded, shift, b, alpha, delta, oracle):
    """The dense oracle is diagnostic only. It never determines acceptance."""
    history = []
    allowed = contraction(alpha, delta)

    def attempt(kernel, rhs, start, kind):
        dx, steps, status = solve(kernel, shift, rhs)
        x = start + dx
        residual = b - (apply(full, x) + shift * x)
        bound = relative_bound(float(residual.norm()), alpha, float(x.norm()))
        history.append(
            dict(
                kind=kind,
                steps=steps,
                status=status,
                residual=float(residual.norm() / b.norm()),
                bound=bound,
                image_error=rel(x, oracle),
            )
        )
        ok = status in ("limit", "zero") and bound is not None and bound <= TOLERANCE
        return ok, x, residual

    # Restart from zero on fallback. Apply the same cap and original
    # residual test to both paths, including the FP32 control.
    for original in (False, True):
        if not original and not allowed:
            continue
        kernel = full.cfloat() if original else decoded
        x = torch.zeros_like(b)
        rhs = b
        for _ in range(CORRECTIONS + 1):
            kind = "reference" if original else "candidate"
            ok, x, rhs = attempt(kernel, rhs, x, kind)
            if ok:
                return dict(
                    outcome="fallback" if original else "accepted", history=history
                )
            if history[-1]["status"] not in ("limit", "zero"):
                break
    return dict(outcome="unverified", history=history)


def experiment(samples, seed):
    weights, A, data, _ = problem(samples, seed)
    full = expand(weights).cdouble()
    H = matrix(full)
    gram = A.mH @ A
    discrepancy = float((H - gram).norm())
    b = A.mH @ data.cdouble()
    candidates = []
    for name, w, payload, metadata in formats(weights):
        kernel = expand(w).cfloat()
        delta = grid_bound(weights, w)
        spectral = float(torch.linalg.eigvalsh(matrix(kernel) - H).abs().max())
        candidates.append(
            (
                kernel,
                dict(
                    format=name,
                    bytes=payload + metadata,
                    grid_bound=delta,
                    spectral=spectral,
                ),
            )
        )
    for shift in (0.01, 0.1):
        alpha = shift - discrepancy
        ref = H + shift * torch.eye(SIZE, dtype=H.dtype)
        oracle = torch.linalg.solve(ref, b)
        results = []
        for kernel, description in candidates:
            trial = guarded(
                full, kernel, shift, b, alpha, description["grid_bound"], oracle
            )
            results.append(dict(description, **trial))
        yield dict(
            seed=seed,
            samples=samples,
            shift=shift,
            discrepancy=discrepancy,
            alpha=alpha,
            reference_min=float(torch.linalg.eigvalsh(ref).min()),
            tolerance=TOLERANCE,
            corrections=CORRECTIONS,
            results=results,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for count in (80, 20):
        for seed in range(254, 257):
            for row in experiment(count, seed):
                print(json.dumps(row, allow_nan=False), flush=True)
