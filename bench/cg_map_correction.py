"""Checked FP32 correction when a strict image budget rejects a SENSE solve."""

import json
import math
from pathlib import Path

import torch

from bench.cg_map_choice import original
from bench.cg_map_direct import predict
from bench.cg_map_sweep import replay
from bench.cg_refinement import inputs, problem
from bench.toeplitz_guard import relative_bound

TARGET = 0.001


def correction_tolerance(residual, shift, norm, target):
    """Aim for half the residual allowance at the current image norm."""
    if not all(math.isfinite(v) and v > 0 for v in (residual, shift, norm, target)):
        raise ValueError("need finite positive norms, shift and target")
    return min(0.5, 0.5 * (target / (1 + target)) * shift * norm / residual)


@torch.no_grad()
def solve(op, b, shift, target, *, tol=2.5e-6, retries=2):
    import mrlang as mr

    if not (
        math.isfinite(shift)
        and shift > 0
        and 0 < target < 1
        and 0 < tol < 1
        and retries in (0, 1, 2)
    ):
        raise ValueError("invalid shift, target, tolerance or retry count")
    normal = op.N
    products = 0
    trace = []

    def counted(v):
        nonlocal products
        products += 1
        return normal(v)

    residual = b
    x = None
    for _ in range(retries + 1):
        dx = mr.cg(counted, residual, lam=shift, iters=250, tol=tol, check=1)
        x = dx if x is None else x + dx
        residual = b - op.H(op(x)) - shift * x
        products += 1
        raw = float(residual.cdouble().norm())
        norm = float(x.cdouble().norm())
        bound = relative_bound(raw, shift, norm)
        trace.append(dict(products=products, bound=bound, tol=tol))
        if bound is not None and bound <= target:
            return x, trace
        if not (math.isfinite(raw) and math.isfinite(norm) and min(norm, raw) > 0):
            break
        tol = correction_tolerance(raw, shift, norm, target)
    return None, trace


def measure(row):
    seed, rate, shift = row["seed"], row["rate"], row["shift"]
    op, b = original(*inputs(seed, rate))
    x, trace = solve(op, b, shift, TARGET)
    y, tight = solve(op, b, shift, TARGET, tol=1e-7, retries=0)
    baseline = next(t for t in row["trials"] if t["storage"] == "fp32")
    if any(trace[0][key] != baseline[key] for key in ("products", "bound")):
        raise AssertionError("FP32 baseline changed")
    del op, b
    _, _, rhs, gram, _ = problem(seed, rate)
    ref = torch.linalg.solve(
        gram + shift * torch.eye(len(gram), dtype=gram.dtype), rhs.flatten().cdouble()
    )

    def audit(image, history):
        if image is None:
            return None
        error = float((image.flatten().cdouble() - ref).norm() / ref.norm())
        if not error <= history[-1]["bound"]:
            raise AssertionError("image error exceeded estimate")
        return error

    name = predict(4, shift, TARGET)
    first = [t for t in row["trials"] if t["storage"] == name]
    if len(first) != 1:
        raise ValueError("missing first trial")
    initial = replay(dict(row, trials=first), 4516, TARGET, "estimate")
    return dict(
        seed=seed,
        rate=rate,
        shift=shift,
        first=initial,
        needs_fallback=initial["selected"] is None,
        trace=trace,
        tight=tight[0],
        error=audit(x, trace),
        tight_error=audit(y, tight),
    )


def main():
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[1] / "docs/design/data/cg-map-sweep.jsonl"
    for row in map(json.loads, path.read_text().splitlines()):
        print(json.dumps(measure(row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
