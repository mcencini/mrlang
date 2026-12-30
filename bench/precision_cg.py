"""Time full CPU CG calls on matched generated normal schedules (#254).

Run with PYTHONPATH=.:src and CPU lines and solvers installed. Each precision
must solve the same original problem. Initialization, diagnostics and the
complex128 reference are outside the timed interval.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang import _runtime

from bench.precision_passes import prepare, reference


def problem(n):
    rng = torch.Generator().manual_seed(254)
    maps = torch.randn(8, n, n, generator=rng, dtype=torch.complex64)
    maps /= maps.norm(dim=0)
    truth = torch.randn(n, n, generator=rng, dtype=torch.complex64)
    j = torch.arange(n)
    grid = (j[:, None] % 2 == 0) & (j % 2 == 1)
    masks = {
        "lines": (j % 2 == 0).expand(n, n),
        "grid": grid,
        "complement": ~grid,
        "irregular": torch.rand(n, n, generator=rng) < 0.4,
    }
    return maps, masks, truth


def errors(maps, mask, truth, b, x, shift):
    residual = b.cdouble() - reference(maps, mask, x) - shift * x.cdouble()
    return dict(
        residual=float(residual.norm() / b.cdouble().norm()),
        image=float((x.cdouble() - truth).norm() / truth.cdouble().norm()),
    )


@torch.no_grad()
def compare(maps, mask, truth, shift, tol, target, rounds, budget):
    # Both solves receive the same rounded complex64 right hand side.
    b = (reference(maps, mask, truth) + shift * truth.cdouble()).cfloat()
    name = None
    calls, metrics = {}, []

    def solve(op):
        return mr.cg(op, b, lam=shift, iters=100, check=1, tol=tol)

    for dtype in (torch.complex64, torch.bfloat16):
        op, name, held, work = prepare(maps, mask, dtype, name)
        if op.called is None:
            raise RuntimeError("generated CPU call unavailable")
        # RHS plus result, residual, search direction and normal product.
        modeled = held + work + 5 * b.nbytes
        row = dict(
            storage=str(dtype),
            held=held,
            workspace=work,
            modeled=modeled,
            fits=modeled <= budget,
            samples_ms=[],
        )
        metrics.append(row)
        if not row["fits"]:
            continue
        start = perf_counter_ns()
        x = solve(op)
        first = (perf_counter_ns() - start) / 1e6
        audit = errors(maps, mask, truth, b, x, shift)
        if not all(v <= target for v in audit.values()):
            raise ArithmeticError(f"{dtype} misses original target {target}: {audit}")
        calls[len(metrics) - 1] = (op, x)
        row.update(first_ms=first, **audit)

    if not calls:
        raise MemoryError("neither solve fits the modeled budget")
    for step in range(rounds):
        for i in calls if step % 2 == 0 else reversed(calls):
            op, expected = calls[i]
            start = perf_counter_ns()
            x = solve(op)
            metrics[i]["samples_ms"].append((perf_counter_ns() - start) / 1e6)
            torch.testing.assert_close(x, expected, rtol=0, atol=0)
    for i in calls:
        metrics[i]["ms"] = median(metrics[i]["samples_ms"])
    ratio = metrics[1]["ms"] / metrics[0]["ms"] if len(calls) == 2 else None
    return dict(schedule=name, results=metrics, ratio=ratio)


def run(n=128, shift=0.25, tol=0.001, target=0.002, rounds=12, budget=8 << 20):
    if n < 4 or n % 2 or rounds < 2 or rounds % 2 or budget <= 0:
        raise ValueError("need even n >= 4, positive even rounds and positive budget")
    if not (0 < shift < float("inf") and 0 < tol < 1 and 0 < target < 1):
        raise ValueError("need positive finite shift and tolerances in (0,1)")
    libs = {"lines": _runtime.cpu_lines(), "solvers": _runtime.solver_library("cpu")}
    if any(lib is None for lib in libs.values()):
        raise RuntimeError("CPU solvers and lines required")
    hashes = {
        k: hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
        for k, lib in libs.items()
    }
    maps, masks, truth = problem(n)
    for kind, mask in masks.items():
        result = compare(maps, mask, truth, shift, tol, target, rounds, budget)
        yield dict(
            kind=kind,
            n=n,
            shift=shift,
            tol=tol,
            target=target,
            rounds=rounds,
            budget=budget,
            sha256=hashes,
            threads=torch.get_num_threads(),
            **result,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--shift", type=float, default=0.25)
    parser.add_argument("--tol", type=float, default=0.001)
    parser.add_argument("--target", type=float, default=0.002)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--budget", type=int, default=8 << 20)
    parser.add_argument(
        "--max-ratio",
        type=float,
        help="require both solves to fit and BF16/FP32 median time within the limit",
    )
    args = vars(parser.parse_args())
    limit = args.pop("max_ratio")
    if limit is not None and not (math.isfinite(limit) and limit > 0):
        parser.error("--max-ratio must be positive and finite")
    torch.set_num_threads(1)
    missed = []
    for row in run(**args):
        if limit is not None and (row["ratio"] is None or row["ratio"] > limit):
            missed.append(row["kind"])
        print(json.dumps(row, allow_nan=False), flush=True)
    if missed:
        raise SystemExit(
            f"unavailable or excessive BF16/FP32 ratio for {', '.join(missed)}"
        )
