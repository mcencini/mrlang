"""One-thread cost and solution error for a fixed synthetic packed field fit."""

import random
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch


def benchmark(n=4, side=64, rounds=7):
    g = torch.Generator().manual_seed(259)
    w = torch.randn(n, n, side, generator=g, dtype=torch.complex64)
    w = (w + w.transpose(0, 1).conj()) / n**0.5
    packed = torch.stack([w[i, j] for j in range(n) for i in range(j + 1)])
    op = mr.Mix(packed, (n, side, side), packed=True)
    b = torch.randn(op.oshape, dtype=torch.complex64, generator=g)
    task = mr.LeastSquares(op, b, damp=0.15)
    m = w.cdouble().movedim(2, 0)
    rhs = m.mH @ b.cdouble().permute(2, 0, 1)
    reference = torch.linalg.solve(
        m.mH @ m + task.damp**2 * torch.eye(n, dtype=m.dtype), rhs
    ).permute(1, 2, 0)
    methods = ["auto", "cg", "lsqr", "lsmr"]
    rng = random.Random(259)
    times = {key: [] for key in methods}
    results = {}
    for trial in range(rounds + 1):
        rng.shuffle(methods)
        for key in methods:
            start = perf_counter_ns()
            result = mr.solve(task, method=key, iters=300, check=2)
            elapsed = perf_counter_ns() - start
            if trial:
                times[key].append(elapsed / 1e6)
            results[key] = result
    print("choice method precision median_ms iterations planned_B normal_rel image_rel")
    for key in times:
        out = results[key]
        summary = out.result
        print(
            key,
            summary.method,
            out.precision,
            round(median(times[key]), 3),
            summary.iterations,
            out.peak_planned_bytes,
            summary.normal_residual / summary.initial_normal_residual,
            float((out.x - reference).norm() / reference.norm()),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    benchmark()
