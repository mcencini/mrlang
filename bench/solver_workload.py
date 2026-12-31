"""Fresh Linux worker costs for a fixed complex temporal subspace solve."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch


def problem():
    gen = torch.Generator().manual_seed(259)
    w = torch.randn(12, 4, generator=gen, dtype=torch.complex64)
    b = torch.randn(12, 4096, generator=gen, dtype=w.dtype)
    q = torch.randn(4, 4096, generator=gen, dtype=w.dtype)
    return mr.LeastSquares(mr.Mix(w, (4, 4096)), b, 1.0), q, w


def worker(policy):
    start = perf_counter_ns()
    task, q, _ = problem()
    p = mr.load_solve_plan(task.encoding, policy)
    b = task.data.clone().requires_grad_()
    elapsed = []
    copies = []
    for i in range(6):
        before = perf_counter_ns()
        with torch.no_grad():
            b.copy_(task.data)
        ready = perf_counter_ns()
        x = p.solve(b).x
        (g,) = torch.autograd.grad(x, b, q)
        elapsed.append(perf_counter_ns() - (start if not i else ready))
        copies.append(ready - before)
        del x, g
    peak = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    return dict(
        peak_bytes=peak,
        setup_ns=max(0, elapsed[0] - copies[0] - median(elapsed[1:])),
        move_bytes=b.nbytes,
        bandwidth=b.nbytes * 10**9 // median(copies[1:]),
    )


def compare():
    task, q, w = problem()
    w = w.cdouble()
    inv = torch.linalg.solve(w.mH @ w + torch.eye(4), w.mH)
    ref = inv @ task.data.cdouble()
    p = mr.tune_solve(
        task, cotangent=q, rounds=5, check=1, references=[ref], max_image_error=1e-4
    )
    seen = {}

    def measure(policy):
        t = policy.selected
        if t not in seen:
            raw = subprocess.check_output(
                [sys.executable, "-m", "bench.solver_workload", "worker"],
                input=json.dumps(policy.export()),
                text=True,
            )
            seen[t] = mr.SolveCosts(**json.loads(raw))
        return seen[t]

    def run(n, budget, risk):
        fit = p.for_workload(n, budget=budget, risk=risk, measure=measure)
        b = task.data.detach().requires_grad_()
        x = fit.solve(b).x
        (g,) = torch.autograd.grad(x, b, q)
        for actual, expected in ((x, ref), (g, inv.mH @ q.cdouble())):
            if (actual.cdouble() - expected).norm() > 1e-4 * expected.norm():
                raise ArithmeticError("failed independent reference")
        return dict(
            n=n,
            budget=budget,
            risk=risk,
            choice=p.trials.index(fit.selected),
            forecast=fit.estimate.expected_ns,
            worst=fit.estimate.worst_sample_ns,
        )

    rows = [run(1, 2**30, "mean")]
    for budget in (2**30, min(c.peak_bytes for c in seen.values())):
        for risk in ("mean", "worst"):
            rows.append(run(100, budget, risk))
    return dict(
        calibration_ns=p.tuning_ns,
        rows=rows,
        policies=[
            dict(
                id=p.trials.index(t),
                method=t.method,
                precision=t.precision,
                times=t.times_ns,
                solver=t.peak_planned_bytes,
                **vars(c),
            )
            for t, c in seen.items()
        ],
    )


if __name__ == "__main__":
    print(json.dumps(worker(json.load(sys.stdin)) if len(sys.argv) > 1 else compare()))
