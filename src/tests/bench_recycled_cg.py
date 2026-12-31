"""Measure one six-acquisition CPU method and budget per Linux process."""

import argparse
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter

import mrlang as mr
import torch
from test_problem_jacobi import problem


def related():
    q = problem()
    axis = torch.linspace(-1, 1, 64)
    q2 = q.encoding(torch.exp(-9 * ((axis[:, None] - 0.2) ** 2 + axis**2)).cfloat())
    data = torch.stack(
        [q.data, q2, q.data + q2, 1j * q2, 0.3 * q.data - 0.1j * q2, -q.data]
    )
    return mr.LeastSquares(q.encoding, data, q.damp)


def measure(method, memory):
    torch.set_num_threads(1)
    start = perf_counter()
    p = related()
    setup = perf_counter() - start
    before = getrusage(RUSAGE_SELF).ru_maxrss
    times = []
    for _ in range(10):
        start = perf_counter()
        out = mr.solve_many(
            p,
            method=method,
            memory=memory,
            recycle=2 if method == "recycled_cg" else None,
            iters=300,
            check=1,
        )
        times.append(1000 * (perf_counter() - start))
        if not all(d.result.method == method and d.result.converged for d in out):
            raise RuntimeError("method changed or missed tolerance")
        products = sum(d.result.forward_calls + d.result.adjoint_calls for d in out)
        state = out[0].peak_planned_bytes
        del out
    print(
        f"{method} cap={memory} planned={state} products={products}"
        f" setup_ms={1000*setup:.2f} first_ms={times[0]:.2f}"
        f" median_ms={median(times[1:]):.2f} before_KiB={before}"
        f" peak_KiB={getrusage(RUSAGE_SELF).ru_maxrss}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("cg", "recycled_cg"))
    parser.add_argument("--memory", type=int)
    args = parser.parse_args()
    measure(args.method, args.memory)
