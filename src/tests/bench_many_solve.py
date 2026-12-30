"""One fixed-encoding sequence against repeated mr.solve calls on CPU."""

import statistics
import time

import mrlang as mr
import torch


def benchmark(n, rng):
    w = torch.randn(10, 6, 16, 16, generator=rng, dtype=torch.complex64)
    a = mr.Mix(w, (6, 16, 16))
    b = torch.randn(n, *a.oshape, generator=rng, dtype=w.dtype)
    times = [[], []]
    for i in range(10):
        for j in (i % 2, 1 - i % 2):
            t = time.perf_counter()
            fit = (
                mr.solve_many(mr.LeastSquares(a, b, 3), memory="4MiB")
                if j
                else tuple(mr.solve(mr.LeastSquares(a, v, 3), memory="4MiB") for v in b)
            )
            ms = 1000 * (time.perf_counter() - t)
            if i >= 2:
                times[j].append(ms)
            if i == 9:
                x = torch.stack([r.x for r in fit]).cdouble()
                m = w.cdouble()
                r = torch.einsum("mnij,bnij->bmij", m, x) - b

                def adjoint(y, m=m):
                    return torch.einsum("mnij,bmij->bnij", m.conj(), y)

                g = (adjoint(r) + 9 * x).flatten(1).norm(dim=1)
                relative = g / adjoint(b.cdouble()).flatten(1).norm(dim=1)
                if not bool((relative <= 1e-5).all()):
                    raise FloatingPointError("independent residual failure")
                print(
                    n,
                    "many" if j else "loop",
                    statistics.median(times[j]),
                    fit[0].result.reason,
                    fit[0].tile,
                    fit[0].peak_planned_bytes,
                    float(relative.max()),
                )
    print("faster pairs", sum(new < old for old, new in zip(*times, strict=True)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(259)
    for count in (1, 4, 12):
        benchmark(count, rng)
