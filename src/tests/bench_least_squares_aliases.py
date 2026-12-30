"""One CPU process per solver and size for peak RSS and complete solve time."""

import argparse
import resource
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from test_precond import disc, smooth_maps


def measure(n, r, method, offset=0):
    if n <= 0 or r <= 0 or n % r or not 0 <= offset < r:
        raise ValueError("need a grid divisible by stride and an offset in [0, stride)")
    maps = smooth_maps(8, n, n)
    sampled = ((torch.arange(n) - n // 2) % r == offset).view(n, 1)
    a = (
        mr.Sampling(sampled, maps.shape)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps, (n, n))
    )
    rng = torch.Generator().manual_seed(259)
    data = a(disc(n))
    times, errors, counts = [], [], []
    damp = 0.1
    for i in range(8):
        b = data + 0.01 * torch.randn(data.shape, dtype=data.dtype, generator=rng)
        start = perf_counter_ns()
        out = mr.least_squares(a, b, method=method, damp=damp, tol=1e-5)
        elapsed = (perf_counter_ns() - start) / 1e6
        g = a.H(a(out.x) - b) + damp**2 * out.x
        error = float(g.cdouble().norm() / a.H(b).cdouble().norm())
        if not out.converged or not error <= 1e-5:
            raise AssertionError((method, i, error))
        if i:
            times.append(elapsed)
            errors.append(error)
            counts.append(out.iterations)
        del out, g
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(n, r, method, median(times), max(errors), median(counts), peak, offset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("direct", "cg", "lsmr", "lsqr"))
    parser.add_argument("size", type=int)
    parser.add_argument("stride", type=int)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    measure(args.size, args.stride, args.method, args.offset)
