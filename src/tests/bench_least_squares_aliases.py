"""Rotate complete solves on shared data or isolate a method for peak RSS."""

import argparse
import resource
from statistics import median
from time import perf_counter_ns, process_time_ns

import mrlang as mr
import torch
from test_precond import disc, smooth_maps

METHODS = ("direct", "cg", "lsqr", "lsmr")


def measure(n, r, method, offset=0, second_stride=1, second_offset=0):
    def lines(stride, first):
        if n <= 0 or stride <= 0 or n % stride or not 0 <= first < stride:
            raise ValueError("need a divisible grid and an offset in [0, stride)")
        return (torch.arange(n) - n // 2) % stride == first

    maps = smooth_maps(8, n, n)
    sampled = lines(r, offset).view(n, 1)
    if second_stride != 1 or second_offset:
        sampled = sampled & lines(second_stride, second_offset)
    a = (
        mr.Sampling(sampled, maps.shape)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps, (n, n))
    )
    rng = torch.Generator().manual_seed(259)
    data = a(disc(n))
    paired = method == "paired"
    order = METHODS if paired else (method,)
    samples = {name: [] for name in order}
    damp = 0.1
    for i in range(9 if paired else 8):
        b = data + 0.01 * torch.randn(data.shape, dtype=data.dtype, generator=rng)
        initial = a.H(b).cdouble().norm()
        for name in order:
            cpu = process_time_ns()
            start = perf_counter_ns()
            out = mr.least_squares(a, b, method=name, damp=damp, tol=1e-5)
            elapsed = (perf_counter_ns() - start) / 1e6
            work = (process_time_ns() - cpu) / 1e6
            g = a.H(a(out.x) - b) + damp**2 * out.x
            error = float(g.cdouble().norm() / initial)
            if not out.converged or not error <= 1e-5:
                raise AssertionError((name, i, error))
            if i:
                samples[name].append((elapsed, work, error, out.iterations))
            del out, g
        order = order[1:] + order[:1]
    if paired:
        # Peak RSS is process-wide. Only attribute it in the single-method run.
        for name, rows in samples.items():
            wall, cpu_ms, errors, counts = zip(*rows, strict=True)
            print(name, median(wall), median(cpu_ms), max(errors), median(counts))
        return
    times, _, errors, counts = zip(*samples[method], strict=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    extra = (second_stride, second_offset) if second_stride != 1 else ()
    print(
        n, r, method, median(times), max(errors), median(counts), peak, offset, *extra
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=(*METHODS, "paired"))
    parser.add_argument("size", type=int)
    parser.add_argument("stride", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--second-stride", type=int, default=1)
    parser.add_argument("--second-offset", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    measure(
        args.size,
        args.stride,
        args.method,
        args.offset,
        args.second_stride,
        args.second_offset,
    )
