"""Rotate complete solves on shared data or isolate a method for peak RSS."""

import argparse
import resource
from statistics import median
from time import perf_counter_ns, process_time_ns

import mrlang as mr
import torch
from test_precond import disc, smooth_maps

METHODS = ("direct", "cg", "lsqr", "lsmr")


def measure(n, r, method, offset=0, second_stride=1, second_offset=0, weighted=False):
    def lines(stride, first):
        if n <= 0 or stride <= 0 or n % stride or not 0 <= first < stride:
            raise ValueError("need a divisible grid and an offset in [0, stride)")
        return (torch.arange(n) - n // 2) % stride == first

    maps = smooth_maps(8, n, n)
    sampled = lines(r, offset).view(n, 1)
    if second_stride != 1 or second_offset:
        sampled = sampled & lines(second_stride, second_offset)
    if weighted:
        gain = torch.arange(9, 17).view(-1, 1, 1) / 16
        phase = torch.tensor([1, 1j, -1, -1j])[torch.arange(n) % 4]
        weight = mr.Diagonal(sampled * gain * phase, maps.shape)
    else:
        weight = mr.Sampling(sampled, maps.shape)
    a = weight @ mr.FFT(maps.shape, (1, 2)) @ mr.Coils(maps, (n, n))
    rng = torch.Generator().manual_seed(259)
    data = a(disc(n))
    damp = 0.1
    paired = method in ("paired", "tuned")
    order = METHODS if paired else (method,)
    if method == "tuned":
        plan = mr.tune_least_squares(
            a, data, damp=damp, tol=1e-5, allow_normal=True, rounds=8
        )
        print("selected", plan.method, "calibration_ms", plan.tuning_ns / 1e6)
        order = ("auto", "tuned")
    samples = {name: [] for name in order}
    for i in range(9 if paired else 8):
        b = data + 0.01 * torch.randn(data.shape, dtype=data.dtype, generator=rng)
        initial = a.H(b).cdouble().norm()
        for name in order:
            cpu = process_time_ns()
            start = perf_counter_ns()
            out = (
                plan.solve(b)
                if name == "tuned"
                else mr.least_squares(
                    a, b, method=name, damp=damp, tol=1e-5, allow_normal=name == "auto"
                )
            )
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
    parser.add_argument("method", choices=(*METHODS, "paired", "tuned"))
    parser.add_argument("size", type=int)
    parser.add_argument("stride", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--second-stride", type=int, default=1)
    parser.add_argument("--second-offset", type=int, default=0)
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    measure(
        args.size,
        args.stride,
        args.method,
        args.offset,
        args.second_stride,
        args.second_offset,
        args.weighted,
    )
