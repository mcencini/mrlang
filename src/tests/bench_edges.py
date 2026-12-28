"""ADMM with total variation whose weight differs from voxel to voxel, against one:
``python bench_edges.py [cpu|cuda] [z y x]``.  Milliseconds an iteration, and MiB at the
peak of a solve beyond its operator, data and factors."""

import sys
import threading
import time

import mrlang as mr
import torch

kind = sys.argv[1] if len(sys.argv) > 1 else "cpu"
shape = tuple(map(int, sys.argv[2:5])) or (160, 192, 192)
cuda, MiB = kind == "cuda", 2**20
g = torch.Generator(device=kind).manual_seed(0)


def now():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


def peak(run):
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        run()
        return (torch.cuda.max_memory_allocated() - before) / MiB
    most, before, done = [0], now(), threading.Event()

    def look():
        while not done.wait(0.002):
            most[0] = max(most[0], now())

    looks = threading.Thread(target=look)
    looks.start()
    run()
    done.set()
    looks.join()
    return (max(most[0], now()) - before) / MiB


def seconds(run):
    if cuda:
        torch.cuda.synchronize()
    t = time.perf_counter()
    run()
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - t


b = torch.randn(shape, dtype=torch.complex64, device=kind, generator=g)
lines = torch.rand(*shape[:2], 1, device=kind, generator=g) < 0.4
A = mr.Sampling(lines.float(), shape) @ mr.FFT(shape, axes=(0, 1, 2))
one, each = (torch.rand(*s, *shape, device=kind, generator=g) for s in ((), (3,)))
cases = {
    "one weight": {},
    "yes or no a voxel": {"where": one > 0.3},
    "a factor a voxel": {"where": one},
    "one weight, directions apart": {"isotropic": False},
    "yes or no a direction": {"where": each > 0.3, "isotropic": False},
}
print(f"{'x'.join(map(str, shape))} on {kind}")
for real in (False, True):
    phase = mr.RealImage(torch.ones(shape, device=kind) + 0j, shape)
    N, y = ((A @ phase).N, b.real + 0j) if real else (A.N, b)
    for name, how in cases.items():
        prior = mr.priors.TotalVariation((0, 1, 2), 0.1, **how)

        def solve(n, N=N, y=y, prior=prior):
            mr.admm(N, y, prior, rho=1.0, iters=n, cg_iters=4)

        solve(1)
        most = peak(lambda: solve(2))  # noqa: B023  (called at once)
        few = min(seconds(lambda: solve(2)) for _ in range(3))  # noqa: B023
        many = min(seconds(lambda: solve(12)) for _ in range(3))  # noqa: B023
        what = f"{'real' if real else 'complex'}, {name}"
        print(f"  {what:40s} {(many - few) * 100:8.1f} ms {most:8.0f} MiB", flush=True)
