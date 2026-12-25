"""Adam: ``mr.adam`` against ``torch.optim.Adam``, also its fused update.

    python bench/descent.py update            # the update alone, by size
    python bench/descent.py image 128 4       # 1/2 ||A x - y||^2, 3-D Cartesian SENSE
    python bench/descent.py image 128 4 --device cuda --who misfit

``image`` runs one of: ``torch`` and ``fused``, PyTorch's optimizers on a loss that
applies mrlang's operator; ``normal``, the fused one on ``1/2 <x, N x> - <x, b>``, whose
gradient takes no data; ``loss``, the first loss in ``mr.adam``; ``misfit``,
``mr.Misfit``.  One case per process.  The memory is what the run adds at its peak to
what was held before, in MiB.
"""

import argparse
import gc
import os
import subprocess
import sys
import time

import mrlang as mr
import torch


def torch_adam(loss, x0, iters, step, fused):
    x = x0.clone().requires_grad_()
    if fused and x.is_complex():  # PyTorch fuses real numbers only
        x, inner = torch.view_as_real(x0).clone().requires_grad_(), loss
        loss = lambda x: inner(torch.view_as_complex(x))  # noqa: E731
    kind = {"fused": True} if fused else {"foreach": False}
    optimizer = torch.optim.Adam([x], lr=step, **kind)
    for _ in range(iters):
        optimizer.zero_grad()
        loss(x).backward()
        optimizer.step()
    x = x.detach()
    return x if x.is_complex() or not x0.is_complex() else torch.view_as_complex(x)


WHO = "torch", "fused", "normal", "loss", "misfit"


class Peak:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            self.before = torch.cuda.memory_allocated()
        else:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            self.before = self._of("VmRSS")
        return self

    @staticmethod
    def _of(name):
        with open("/proc/self/status") as f:
            return next(int(v.split()[1]) for v in f if v.startswith(name)) << 10

    def __exit__(self, *_):
        cuda = self.device.type == "cuda"
        peak = torch.cuda.max_memory_allocated() if cuda else self._of("VmHWM")
        self.mib = (peak - self.before) / 2**20


def update(n, device):
    x0, kept = torch.randn(n, device=device), torch.randn(n, device=device)
    count = max(5, min(3000, 20_000_000 // n))

    class Loss(torch.autograd.Function):  # one that costs next to nothing
        @staticmethod
        def forward(ctx, x):
            return x.new_zeros(())

        @staticmethod
        def backward(ctx, g):
            return kept

    def timed(run):
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            run()
            if device.type == "cuda":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return best / count * 1e6

    def nothing():
        x = x0.clone().requires_grad_()
        for _ in range(count):
            torch.autograd.grad(Loss.apply(x), x)

    call = timed(nothing)
    rows = [
        timed(lambda: torch_adam(Loss.apply, x0, count, 1e-3, False)),
        timed(lambda: torch_adam(Loss.apply, x0, count, 1e-3, True)),
        timed(lambda: mr.adam(Loss.apply, x0, iters=count)),
    ]
    print(f"{n:>9}", *(f"{r - call:10.1f}" for r in rows), flush=True)


def image(n, coils, device, who, iters):
    from solves import problem

    A, b = problem(n, coils, device)
    y = A((b / b.abs().max()).contiguous())
    # Without noise Adam blows the rounding of a gradient that is zero up.
    y += 0.05 * y.abs().max() * torch.randn_like(y) * (y != 0)
    x0 = torch.zeros_like(b)
    del b
    loss = mr.Misfit(A, y)
    N, b = A.N, A.H(y)

    class Quadratic(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            g = N(x)
            value = 0.5 * torch.vdot(x.ravel(), g.ravel()).real
            ctx.g = g.sub_(b)
            return value - torch.vdot(x.ravel(), b.ravel()).real

        @staticmethod
        def backward(ctx, one):
            return ctx.g

    run = {
        "normal": lambda i: torch_adam(Quadratic.apply, x0, i, 0.02, True),
        "torch": lambda i: torch_adam(loss, x0, i, 0.02, False),
        "fused": lambda i: torch_adam(loss, x0, i, 0.02, True),
        "loss": lambda i: mr.adam(lambda x: loss(x), x0, iters=i, step=0.02),
        "misfit": lambda i: mr.adam(loss, x0, iters=i, step=0.02),
    }[who]
    run(2)  # plans
    with Peak(device) as peak:
        run(3)
    start = time.perf_counter()
    x = run(iters)
    value = float(loss(x))  # waits for a card
    each = (time.perf_counter() - start) / iters
    print(
        f"{who:8} {each * 1e3:9.1f} ms an iteration {peak.mib:8.0f} MiB"
        f"   objective {value:.6g}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["update", "image"])
    p.add_argument("n", type=int, nargs="?", default=128)
    p.add_argument("coils", type=int, nargs="?", default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--who", choices=WHO)
    a = p.parse_args()
    if a.case == "update":
        print("us an update, `x` and `g` given: PyTorch, fused, mr.adam")
        for n in (8, 1000, 100_000, 10_000_000):
            update(n, torch.device(a.device))
    elif a.who:
        image(a.n, a.coils, torch.device(a.device), a.who, a.iters)
    else:
        # So that glibc gives blocks back, and the peak is that of the arrays.
        env = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "1048576"}
        for who in WHO:
            subprocess.run(
                [sys.executable, *sys.argv, "--who", who], check=True, env=env
            )
