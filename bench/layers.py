"""Proximal steps as layers of an unrolled network: time and memory of eight.

    python bench/layers.py [cpu|cuda] [n]

On a card the memory is the peak above what the operator and the data hold; on
the CPU the images that are kept for the gradient, per step.  ``eager`` runs the same
steps with every operation done by PyTorch (``block.native = False``).
"""

import gc
import sys
import time

import mrlang as mr
import torch

STEPS = 8
P = mr.priors


def problem(shape, coils, device):
    torch.manual_seed(0)
    axes = [torch.linspace(-1, 1, n) for n in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    maps = []
    for c in range(coils):
        centre = 0.5 * torch.randn(len(shape), *[1] * len(shape))
        size = torch.exp(-(grid - centre).square().sum(0))
        maps.append(torch.polar(size, c * grid[0]))
    maps = torch.stack(maps)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(shape) < 0.4).float()
    A = mr.Sense(maps.to(device), mask=mask.to(device))
    x = (grid.abs().amax(0) < 0.6).to(torch.complex64)
    return A, A.H(A(x.to(device)))


def best(f, device, repeats=7):
    f()
    least = 1e9
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        if device == "cuda":
            torch.cuda.synchronize()
        least = min(least, time.perf_counter() - t)
    return 1e3 * least


def memory(train, b, device):
    if device == "cuda":
        gc.collect()  # what a call before left must not count as held
        torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated()
        train()
        return f"{(torch.cuda.max_memory_allocated() - held) / 2**20:8.1f} MiB"
    kept = {}

    def pack(t):
        kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        train()
    images = sum(kept.values()) / (b.numel() * b.element_size() * STEPS)
    return f"{images:5.2f} images"


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    for shape, coils in (((2 * n, 2 * n), 8), ((n, n, n), 4)):
        A, b = problem(shape, coils, device)
        N, axes = A.N, tuple(range(-len(shape), 0))
        solve = {"cg_iters": 5, "cg_tol": 0.0}
        kinds = {
            "ist, L1": lambda: mr.ISTBlock(P.L1(0.01)),
            "fista, L1": lambda: mr.FISTABlock(P.L1(0.01)),
            "admm, L1": lambda solve=solve: mr.ADMMBlock(P.L1(0.01), **solve),
            "admm, TV": lambda axes=axes, solve=solve: mr.ADMMBlock(
                P.TotalVariation(axes, 0.01), **solve
            ),
            "admm, TGV": lambda axes=axes, solve=solve: mr.ADMMBlock(
                P.TotalGeneralizedVariation(axes, 0.01), **solve
            ),
            "pridu, TGV": lambda axes=axes: mr.PRIDUBlock(
                P.TotalGeneralizedVariation(axes, 0.01), eigen=False, step=0.1
            ),
            "pridu, TV": lambda axes=axes: mr.PRIDUBlock(
                P.TotalVariation(axes, 0.01), eigen=False, step=0.1
            ),
        }
        one = best(lambda N=N, b=b: N(b), device)
        print(f"{shape}, {coils} coils, A.N {one:.2f} ms", flush=True)
        for name, make in kinds.items():
            for native in (True, False):
                block = make()
                block.native = native
                net = mr.Unrolled(block, STEPS)

                def forward(net=net, N=N, b=b):
                    with torch.no_grad():
                        return net(N, b)

                def train(net=net, N=N, b=b):
                    x = b.clone().requires_grad_()
                    net(N, x).abs().square().sum().backward()

                print(
                    f"  {name:10s} {'C++  ' if native else 'eager'}"
                    f" forward {best(forward, device):8.2f} ms"
                    f"  training {best(train, device):8.2f} ms"
                    f"  {memory(train, b, device)}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
