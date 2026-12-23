"""A Gauss-Newton step's operator with a real encoding: ``J^H E^H E J`` for
a signal model behind a 3-D non-Cartesian encoding on temporal coefficients.

    python tests/bench_model_normal.py [cpu|cuda] [voxels per side] [coils]
        [--toeplitz sets|pairs|lines] [--budget 8G] [--rank 4]
        [--exact]

The operator as a whole, then the parts it runs as today: the Jacobian, the
encoding's normal operator, the Jacobian's adjoint.  Memory is read from the
driver, so that it counts the whole card; one configuration a process, or
PyTorch's cache of the one before is counted too.
"""

import argparse
import statistics
import threading
import time

import mrlang as mr
import torch

parser = argparse.ArgumentParser()
parser.add_argument("device", nargs="?", default="cpu")
parser.add_argument("side", nargs="?", type=int, default=24)
parser.add_argument("coils", nargs="?", type=int, default=4)
parser.add_argument("--toeplitz", default="")
parser.add_argument("--budget", default="")
parser.add_argument("--rank", type=int, default=4)
parser.add_argument("--exact", action="store_true", help="J in full precision")
args = parser.parse_args()

device = torch.device(args.device)
cuda = device.type == "cuda"
shape = (args.side,) * 3
FRAMES, MiB = 240, 2**20


def settle():
    if cuda:
        torch.cuda.synchronize()


def held():
    """MiB the whole card holds, whoever asked for them."""
    if not cuda:
        return 0.0
    free, total = torch.cuda.mem_get_info()
    return (total - free) / MiB


class HighWater:
    """The most the card held while this ran (``most``)."""

    def __enter__(self):
        self.most, self.stop = held(), threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def watch(self):
        while not self.stop.wait(0.002):
            self.most = max(self.most, held())

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.most = max(self.most, held())


def clear():
    settle()
    if cuda:
        torch.cuda.empty_cache()


def measure(title, op, x, repeats=9):
    clear()
    before = held()
    with HighWater() as water:
        for _ in range(3):
            op(x)
        settle()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        op(x)
        settle()
        times.append(1e3 * (time.perf_counter() - start))
    print(
        f"  {title:34s} {statistics.median(times):8.2f} ms "
        f"({min(times):.2f}-{max(times):.2f}), card at most {water.most:7.0f} MiB, "
        f"{water.most - before:6.0f} over what was held",
        flush=True,
    )


g = torch.Generator().manual_seed(0)


def between(a, b):
    return (a + (b - a) * torch.rand(shape, generator=g)).to(device)


def run():
    print(
        f"{torch.cuda.get_device_name() if cuda else mr.cpu_level()}, {shape}, ", end=""
    )
    print(f"{args.coils} coils, rank {args.rank}, T1, T2 and a complex amplitude")
    start = held()
    sequence = mr.MRF(60 * torch.rand(FRAMES, generator=g), 12.0, TI=20.0)
    # Real, as the leading singular vectors of a train on resonance are.
    curves = sequence(
        *(between(*b)[0].cpu().flatten() for b in ((300, 3000), (20, 300)))
    )
    rows = torch.cat([curves.real, curves.imag], 1)
    B = torch.linalg.svd(rows, full_matrices=False)[0][:, : args.rank].mT.contiguous()
    M = sequence.operator(
        shape,
        "T1",
        "T2",
        bounds={"T1": (100.0, 4000.0), "T2": (5.0, 500.0)},
        basis=B.to(torch.complex64).to(device),
    )
    per_frame = max(40 * args.side**2 // FRAMES, 1)
    traj = (torch.rand(FRAMES, per_frame, 3, generator=g) - 0.5) * args.side
    maps = torch.randn(args.coils, *shape, dtype=torch.complex64, generator=g)
    maps = (maps / maps.norm(dim=0)).to(device)
    how = {"toeplitz": args.toeplitz} if args.toeplitz else {}
    E = mr.Sense(maps, traj=traj.to(device), basis=B.to(device), **how)
    x = M.initial(1.0, T1=between(300, 3000), T2=between(20, 300))
    clear()
    print(f"  images, maps and samples: {held() - start:.0f} MiB")

    # What gauss_newton and irgnm keep, or the derivative as linearize gives it.
    J = M.linearize(x) if args.exact else M._approximate(x, None)[1]
    clear()
    if getattr(J, "factors", None):
        W = J.factors[0].weights
        size = W.numel() * W.element_size() / MiB
        print(f"  J is {tuple(W.shape)} {W.dtype}, {size:.0f} MiB")
    else:
        print("  J is not kept: the train is simulated at every application")
    began = time.perf_counter()
    with HighWater() as water:
        N = (E @ J).N
        N(x)
        settle()
    took = time.perf_counter() - began
    print(f"  made in {took:.1f} s, card at most {water.most:.0f} MiB")
    clear()
    print(f"  held between applications: {held():.0f} MiB")
    print("\n".join("  | " + line for line in N.plan().splitlines()))
    y = J(x)
    measure("J^H E^H E J", N, x)
    apart = E.N  # by itself: nothing of it is fused with the matrices
    measure("the same, one after the other", lambda x: J.H(apart(J(x))), x)
    a, b = N(x), J.H(apart(J(x)))
    print(f"  difference of the two: {float((a - b).norm() / b.norm()):.1e}")
    del a, b
    measure("J", J, x)
    measure("E^H E", E.N, y)
    measure("J^H", J.H, y)
    between_ = 2 * y.numel() * y.element_size() / MiB
    print(f"  the coefficient images before and after E^H E: {between_:.0f} MiB")


if args.budget:
    with mr.memory(budget=args.budget):
        run()
else:
    run()
