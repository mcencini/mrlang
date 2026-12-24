"""Conjugate gradients on a stack of golden-angle spokes with a temporal basis:
one 2-D function for all slices against the volume's 3-D one (``--volume``).

    python bench/stack.py [--device cuda] [--volume] [--places N]

One variant a process, so that the peaks are its own.
"""

import argparse
import os
import time

import torch


def spokes(frames, slices, n, count):
    r = torch.linspace(-n / 2, n / 2 - 1, 2 * n)
    kz = (torch.arange(float(slices)) - slices // 2).repeat_interleave(count)
    kz = kz[:, None, None].expand(-1, 2 * n, 1)
    made = []
    for f in range(frames):
        turn = (torch.arange(count) + f * count) * 2.4
        plane = r[None, :, None] * torch.stack([turn.cos(), turn.sin()], -1)[:, None]
        made.append(torch.cat([plane.repeat(slices, 1, 1), kz], -1))
    return torch.stack(made)


class Peak:
    """MiB held, and held at most since ``start``: of the process, or of the card."""

    def __init__(self, device):
        self.card = device != "cpu"

    def now(self):
        if self.card:
            return torch.cuda.memory_allocated() / 2**20
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20

    def start(self):
        if self.card:
            torch.cuda.reset_peak_memory_stats()
        else:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
        self.at = self.now()

    def most(self):
        if self.card:
            return torch.cuda.max_memory_allocated() / 2**20 - self.at
        with open("/proc/self/status") as f:
            line = next(x for x in f if x.startswith("VmHWM"))
        return int(line.split()[1]) / 1024 - self.at


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--volume", action="store_true")
    p.add_argument("--places")
    p.add_argument("--shape", type=int, nargs=2, default=(64, 192), help="slices, n")
    p.add_argument("--coils", type=int, default=6)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--iters", type=int, default=10)
    a = p.parse_args()
    if a.places is not None:
        os.environ["MRLANG_PLACES"] = a.places
    import mrlang as mr

    wait = torch.cuda.synchronize if a.device != "cpu" else lambda: None
    (slices, n), g = a.shape, torch.Generator().manual_seed(1)
    basis = torch.linalg.qr(torch.randn(a.frames, a.rank, generator=g))[0].T
    shape = (a.coils, slices, n, n)
    maps = torch.randn(shape, dtype=torch.complex64, generator=g).to(a.device)
    traj = spokes(a.frames, slices, n, 24).to(a.device)
    peak = Peak(a.device)
    peak.start()
    since = time.perf_counter()
    whole = {"stack": False} if a.volume else {}
    N = mr.Sense(maps, traj=traj, basis=basis.to(a.device), **whole).N
    b = torch.randn(N.ishape, dtype=torch.complex64, generator=g).to(a.device)
    N(b)
    wait()
    setup, most = time.perf_counter() - since, peak.most()
    peak.start()
    times = []
    for _ in range(3):
        since = time.perf_counter()
        mr.cg(N, b, iters=a.iters, tol=0)
        wait()
        times.append(time.perf_counter() - since)
    print(
        "volume" if a.volume else f"stack, places {a.places}",
        f"{tuple(b.shape)}, {a.coils} coils, {a.device}:",
        f"setup {setup:.2f} s, {most:.0f} MiB;",
        f"CG {min(times) / a.iters * 1e3:.1f} ms an iteration, {peak.most():.0f} MiB",
    )


if __name__ == "__main__":
    main()
