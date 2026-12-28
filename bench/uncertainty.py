"""The noise of whole programs: ``mrlang.uncertainty`` against running them again.

    python bench/uncertainty.py echoes once
    python bench/uncertainty.py echoes probes --draws 50
    python bench/uncertainty.py joint replicas --draws 50 --device cuda --budget 8GB
    python bench/uncertainty.py unrolled region --size 384

``echoes``: CG for each echo, then a fit of R2; ``joint``: the same maps straight from
the samples, by Gauss-Newton; ``unrolled``: 10 steps of ADMM with total variation.
``once`` is the program alone; ``probes`` and ``replicas`` make the maps' standard
deviations; ``region`` that of a mean over 32 x 32 voxels, by its gradient.

One case per process, the first run left out.  The memory is what the run adds at its
peak to what was held before, in MiB: on a card PyTorch's count, else of the process.
``--save`` keeps the standard deviations, to be compared: ``--against`` a file of these.
"""

import argparse
import contextlib
import ctypes
import gc
import threading
import time

import mrlang as mr
import torch
from mrlang.uncertainty import Noisy, covariance, replicas


def scan(n: int, coils: int, echoes: int, device: str):
    """Smooth maps around an ellipse, every second line and the middle ones."""
    axis = torch.linspace(-1, 1, n, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angles = torch.arange(coils, device=device) * 2 * torch.pi / coils
    a, b = angles.sin()[:, None, None], angles.cos()[:, None, None]
    maps = torch.exp(-((y - a) ** 2) - (x - b) ** 2 + 1j * angles[:, None, None] * x)
    mask = torch.zeros(n, n, device=device)
    mask[::2] = mask[n // 2 - 16 : n // 2 + 16] = 1
    TE = torch.arange(1, echoes + 1, device=device) * 0.01
    # A little signal everywhere, for a fit to have an answer.
    size = 0.05 + 0.95 * (y**2 + x**2 < 0.7)
    return maps.to(torch.complex64), mask, TE, size, 20 + 15 * x * y


def programs(which: str, n: int, coils: int, echoes: int, device: str):
    maps, mask, TE, size, rate = scan(n, coils, echoes, device)
    if which == "unrolled":
        A = mr.Sense(maps, mask=mask)
        prior = mr.priors.TotalVariation((-2, -1), 1e-3)
        net = mr.Unrolled([mr.ADMMBlock(prior, rho=0.1) for _ in range(10)])
        return A(size + 0j), lambda y: net(A.N, A.H(y)).real
    how = {"field": False, "fat": None, "scale": {"R2": 20.0}}
    M = mr.MultiEcho(TE, (n, n), **how)
    E = mr.Sense(maps, (echoes, n, n), mask=mask)
    y = (E @ M)(M.initial(R2=rate, water=size))
    start = M.initial(R2=20.0, water=0.5)

    def fit(F, data, **how):
        found = mr.gauss_newton(F, data, start, iters=10, **how)
        return found[0].real, found[1].real

    if which == "joint":
        return y, lambda y: fit(E @ M, y, cg_iters=100, lam=1e-2)

    def apart(y):
        images = mr.cg(E.N, E.H(y), lam=1e-3, iters=30, tol=1e-5)
        return fit(M, images, cg_iters=10, lam=1e-2)

    return y, apart


class Peak:
    """The memory that is added within, in MiB."""

    def __init__(self, device: str) -> None:
        self.cuda = device != "cpu"

    def _now(self) -> int:
        if self.cuda:
            return torch.cuda.memory_allocated()
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * 4096

    def _watch(self) -> None:
        while not self.done:
            self.most = max(self.most, self._now())
            time.sleep(0.002)

    def __enter__(self):
        gc.collect()
        with contextlib.suppress(OSError, AttributeError):  # of glibc
            ctypes.CDLL(None).malloc_trim(0)  # what the first run gave back
        self.first = self.most = self._now()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        else:
            self.done = False
            self.thread = threading.Thread(target=self._watch)
            self.thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.start
        if self.cuda:
            self.most = torch.cuda.max_memory_allocated()
        else:
            self.done = True
            self.thread.join()
        self.added = (self.most - self.first) / 2**20


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("program", choices=["echoes", "joint", "unrolled"])
    p.add_argument("way", choices=["once", "probes", "replicas", "region"])
    p.add_argument("--draws", type=int, default=50)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--echoes", type=int, default=8)
    p.add_argument("--std", type=float, default=2e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--budget", help="of mr.memory, such as 8GB")
    p.add_argument("--save")
    p.add_argument("--against")
    a = p.parse_args()

    y, program = programs(a.program, a.size, a.coils, a.echoes, a.device)
    # Data as they are measured: a derivative is one at an image with noise.
    y = y + Noisy(y, a.std).draw(1, 0, 0)
    noise, middle = Noisy(y, a.std), slice(a.size // 2 - 16, a.size // 2 + 16)

    def region(y):
        made = program(y)
        made = made if isinstance(made, tuple) else (made,)
        return tuple(m[middle, middle].mean() for m in made)

    budget = mr.memory(budget=a.budget) if a.budget else contextlib.nullcontext()
    with budget:
        with torch.no_grad():
            program(y)
        with Peak(a.device) as peak:
            if a.way == "once":
                with torch.no_grad():
                    found = program(y)
            elif a.way == "probes":
                how = {"probes": a.draws, "method": "probes", "check": True}
                found = covariance(program, noise, **how)
            elif a.way == "replicas":
                found = replicas(program, noise, count=a.draws)
            else:
                found = covariance(region, noise, check=False)
    print(
        f"{a.program} {a.way} {a.device} {a.size}^2, {a.coils} coils, "
        f"{a.budget or 'no'} budget: {peak.seconds:.2f} s, {peak.added:.0f} MiB",
        flush=True,
    )
    if a.way == "once":
        return
    std = found.maps.clamp(min=0).sqrt().cpu()
    if found.linearity:
        print("  linearity", *(f"{v:.2f}" for v in found.linearity))
    print("  median standard deviations", *(f"{float(s.median()):.3e}" for s in std))
    if a.save:
        torch.save(std, a.save)
    if a.against:
        ratio = std / torch.load(a.against)
        for r in ratio:
            low, mid, high = (float(r.quantile(q)) for q in (0.05, 0.5, 0.95))
            print(f"  ratio {mid:.3f}, 5 to 95 % of voxels {low:.2f} to {high:.2f}")


if __name__ == "__main__":
    main()
