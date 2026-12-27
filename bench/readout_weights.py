"""One process per way: Cartesian readout weights, setup, normal and CG.

Run the explicit way first (--save), then the carried way (--compare).
Peak memory includes the resident operands, with both PyTorch's and the
driver's card peaks; the latter is sampled as in tests/card_memory.py.
"""

import argparse
import pathlib
import sys
import time

import torch

import mrlang as mr
from mrlang._autograd import live
from mrlang._sampled import Sampled

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src/tests"))
from card_memory import host_peak, peak  # noqa: E402


def measure(label, device, f):
    result = []
    elapsed = []

    def call():
        start = time.perf_counter()
        result.append(f())
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)

    if device == "cuda":
        torch.cuda.synchronize()
        from mrlang._runtime import release_scratch

        release_scratch("cuda")
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated() / 2**20
        free, total = torch.cuda.mem_get_info()
        tensor, driver = peak(call)
        print(
            f"{label}: {elapsed[0]:.6f} s, peak tensor {before + tensor:.2f} MiB "
            f"(+{tensor:.2f}), card {(total - free) / 2**20 + driver:.2f} MiB "
            f"(+{driver:.2f})",
            flush=True,
        )
    else:
        status = pathlib.Path("/proc/self/status")
        before = (
            next(
                int(s.split()[1])
                for s in status.read_text().splitlines()
                if s.startswith("VmRSS:")
            )
            / 1024
        )
        added = host_peak(call)
        print(
            f"{label}: {elapsed[0]:.6f} s, peak RSS {before + added:.2f} MiB "
            f"(+{added:.2f})",
            flush=True,
        )
    return result[0]


def explicit(self, weights):
    """The previous CarryWeights admission: constant along the readout."""
    w = self._between(weights)
    return not live(self) and w is not None and w.dim() == len(self._entries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--way", choices=("explicit", "carried"), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--depth", type=int, default=0, help="0 for 2D; otherwise 3D")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--budget")
    p.add_argument("--save")
    p.add_argument("--compare")
    a = p.parse_args()
    if a.way == "explicit":
        Sampled._takes = explicit
    g = torch.Generator().manual_seed(151)

    spatial = ((a.depth,) if a.depth else ()) + (a.size, a.size)
    phase = spatial[:-1]
    places = 1
    for n in phase:
        places *= n
    frames = max(12, 2 * a.rank) if a.rank > 1 else 1
    count = max(1, places // 2)
    flat = torch.randint(places, (frames, count), generator=g)
    at = torch.stack(torch.unravel_index(flat, phase), -1)
    if a.rank == 1:
        at, basis = at[0], None
    else:
        basis = torch.linalg.qr(torch.randn(frames, a.rank, generator=g))[0].T
        basis = basis.contiguous().to(a.device)
    maps = torch.randn(a.coils, *spatial, dtype=torch.complex64, generator=g)
    maps /= maps.abs().square().sum(0).sqrt()
    maps = maps.to(a.device)
    with torch.no_grad(), mr.memory(budget=a.budget):
        A = mr.Sense(maps, positions=at.to(a.device), basis=basis)
        # Nonconstant along the readout, plus frame and acquired-line weights.
        w = (0.25 + torch.rand(*at.shape[:-1], a.size, generator=g)).sqrt()
        E = mr.Diagonal(w.to(a.device), A.oshape) @ A
        x = torch.randn(*A.ishape, dtype=torch.complex64, generator=g).to(a.device)
        N = measure("setup", a.device, lambda: E.N)
        print(N.explain() if hasattr(N, "explain") else repr(N), flush=True)
        b = measure("first normal", a.device, lambda: N(x))
        # Same already-created N and x; measure steady-state execution separately.
        y = measure("normal", a.device, lambda: N(x))
        solved = measure("CG", a.device, lambda: mr.cg(N, b, lam=0.01, iters=a.iters))
        if a.save:
            torch.save((y.cpu(), solved.cpu()), a.save)
        if a.compare:
            ref = torch.load(a.compare, map_location="cpu", weights_only=True)
            for label, got, want in zip(
                ("normal", "CG"), (y, solved), ref, strict=True
            ):
                error = (got.cpu() - want).norm() / want.norm().clamp_min(1e-12)
                print(f"{label} relative difference {float(error):.3g}")


if __name__ == "__main__":
    main()
