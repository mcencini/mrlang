"""Frames with samplings of their own: a solve of all at once (``--places 0``) or
of one after another (src/mrlang/_items.py).

    python bench/items.py cartesian 128 --frames 16 --solve cg [--device cuda]

One variant a process, so that the peaks are its own.  The first run, with its
plans, is not timed.
"""

import argparse
import os
import time

import torch
from stack import Peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scan", choices=("cartesian", "radial", "planes"))
    p.add_argument("n", type=int)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--coils", type=int, default=4)
    p.add_argument("--solve", choices=("cg", "fista", "admm"), default="cg")
    p.add_argument("--device", default="cpu")
    p.add_argument("--places")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.places is not None:
        os.environ["MRLANG_PLACES"] = a.places
    import mrlang as mr
    from mrlang import priors

    n, g = a.n, torch.Generator().manual_seed(0)
    space = (n,) * (2 if a.scan == "planes" else 3)
    maps = torch.randn(a.coils, *space, dtype=torch.complex64, generator=g)
    maps = maps.to(a.device) / a.coils**0.5
    if a.scan == "radial":
        traj = (torch.rand(a.frames, 60 * n, 3, generator=g) - 0.5) * n
        how = {"traj": traj.to(a.device), "basis": (None,), "toeplitz": True}
    else:
        last = (n,) if a.scan == "planes" else (n, 1)
        mask = (torch.rand(a.frames, n, *last, generator=g) < 0.3).float()
        how = {"mask": mask.to(a.device), "image_shape": (a.frames, *space)}
    N = mr.Sense(maps, **how).N
    b = torch.randn(a.frames, *space, dtype=torch.complex64, generator=g)
    b = N(b.to(a.device))
    b /= b.abs().max()
    wavelet = priors.Wavelet(tuple(range(-len(space), 0)), 0.01)
    joint = priors.L1(0.01, joint_axes=(0,))

    def solve():
        if a.solve == "cg":
            return mr.cg(N, b, iters=10)
        if a.solve == "fista":
            return mr.fista(N, b, wavelet, iters=10, step=0.1)
        return mr.admm(N, b, joint, rho=1.0, iters=2, cg_iters=5)

    peak, best = Peak(a.device), float("inf")
    with torch.no_grad():
        for i in range(1 + a.repeats):
            peak.start()
            began = time.perf_counter()
            x = solve()
            if a.device != "cpu":
                torch.cuda.synchronize()
            if i:
                best = min(best, time.perf_counter() - began)
            most = peak.most()
            del x
    places = "default" if a.places is None else a.places
    print(
        f"{a.scan} {a.frames} x {space}, {a.coils} coils, {a.solve}, places {places}: "
        f"{best * 1e3:.0f} ms, {most:.0f} MiB"
    )


if __name__ == "__main__":
    main()
