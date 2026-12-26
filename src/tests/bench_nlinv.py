"""Coils from the data to the images: ``tools.nlinv``, then a 3-D subspace
reconstruction in which every coil map stays a small k-space kernel.

Radial spokes in all directions, 200 frames after an inversion, 4 coefficients
(the user's choice, as in Deli-CS), data simulated by ``mr.Sense`` with known
maps.  NLINV takes the k-space centre of the later frames, whose contrast
hardly changes.  Each program runs by itself and prints its time and the peak
memory beyond what it started with::

    python bench_nlinv.py FOLDER data [N] [COILS] [SPOKES a frame]
    python bench_nlinv.py FOLDER coils [cpu|cuda]
    python bench_nlinv.py FOLDER bart
    python bench_nlinv.py FOLDER images kernels|maps|truth [cpu|cuda] [8G]
    python bench_nlinv.py FOLDER compare
"""

import math
import os
import resource
import sys
import time

import mrlang as mr
import torch
from bench_bart_t1 import bart, limited, read, write
from mrlang import tools

FRAMES, RANK, STEPS = 200, 4, 10
#: Newton steps of NLINV: BART's 8 leave 3-D maps far from their end (16 % off the
#: truth at 64^3 and 8 coils; 12 steps 3.6 %, 16 steps 0.7 %).
NEWTON = 14


def scene(n: int, coils: int):
    """Tissue images ``(3, n, n, n)``, their signals, and smooth maps."""
    g = torch.Generator().manual_seed(1)
    x = torch.linspace(-1, 1, n)
    z, y, x = torch.meshgrid(x, x, x, indexing="ij")

    def ball(at, size):
        r = [(u - c) / s for u, c, s in zip((z, y, x), at, size, strict=True)]
        return (sum(q * q for q in r) < 1).float()

    head = ball((0, 0, 0), (0.85, 0.7, 0.65))
    inner = ball((0.05, 0, 0), (0.6, 0.5, 0.45))
    spots = ball((0.1, 0.2, 0.15), (0.15, 0.2, 0.1)) + ball((-0.3, -0.2, 0), (0.1,) * 3)
    tissue = torch.stack([head - inner, inner - spots, spots])
    t = torch.arange(FRAMES) * 0.02
    signal = torch.stack([1 - 2 * torch.exp(-t / T1) for T1 in (0.4, 0.9, 1.6)])
    small = 0.4 * torch.randn(coils, 3, 3, 3, dtype=torch.complex64, generator=g)
    small[:, 1, 1, 1] += 1.5
    maps = mr.kernels_to_maps(small, (n,) * 3, oversampling=2.0)
    return tissue, signal, maps / maps.abs().square().sum(0).max().sqrt()


def data(n: int = 96, coils: int = 16, spokes: int = 30) -> None:
    tissue, signal, maps = scene(n, coils)
    decays = 1 - 2 * torch.exp(
        -torch.arange(FRAMES) * 0.02 / torch.linspace(0.2, 3, 200)[:, None]
    )
    basis = torch.linalg.svd(decays, full_matrices=False).Vh[:RANK]
    count = FRAMES * spokes  # golden means of a sphere, in turns over the frames
    i = torch.arange(count).double()
    z = 2 * (i * 0.4656 % 1) - 1
    turn, r = 2 * math.pi * (i * 0.6823 % 1), (1 - z * z).sqrt()
    way = torch.stack([r * turn.cos(), r * turn.sin(), z], -1)
    along = torch.arange(2 * n) / 2 - n / 2
    traj = (way[:, None] * along[:, None]).float().reshape(FRAMES, spokes, 2 * n, 3)
    truth = torch.einsum("kt,st,szyx->kzyx", basis, signal, tissue)
    A = mr.Sense(maps, traj=traj, basis=basis, tolerance=1e-5, upsampling=2.0)
    y = A(truth.to(torch.complex64))
    noise = torch.randn(y.shape, dtype=y.dtype, generator=torch.manual_seed(2))
    y += 0.01 * y.abs().square().mean().sqrt() * noise
    torch.save(
        {"y": y, "traj": traj, "basis": basis, "truth": truth, "maps": maps}, "scan.pt"
    )
    print(f"{n}^3, {coils} coils, {count} spokes")


class Watch:
    """Time and memory beyond the start of the block."""

    def __init__(self, what: str, device: str) -> None:
        self.what, self.device = what, device

    def __enter__(self):
        if self.device == "cuda":
            torch.zeros(1, device="cuda")
            torch.cuda.reset_peak_memory_stats()
        self.held = self._peak()
        self.start = time.perf_counter()

    def __exit__(self, *_):
        if self.device == "cuda":
            torch.cuda.synchronize()
        took = time.perf_counter() - self.start
        more = self._peak() - self.held
        print(f"{self.what}: {took:.2f} s, {more:.0f} MiB more at its peak")

    def _peak(self) -> float:
        if self.device == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10


def late(scan):
    """The second half of the frames, as one set of samples."""
    y, traj = scan["y"][:, FRAMES // 2 :], scan["traj"][FRAMES // 2 :]
    return y.flatten(1), traj.flatten(0, -2)


def coils(device: str = "cpu") -> None:
    scan = torch.load("scan.pt", mmap=True)
    y, traj = late(scan)
    near = traj.square().sum(-1) <= 12.0**2
    y, traj = y[:, near].to(device), traj[near].to(device)
    with Watch("coils", device):
        fit = tools.nlinv(y, scan["truth"].shape[1:], traj, iters=NEWTON)
    torch.save(fit, "fit.pt")
    print(f"{fit.kernels.numel() * 8 / 2**10:.0f} KiB of kernels")


def bart_coils() -> None:
    """BART's on the same samples and grid, all its lines at once."""
    scan = torch.load("scan.pt", mmap=True)
    y, traj = late(scan)
    near = traj.square().sum(-1) <= 12.0**2
    n = scan["truth"].shape[-1]
    write("kn", y[:, near][:, None, :, None])
    write("tn", traj[near][None] + 0j)
    size = f"-a{220 * (24 / n) ** 2}"
    start = time.perf_counter()
    bart(
        "nlinv",
        "-m1",
        "-S",
        f"-i{NEWTON}",
        size,
        "-x24:24:24",
        "-t",
        "tn",
        "kn",
        "im",
        "se",
    )
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**10
    print(f"bart: {time.perf_counter() - start:.2f} s, {peak:.0f} MiB in all")
    fit, theirs = torch.load("fit.pt", weights_only=False), read("se").squeeze()
    ours = tools.CoilFit(fit.image, fit.kernels.cpu(), 2.0, (24,) * 3).maps()
    theirs = theirs / theirs.norm(dim=0)
    # Where there is an object, at the small grid's voxels.
    at = ((torch.arange(24) - 12) * n / 24 + n // 2).long()
    inside = scan["truth"].abs().sum(0)[at][:, at][:, :, at] > 0
    ours, theirs = ours[:, inside], theirs[:, inside]
    turn = (ours.conj() * theirs).sum(0)  # a phase the data cannot tell
    off = (ours * turn / turn.abs() - theirs).norm() / theirs.norm()
    print(f"maps on the 24^3 grid differ by {off:.2e}, but for a phase a voxel")
    off = (ours - theirs).norm() / theirs.norm()
    print(f"and by {off:.2e} with it")
    # Each against the truth, to tell which is off.
    truth = scan["maps"][:, at][:, :, at][..., at][:, inside]
    truth = truth / truth.norm(dim=0)
    for name, maps in (("mrlang", ours), ("bart", theirs)):
        turn = (maps.conj() * truth).sum(0)
        off = (maps * turn / turn.abs() - truth).norm() / truth.norm()
        print(f"{name} differs from the truth by {off:.2e}")


def images(how: str, device: str = "cpu", budget: str | None = None) -> None:
    scan = torch.load("scan.pt", mmap=True)
    fit = torch.load("fit.pt", weights_only=False, map_location=device)
    y, traj, basis = (scan[k].to(device) for k in ("y", "traj", "basis"))
    shape = (RANK, *fit.spatial)
    with limited(budget), Watch(f"images with {how}", device):
        if how == "truth":
            maps = scan["maps"].to(device)
            maps = maps / maps.norm(dim=0)
        else:
            maps = fit.coils(shape) if how == "kernels" else fit.maps()
        A = mr.Sense(maps, shape, traj=traj, basis=basis)
        b = A.H(y)
        scale = mr.max_eig(A.N, b)
        done = time.perf_counter()
        # Without the preconditioner 40 steps are not as close as 10 with it.
        M = mr.Circulant(A)
        x = mr.cg(A.N, b, lam=1e-5 * float(scale), iters=STEPS, precond=M)
        if device == "cuda":
            torch.cuda.synchronize()
        print(
            f"{(time.perf_counter() - done) / STEPS * 1e3:.0f} ms a step, "
            "preconditioner included"
        )
    print(A.N.plan(device))
    torch.save(x.cpu(), f"{how}.pt")


def compare() -> None:
    scan = torch.load("scan.pt", mmap=True)
    fit = torch.load("fit.pt", weights_only=False, map_location="cpu")
    maps, truth = scan["maps"], scan["truth"] * scan["maps"].norm(dim=0)
    # Spokes end on a sphere: what lies beyond it no reconstruction can find.
    n = truth.shape[-1]
    r = (torch.arange(n) - n // 2).square()
    ball = r[:, None, None] + r[None, :, None] + r[None, None] <= (n / 2) ** 2
    F = mr.FFT(truth.shape, axes=(1, 2, 3))
    truth = F.H(F(truth.to(torch.complex64)) * ball)
    inside = scan["truth"].abs().sum(0) > 0
    found, true = fit.maps()[:, inside], maps[:, inside] / maps[:, inside].norm(dim=0)
    turn = (found.conj() * true).sum(0)
    off = (found * turn / turn.abs() - true).norm() / true.norm()
    print(f"maps against the truth: {off:.2%}")
    both = {}
    for how in ("truth", "kernels", "maps"):
        if os.path.exists(f"{how}.pt"):
            x = both[how] = torch.load(f"{how}.pt")
            off = (x.abs() - truth.abs())[:, inside].norm() / truth[:, inside].norm()
            print(f"images with {how} against the truth, as far as measured: {off:.2%}")
            if how != "truth" and "truth" in both:
                off = (x.abs() - both["truth"].abs())[:, inside].norm()
                off /= x[:, inside].norm()
                print(f"  and against those with the true maps: {off:.2%}")
    if "kernels" in both and "maps" in both:
        a, b = both["kernels"], both["maps"]
        print(f"kernels against maps: {(a - b).norm() / b.norm():.2e}")


if __name__ == "__main__":
    folder, what, *rest = sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    if what == "data":
        data(*map(int, rest))
    else:
        {"coils": coils, "bart": bart_coils, "images": images, "compare": compare}[
            what
        ](*rest)
