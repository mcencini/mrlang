# ruff: noqa: E402
"""How far iGROG's samples, and the image made from them, are from the truth, with the
correlation read at all nodes of its table around a displacement and at half of them
(``_igrog._FEW``), and from a table twice as fine.

    python bench/gridding_accuracy.py [cuda|cpu] [n=192] [coils=6,16,32]
        [paths=spiral,radial] [noise=0,0.02] [readouts=2000] [iters=120] [seeds=1]
        [lam=1e-3]

A volume of ellipsoids with a texture, seen by smooth coils; its samples along the path
are computed to 1e-6.  ``noise`` is its deviation in every coil against the root mean
square of the samples.  The samples' truth is the k-space at their grid points, the
image's the volume.  Images: conjugate gradients on the gridded samples, with ``lam`` of
the operator's largest eigenvalue, until they no longer change.  Before that, in single
precision, a solve jumps by up to 5e-3 from one rounding to another, at some steps and
not at others.  ``again`` is the whole table with samples scaled by 1 + 1e-6: what lies
within its distance is rounding.
"""

import math
import pathlib
import sys
import time

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cpu")
n, readouts = int(given.get("n", 192)), int(given.get("readouts", 2000))
sys.argv = ["x", device, f"n={n}"]
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
import mrlang as mr
import torch
from card_memory import peak
from mrlang import _igrog, tools

shape, edge = (n, n, n), 24


def volume(seed: int) -> torch.Tensor:
    make = torch.Generator().manual_seed(seed)
    r = torch.linspace(-1, 1, n, device=device)
    out = torch.zeros(shape, dtype=torch.complex64, device=device)
    z, y, x = r[:, None, None], r[None, :, None], r[None, None]
    for i in range(12):
        c = 0.9 * (torch.rand(3, generator=make) - 0.5) if i else torch.zeros(3)
        half = (
            0.06 + 0.25 * torch.rand(3, generator=make) if i else torch.full((3,), 0.85)
        )
        a = 0.3 + torch.rand(1, generator=make).item()
        turn = 1.5 * torch.rand(1, generator=make).item()
        far = ((z - c[0]) / half[0]) ** 2 + ((y - c[1]) / half[1]) ** 2
        inside = far + ((x - c[2]) / half[2]) ** 2 < 1
        out += inside * a * complex(math.cos(turn), math.sin(turn))
    return out * (1 + 0.1 * torch.sin(40 * x) * torch.cos(31 * y + 17 * z))


def coil_maps(coils: int) -> torch.Tensor:
    r = torch.linspace(-1, 1, n, device=device)
    z, y, x = r[:, None, None], r[None, :, None], r[None, None]
    maps = torch.empty((coils, *shape), dtype=torch.complex64, device=device)
    for c in range(coils):  # rings of eight around the volume
        ring, rings = c // 8, (coils + 7) // 8
        a = 2 * math.pi * (c % 8 + 0.5 * ring) / min(coils, 8)
        at = (1.6 * (ring + 0.5) / rings - 0.8, 1.2 * math.sin(a), 1.2 * math.cos(a))
        far = (z - at[0]) ** 2 + (y - at[1]) ** 2 + (x - at[2]) ** 2
        turn = 1.2 * (at[1] * y + at[2] * x) + 0.7 * z + a
        maps[c] = torch.polar((-far / 1.2).exp(), turn.expand(shape))
    return maps.div_(torch.linalg.vector_norm(maps, dim=0))


def path(kind: str) -> torch.Tensor:
    if kind == "spiral":
        import bench_tolerance as B

        B.n = n
        frames = -(-readouts // 6)
        return B.spirals(frames=frames, turns=2.7 * n / 256).flatten(0, 1)[:readouts]
    i = torch.arange(readouts, dtype=torch.float64)  # diameters, evenly over the sphere
    up = 1 - (2 * i + 1) / readouts
    turn = math.pi * (3 - math.sqrt(5)) * i
    flat = (1 - up**2).sqrt()
    way = torch.stack([flat * turn.cos(), flat * turn.sin(), up], -1)
    r = torch.arange(-n / 2, n / 2 - 0.5, 0.5, dtype=torch.float64)
    return (r[None, :, None] * way[:, None]).float()


def rel(a, b) -> float:
    return float((a - b).norm() / b.norm())


def forward(x, maps, **where) -> torch.Tensor:
    """A coil at a time, each on the card alone."""
    return torch.cat([mr.Sense(m[None], shape, **where)(x) for m in maps])


def largest(N) -> float:
    v = torch.randn(shape, dtype=torch.complex64, device=device)
    for _ in range(12):
        v = N(v / v.norm())
    return float(v.norm())


for coils in map(int, given.get("coils", "6,16,32").split(",")):
    maps = coil_maps(coils)
    for kind in given.get("paths", "spiral,radial").split(","):
        traj = path(kind).to(device)
        for seed in range(int(given.get("seeds", 1))):
            x = volume(seed)
            clean = forward(x, maps, traj=traj, tolerance=1e-6, upsampling=2.0)
            calib, F = [], mr.FFT(shape, axes=(0, 1, 2))
            some = slice(n // 2 - edge // 2, n // 2 + edge // 2)
            for m in maps:
                calib.append(F(m * x)[some, some, some])
            calib = torch.stack(calib)
            for level in map(float, given.get("noise", "0,0.02").split(",")):
                make = torch.Generator(device).manual_seed(100 + seed)
                y, k0 = clean, calib
                if level:
                    size = level * float(clean.norm()) / math.sqrt(clean.numel())
                    more = dict(dtype=torch.complex64, device=device, generator=make)
                    y = clean + size * torch.randn(clean.shape, **more)
                    k0 = calib + size * torch.randn(calib.shape, **more)
                images = {}
                for name in ("whole", "again", "half", "finer"):
                    if name == "finer" and coils > 16:  # a table of 9 GiB
                        continue
                    _igrog._FEW = name == "half"
                    fine = {"upsample": 16} if name == "finer" else {}

                    def grid(fine=fine, y=y, k0=k0, traj=traj):
                        return tools.igrog(y, traj, shape, k0, device=device, **fine)

                    g = grid()
                    start = time.perf_counter()
                    g = grid()
                    if device == "cuda":
                        torch.cuda.synchronize()
                    took = time.perf_counter() - start
                    inside = g.places >= 0
                    p = g.places[inside]
                    off = size2 = 0.0
                    for c, m in enumerate(
                        maps
                    ):  # the coils' k-space at the grid points
                        want = F(m * x).reshape(-1)[p.long()]
                        off += float((g.samples[c][inside] - want).norm()) ** 2
                        size2 += float(want.norm()) ** 2
                    w = g.weights()
                    if name == "again":
                        g.samples.mul_(1 + 1e-6)
                    A = mr.Sense(maps, shape, places=g.places, weights=w)
                    b = A.H(g.samples * w)
                    if name == "whole":  # the same for all
                        lam = float(given.get("lam", 1e-3)) * largest(A.N)
                    steps = int(given.get("iters", 120))
                    images[name] = mr.cg(A.N, b, lam=lam, iters=steps)
                    line = f"{coils:2d} coils {kind:6s} seed {seed} noise {level:<5g}"
                    line += f" {name:5s} {1e3 * took:8.1f} ms"
                    if device == "cuda":
                        line += f"  peak {peak(grid)[0]:.0f} MiB"
                    line += f"  samples {math.sqrt(off / size2):.6f}"
                    line += f"  image {rel(images[name], x):.6f}"
                    if name != "whole":
                        line += f"  from whole {rel(images[name], images['whole']):.1e}"
                    print(line, flush=True)
                    del A, b, g, w
                del images
