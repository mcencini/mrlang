"""T1 of a whole volume by the nonlinear model itself: ``mr.LookLocker`` with
coils unknown, radial spokes in all directions, every image of the inversion
recovery encoded by spokes of its own.  No basis: BART's ``moba -L`` in three
dimensions.

40 images, 8 coils and in each image ``n^2 / 92`` spokes (400 at 192^3), 145
times fewer than a volume of its own would need.  Each program runs by itself and
prints its time and the peak memory beyond what it started with::

    python bench_volume_t1.py FOLDER data [N]
    python bench_volume_t1.py FOLDER fit [cpu|cuda] [8G] [Newton x inner steps]
    python bench_volume_t1.py FOLDER steps [cpu|cuda] [8G]
    python bench_volume_t1.py FOLDER compare

``BETWEEN=3e-4``: the images interpolated between a few times, so closely.
``GRIDS=5,1``: 5 Newton steps on half the side, then 1 on the full grid.
``SOLVER=voxelwise``: the steps by ``mr.Voxelwise``, ``INNER=5x3`` its iterations,
``8x3,5x3`` on each grid, ``5x3+20x3,5x3`` in each Newton step on the first,
``1x4d`` with ``density=True``, ``LAST=40`` the last one by so many of ``fista``'s.
192^3 on an A40, and the medians of T1 for 0.4, 0.9 and 1.6 s: ``fista`` 234 s, 2852
MiB, +1.6, -0.8, -0.1 %; ``voxelwise`` in 4 steps 108 s, 3473 MiB, +5.7, +0.9, -5.8 %,
in 6 (``6x60``) 144 s, +2.0, +0.9, -3.7 %. With ``GRIDS``: ``fista`` in 3,1 steps 104 s,
3068 MiB and the maps of its four; ``voxelwise`` in 5,1 42 s, 3420 MiB, +2.8, +0.9, -4.4
%. Less than 5x3 iterations lose accuracy: 5x2 +11.0, +0.5, -12.0 %; more on the small
grid gain it: ``INNER=10x3,5x3`` 56 s, +0.5, +0.6, -1.2 %, ``10x5,5x3`` 76 s, -0.2,
+0.4, +1.0 %, with 0.7 and 0.4 of the root mean square errors of ``fista``. Cheapest,
``INNER=5x3+5x3+5x3+5x3+20x3,1x4``: 35 s, +1.0, +0.6, -2.8 %, errors 0.75 to 0.84 of
those of 5x3. Begun on a quarter, ``GRIDS=5,1,1``:
``INNER=5x3+5x3+5x3+5x3+20x3,20x3,1x4`` 26 s, +0.1, +0.6, -1.7 %;
``INNER=5x3+5x3+5x3+5x3+20x3,8x3,1x4`` 19 s, +0.3, +0.7, -2.6 %,
with ``BETWEEN=3e-4`` 7.8 s, +0.7, +1.0, -2.7 %.
"""

import math
import os
import sys

import mrlang as mr
import torch
from bench_bart_t1 import limited
from bench_nlinv import Watch, scene
from mrlang.tools import coarse_to_fine, nlinv

IMAGES, COILS, GAP = 40, 8, 0.1  # s between images
#: T1 (s), what the readout leaves of it (R1* / R1), and the amplitude.
TISSUES = ((0.4, 1.3, 0.9), (0.9, 1.5, 0.7), (1.6, 1.8, 1.0))
SETTINGS = {"iters": 4, "alpha": 0.1, "alpha_min": 1e-3, "redu": 3.0}
SETTINGS |= {"cg_iters": 60, "cg_tol": 0.01, "step": 0.95}

DENSITY, MEAN = 0.015, 1.0
#: `NUFFT`'s options.
WAY = {"toeplitz": {"gridded": False}.get(os.environ.get("WAY"), "auto")}


def times() -> torch.Tensor:
    return GAP * (torch.arange(IMAGES) + 0.5)


def model(spatial):
    between = float(os.environ.get("BETWEEN", "0")) or None
    return mr.LookLocker(times(), spatial, interpolate=between)


def truth(n: int):
    """R1*, Mss and M0, and the coil maps."""
    tissue, _, maps = scene(n, COILS)
    x = torch.zeros(3, n, n, n, dtype=torch.complex64)
    for part, (T1, ratio, M0) in zip(tissue, TISSUES, strict=True):
        for k, v in enumerate((ratio / T1, M0 / ratio, M0)):
            x[k] += part * v
    return x, maps


def spokes(n: int) -> torch.Tensor:
    each = round(n * n / 92)
    i = torch.arange(IMAGES * each).double()  # golden means of a sphere
    z = 2 * (i * 0.4656 % 1) - 1
    turn, r = 2 * math.pi * (i * 0.6823 % 1), (1 - z * z).sqrt()
    way = torch.stack([r * turn.cos(), r * turn.sin(), z], -1)
    along = torch.arange(2 * n) / 2 - n / 2
    return (way[:, None] * along[:, None]).float().reshape(IMAGES, -1, 3)


def data(n: str = "48") -> None:
    n = int(n)
    x, maps = truth(n)
    traj, M = spokes(n), mr.LookLocker(times(), x.shape[1:])
    y = torch.empty(COILS, *traj.shape[:2], dtype=torch.complex64)
    e = torch.exp(-times()[:, None, None, None] * x[0].real)
    for t in range(IMAGES):
        image = x[1] - (x[1] + x[2]) * e[t]
        A = mr.NUFFT(traj[t], (COILS, *M.oshape[1:]), tolerance=1e-5, upsampling=2.0)
        y[:, t] = A(maps * image)
    noise = torch.randn(y.shape, dtype=y.dtype, generator=torch.manual_seed(2))
    y += 0.02 * y.abs().square().mean().sqrt() * noise
    torch.save({"y": y, "traj": traj, "n": n}, "scan.pt")
    print(f"{n}^3, {traj.shape[1] // (2 * n)} spokes an image")


def problem(device: str):
    scan = torch.load("scan.pt")
    y, traj, spatial = scan["y"].to(device), scan["traj"].to(device), (scan["n"],) * 3
    G = mr.JointCoils(model(spatial), COILS)
    return y, traj, spatial, G


def scaled(y: torch.Tensor, traj: torch.Tensor, spatial) -> tuple[float, float]:
    """What data and encoding are multiplied by: ``E^H E`` is `DENSITY` on
    average (what ``moba`` makes of one spoke at 192 x 192), and the last image
    `MEAN` on average, which the centre of k-space tells."""
    psf = (DENSITY / (traj.shape[1] / math.prod(spatial))) ** 0.5
    centre = y[:, -1, (traj[-1] == 0).all(-1)].mean(1).norm()
    return psf * MEAN * math.prod(spatial) ** 0.5 / float(centre), psf


def begun(y: torch.Tensor, traj: torch.Tensor, G, unit: float):
    """Coils and image of the last images together, by ``nlinv`` on their centre of
    k-space: where a fit that begins without coils only gets after many steps."""
    spatial, late = G.ishape[1:], 10
    found = nlinv(
        y[:, -late:].flatten(1), spatial, traj[-late:].flatten(0, 1), iters=14
    )
    # The unknowns behind these coils, from maps on a grid that holds their block.
    block = [n + n % 2 for n in G.smooth.ishape[1:]]
    grid = [max(m, n) for m, n in zip(found.image.shape, block, strict=True)]
    maps = mr.kernels_to_maps(found.kernels, grid, oversampling=found.oversampling)
    maps /= maps.abs().square().sum(0).sqrt()
    a = [880 * (m / n) ** 2 for m, n in zip(grid, spatial, strict=True)]
    W = mr.SmoothMaps(COILS, grid, a, device=y.device)
    grown = math.prod(spatial) / math.prod(grid)
    coils = mr.cg(W.N, W.H(maps), iters=100, lam=1e-6) * grown**0.5
    # The image between the points of the small grid.
    small, wide = (mr.FFT(n, axes=(0, 1, 2)) for n in (found.image.shape, spatial))
    image = wide.H(mr.Resize(spatial, small.oshape)(small(found.image)))
    A, there, back = mr.NUFFT(traj[-1], (1, *spatial)), 0.0, 0.0
    for c, d in zip(coils, y[:, -1], strict=True):
        seen = A(G.smooth.each[0](c[None]) * image)[0]
        there += float(seen.abs().square().sum())
        back = back + torch.vdot(seen, d)
    return image.mul_(unit * back / there), coils


def start(y: torch.Tensor, traj: torch.Tensor, G, unit: float) -> torch.Tensor:
    """Maps and coils share the ``unit`` of the images, and are as large as each
    other."""
    image, coils = begun(y, traj, G, unit)
    size = float(image.abs().square().sum() / image.abs().sum()) ** 0.5
    x = torch.zeros(G.ishape, dtype=torch.complex64, device=y.device)
    x[0], x[1], x[2] = 1.5, image / size, 1.5 * image / size
    G.coefficients(x).copy_(coils * size)
    return x


def voxelwise(grids: int) -> list:
    given = os.environ.get("INNER", "5x3").split(",")
    given *= grids if len(given) == 1 else 1
    last = int(os.environ.get("LAST", "0"))

    def made(each: str) -> mr.Voxelwise:
        density = each.endswith("d")
        iters, cg_iters = map(int, each.removesuffix("d").split("x"))
        how = dict(iters=iters, cg_iters=cg_iters, last=last, density=density)
        return mr.Voxelwise(**how)

    return [[made(v) for v in each.split("+")] for each in given]


def fit(device: str = "cpu", budget: str | None = None, steps: str = "") -> None:
    y, traj, spatial, G = problem(device)
    P = mr.priors
    prior = P.Parts((1, P.RealAbove()), (2, None))
    prior = P.Successive(P.Wavelet((-3, -2, -1), 1.0, joint_axes=0), prior)
    given = [int(v) for v in steps.split("x") if v]
    how = SETTINGS | dict(zip(("iters", "cg_iters"), given, strict=False))
    grids = os.environ.get("GRIDS", str(how.pop("iters")))
    if os.environ.get("SOLVER") == "voxelwise":
        how["precond"] = voxelwise(len(grids.split(",")))
    with limited(budget or None), Watch("fit", device):
        data, psf = scaled(y, traj, spatial)
        x0 = start(y, traj, G, data / psf)
        x = coarse_to_fine(
            *(G, y.mul_(data), traj, x0, model, [int(v) for v in grids.split(",")]),
            **dict(weight=psf, encoding=WAY, prior=prior),
            **how,
        )
    if spatial[0] <= 48:  # holds the images of all coils
        F = psf * (mr.DynamicNUFFT(traj, G.oshape, **WAY) @ G)
        print(f"misfit {float((F(x) - y).norm() / y.norm()):.4f}")
    p = x[: G.maps]
    torch.save(G.model.T1(p).cpu(), "T1.pt")


def steps(device: str = "cpu", budget: str | None = None) -> None:
    """What a fit is made of."""
    from mrlang._model import _Problem

    y, traj, _, G = problem(device)
    x = G.initial(1.0, 1.0, 2.0, device=y.device)
    x[3:] = 0.01
    with limited(budget):
        with Watch("operators and first step", device):
            F = mr.DynamicNUFFT(traj, G.oshape, **WAY) @ G
            _, N, _ = _Problem(F, y).step(x)
        N(x)
        with Watch("J^H E^H E J, 3 times", device):
            for _ in range(3):
                N(x)
        if device == "cuda":
            kernels(lambda: N(x))


def kernels(product) -> None:
    """Every kernel that ``product`` runs, by PyTorch's profiler."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        product()
        torch.cuda.synchronize()
    # When kernels ran, and what lies between them: the card waits there.
    ran = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    ran = sorted((e.time_range.start, e.time_range.end, e.name) for e in ran)
    if not ran:
        return
    each, busy, end = {}, 0.0, ran[0][0]
    for start, stop, name in ran:
        count, total = each.get(name, (0, 0.0))
        each[name] = count + 1, total + (stop - start) / 1e3
        busy += max(0.0, stop - max(start, end)) / 1e3
        end = max(end, stop)
    print(f"one product: {(end - ran[0][0]) / 1e3:.1f} ms, busy {busy:.1f} ms")
    for name, (count, total) in sorted(each.items(), key=lambda v: -v[1][1]):
        print(
            f"{total:9.2f} ms {count:6d} x {1e3 * total / count:8.1f} us  {name[:90]}"
        )


def compare() -> None:
    T1, n = torch.load("T1.pt"), torch.load("scan.pt", mmap=True)["n"]
    tissue, _, _ = scene(n, 1)
    for part, (known, _, _) in zip(tissue, TISSUES, strict=True):
        # Away from other tissues, as the voxels at an edge hold two.
        inside = -torch.nn.functional.max_pool3d(-part[None], 3, 1, 1)[0]
        v = 100 * (T1[inside > 0] / known - 1)
        low, mid, high = v.quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
        line = f"T1 {known} s: {mid:+.2f} % (quarters {low:+.2f} to {high:+.2f}), "
        print(line + f"root mean square {float(v.square().mean().sqrt()):.2f}")


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    {"data": data, "fit": fit, "steps": steps, "compare": compare}[what](*more)
