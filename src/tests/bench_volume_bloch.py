"""T1 and T2 of a whole volume with the Bloch equations: an inversion recovery
with a balanced readout, coils unknown, every image encoded by radial spokes of
its own.  No basis.

The volume, coils, spokes and scales of ``bench_volume_t1.py``; an image is the
mean of the 20 pulses that its spokes follow, 0.1 s.  Each program runs by itself
and prints its time and the peak memory beyond what it started with::

    python bench_volume_bloch.py FOLDER data [N]
    python bench_volume_bloch.py FOLDER fit [cpu|cuda] [8G] [Newton x inner steps]
    python bench_volume_bloch.py FOLDER steps [cpu|cuda] [8G]
    python bench_volume_bloch.py FOLDER compare

``GRIDS=5,1``: 5 Newton steps on a grid of half the side, whose products cost an
eighth, then 1 on the full grid; ``5,2,1`` begins at a quarter.  By default all are
on the full grid.  Not for volumes whose tissues are a few voxels of the small grid.
The steps are solved with ``mr.Voxelwise``; ``SOLVER=fista`` leaves it out.
``INNER=5x3``: the iterations of ``mr.Voxelwise``, ``8x3,5x3`` on each grid,
``5x3+20x3,5x3`` in each Newton step on the first; fewer lose accuracy.
``LAST=40``: the last Newton step by so many of ``fista``'s.

192^3 on an A40, ``GRIDS=5,1``, 5013 MiB: 44 s; ``INNER=5x3+5x3+5x3+5x3+20x3,1x4`` 38 s,
with 8 GB too, T1 errors 0.80 to 0.84 of those before, T2 0.82 to 0.91.
Begun on a quarter, ``GRIDS=5,1,1``, ``INNER=5x3+5x3+5x3+5x3+20x3,20x3,1x4`` 28 s and
``...,8x3,1x4`` 21 s, but a T2 of 200 ms 5 % high instead of 2
(docs/design/model-kernels.md).
"""

import math
import os
import sys

import mrlang as mr
import torch
from bench_bart_t1 import limited
from bench_nlinv import Watch, scene
from bench_volume_t1 import COILS, IMAGES, WAY, begun, scaled, spokes, voxelwise
from bench_volume_t1 import SETTINGS as T1_SETTINGS
from mrlang.tools import coarse_to_fine

PULSES, TR, FLIP = 20, 5e-3, math.radians(45)  # pulses an image
#: T1 (ms), T2 (ms), M0
TISSUES = ((400.0, 60.0, 0.9), (900.0, 80.0, 0.7), (1600.0, 200.0, 1.0))
T2_SCALE = 3.0  # unit of R2, 1/s: with 10 its maps are smoothed away
#: T2 leaves its first guess later than T1 does.
SETTINGS = T1_SETTINGS | {"iters": 6}
GUESS = {"T1": 1000.0, "T2": 100.0}


def model(spatial):
    train = mr.Train().pulse(math.pi, 0.0).spoil().wait(TR / 2)
    train.pulse(FLIP / 2, math.pi).wait(TR / 2)
    for i in range(IMAGES * PULSES):
        train.pulse(FLIP, math.pi * (i % 2)).wait(TR / 2)
        train.sample(math.pi * (i % 2)).wait(TR / 2)
    made = mr.EPGSequence(train, states=1)
    made.receiver = -1j / math.sin(FLIP / 2)
    means = torch.eye(IMAGES).repeat_interleave(PULSES, 1) / PULSES
    rates, scale = ("T1", "T2"), {"T2": T2_SCALE}
    return made.operator(spatial, "T1", "T2", rates=rates, scale=scale, basis=means)


def truth(n: int):
    """R1, R2 in the model's units and M0, and the coil maps."""
    tissue, _, maps = scene(n, COILS)
    x = torch.zeros(3, n, n, n, dtype=torch.complex64)
    x[0], x[1] = 1.0, 1.0  # where there is nothing
    for part, (T1, T2, M0) in zip(tissue, TISSUES, strict=True):
        for k, v in enumerate((1e3 / T1, 1e3 / T2 / T2_SCALE, M0)):
            x[k] = torch.where(part > 0, v, x[k])
    return x, maps


def data(n: str = "48") -> None:
    n = int(n)
    x, maps = truth(n)
    traj, tissue = spokes(n), scene(n, 1)[0]
    # The three signals, not a series of volumes.
    known = [[1e3 / a, 1e3 / b / T2_SCALE, m] for a, b, m in TISSUES]
    signals = model((3,))(torch.tensor(known, dtype=torch.complex64).mT)
    y = torch.empty(COILS, *traj.shape[:2], dtype=torch.complex64)
    for t in range(IMAGES):
        image = torch.einsum("t,t...->...", signals[t], tissue.to(signals.dtype))
        A = mr.NUFFT(traj[t], maps.shape, tolerance=1e-5, upsampling=2.0)
        y[:, t] = A(maps * image)
    noise = torch.randn(y.shape, dtype=y.dtype, generator=torch.manual_seed(2))
    y += 0.02 * y.abs().square().mean().sqrt() * noise
    torch.save({"y": y, "traj": traj, "n": n}, "scan.pt")
    print(f"{n}^3, {traj.shape[1] // (2 * n)} spokes an image")
    print("signals", *(f"{v:.3f}" for v in signals[::13].real.flatten().tolist()))


def problem(device: str):
    scan = torch.load("scan.pt")
    y, traj, spatial = scan["y"].to(device), scan["traj"].to(device), (scan["n"],) * 3
    return y, traj, spatial, mr.JointCoils(model(spatial), COILS)


def start(y, traj, G, unit: float) -> torch.Tensor:
    """One T1 and T2 everywhere, and the amplitude that gives the last image."""
    image, coils = begun(y, traj, G, unit)
    guess = torch.tensor([[1e3 / GUESS["T1"]], [1e3 / GUESS["T2"] / T2_SCALE], [1.0]])
    image /= model((1,))(guess.to(image))[-1, 0]
    size = float(image.abs().square().sum() / image.abs().sum()) ** 0.5
    x = torch.empty(G.ishape, dtype=torch.complex64, device=y.device)
    x[0], x[1], x[2] = guess[0, 0], guess[1, 0], image / size
    x[3:] = 0
    G.coefficients(x).copy_(coils * size)
    return x


def fit(device: str = "cpu", budget: str | None = None, steps: str = "") -> None:
    y, traj, spatial, G = problem(device)
    P = mr.priors
    prior = P.Parts((2, P.RealAbove(1e-3)), (1, None))
    prior = P.Successive(P.Wavelet((-3, -2, -1), 1.0, joint_axes=0), prior)
    given = [int(v) for v in steps.split("x") if v]
    how = SETTINGS | dict(zip(("iters", "cg_iters"), given, strict=False))
    grids = os.environ.get("GRIDS", str(how.pop("iters")))
    if os.environ.get("SOLVER") != "fista":
        how["precond"] = voxelwise(len(grids.split(",")))
    with limited(budget or None), Watch("fit", device):
        data, psf = scaled(y, traj, spatial)
        x = start(y, traj, G, data / psf)
        x = coarse_to_fine(
            *(G, y.mul_(data), traj, x, model, [int(v) for v in grids.split(",")]),
            **dict(weight=psf, encoding=WAY, prior=prior),
            **how,
        )
    if spatial[0] <= 48:  # holds the images of all coils
        F = psf * (mr.DynamicNUFFT(traj, G.oshape, **WAY) @ G)
        print(f"misfit {float((F(x) - y).norm() / y.norm()):.4f}")
    torch.save(
        {"T1": 1e3 / x[0].real.cpu(), "T2": 1e3 / T2_SCALE / x[1].real.cpu()}, "maps.pt"
    )


def steps(device: str = "cpu", budget: str | None = None) -> None:
    """What a fit is made of."""
    from mrlang._model import _Problem

    y, traj, _, G = problem(device)
    x = torch.ones(G.ishape, dtype=torch.complex64, device=y.device)
    x[3:] = 0.01
    with limited(budget):
        with Watch("operators and first step", device):
            F = mr.DynamicNUFFT(traj, G.oshape, **WAY) @ G
            _, N, _ = _Problem(F, y).step(x)
        N(x)
        with Watch("J^H E^H E J, 3 times", device):
            for _ in range(3):
                N(x)


def compare() -> None:
    maps, n = torch.load("maps.pt"), torch.load("scan.pt", mmap=True)["n"]
    tissue, _, _ = scene(n, 1)
    for i, name in enumerate(("T1", "T2")):
        for part, known in zip(tissue, TISSUES, strict=True):
            # Away from other tissues, as the voxels at an edge hold two.
            inside = -torch.nn.functional.max_pool3d(-part[None], 3, 1, 1)[0]
            v = 100 * (maps[name][inside > 0] / known[i] - 1)
            low, mid, high = v.quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
            quarters = f"(quarters {low:+.2f} to {high:+.2f})"
            off = f"root mean square {float(v.square().mean().sqrt()):.2f}"
            print(f"{name} {known[i]:.0f} ms: {mid:+.2f} % {quarters}, {off}")


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    {"data": data, "fit": fit, "steps": steps, "compare": compare}[what](*more)
