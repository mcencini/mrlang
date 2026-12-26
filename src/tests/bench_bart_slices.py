"""T1 and coil maps of slices excited together, by BART and by mrlang.

BART's ``moba -M`` (Wang et al., MRM 2021, SMS inversion-recovery Look-Locker
with radial spokes), on simulated data whose truth is known: three slices, single-shot
inversion recovery, golden-angle spokes under the phases of three partitions
in turn, 8 coils, 51 images of 21 spokes; ``Mss``, ``M0``, ``R1*`` and the coils
of every slice together, wavelets on the maps, 8 Newton steps.  Both solve the
same problem, every image with its own encoding.  And ``nlinv`` of the last
images' data together, which BART and ``tools.nlinv`` do alike.

At 96 x 96 on 4 CPU cores (2026-12-26) the T1 maps of the two are 0.16 % apart
(median) and both 1.2 to 1.4 % off the truth, the images of ``nlinv`` 0.15 %: ``moba``
344 s, mrlang 39 s; ``nlinv`` 15 s, beside ``moba``, and 0.4 s.

At 192 x 192 on an A40 (2026-12-26, d493685a), BART / mrlang: fit 45.4 / 27.3 s, 6624 /
1139 MiB of the card at its peak, as quick with 8 GB; ``nlinv`` 2.6 / 0.3 s.  BART's
times hold its start and its files.  T1 is 0.23 % apart, both 0.9 to 1.0 % off.

One program per run::

    python bench_bart_slices.py FOLDER prepare [size]
    python bench_bart_slices.py FOLDER bart [cpu|cuda]
    python bench_bart_slices.py FOLDER mrlang [cpu|cuda] [8G]
    python bench_bart_slices.py FOLDER compare
"""

import math
import os
import resource
import sys
import time

import torch
from bench_bart_t1 import SETTINGS, bart, card, limited, read, said, write

SLICES, SPOKES, COILS, TIMES, TR = 3, 7, 8, 51, 2.0e-3
LATE = 15  # images for nlinv


def truth(n: int) -> torch.Tensor:
    """R1*, Mss and M0 ``(3, slices, n, n)``: tubes in a disc, others in each."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij")
    out = torch.zeros(3, SLICES, n, n)
    for s in range(SLICES):

        def put(where, T1, M0, s=s):
            R1 = 1 / T1
            R1s = R1 - math.log(math.cos(math.radians(6))) / TR
            for m, v in zip(out[:, s], (R1s, M0 * R1 / R1s, M0), strict=True):
                m[where] = v

        put((y / 0.85) ** 2 + (x / (0.65 + 0.05 * s)) ** 2 < 1, 1.0 + 0.2 * s, 1.0)
        for i in range(6):
            a = 2 * math.pi * i / 6 + 0.35 * s
            tube = (y - 0.45 * math.cos(a)) ** 2 + (x - 0.38 * math.sin(a)) ** 2
            put(tube < 0.13**2, 0.3 + 0.35 * ((i + 2 * s) % 6), 0.8 + 0.05 * i)
    return out


def coils(n: int) -> torch.Tensor:
    """``(coils, slices, n, n)``: loops around the object, a gap apart."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij")
    maps = torch.empty(COILS, SLICES, n, n, dtype=torch.complex64)
    for c in range(COILS):
        a, z = 2 * math.pi * c / COILS, 0.8 * (c % 2) - 0.4
        for s in range(SLICES):
            down, right = y - 1.3 * math.cos(a), x - 1.3 * math.sin(a)
            far = down**2 + right**2 + (z - 0.8 * (s - 1)) ** 2 + 0.1
            maps[c, s] = torch.polar(1 / far, a + 0.8 * (down * right) + 0.6 * s * a)
    return maps / maps.abs().square().sum(0).max().sqrt()


def prepare(n: int = 192) -> None:
    import mrlang as mr

    samples = 2 * n
    count = TIMES * SLICES * SPOKES
    angles = torch.arange(count).double() * math.pi * (3 - math.sqrt(5))
    r = (torch.arange(samples).double() - samples // 2) / 2
    k = torch.stack([r * angles.cos()[:, None], r * angles.sin()[:, None]], -1)
    # Spokes in the order they are played: each under the next partition's phases.
    t = TR * (torch.arange(TIMES) + 0.5) * SLICES * SPOKES
    k = k.float().view(TIMES, SPOKES, SLICES, samples, 2).transpose(1, 2).contiguous()
    M = mr.LookLocker(t, (SLICES, n, n))
    S, x = coils(n), truth(n)
    y = torch.empty(COILS, *k.shape[:-1], dtype=torch.complex64)
    images = M(x.to(torch.complex64))
    for i in range(TIMES):
        E = mr.DynamicNUFFT(
            *(k[i][None], (COILS, 1, SLICES, n, n)),
            slice_phase=phases(),
            tolerance=1e-6,
            upsampling=2.0,
        )
        y[:, i] = E((S * images[i])[:, None])[:, 0]
    noise = torch.randn(y.shape, dtype=y.dtype, generator=torch.manual_seed(1))
    y += 0.05 * float(y.abs().square().mean().sqrt()) * noise
    torch.save((y, k, t, n), "slices.pt")
    # BART's axes from the last: slice 13, .., time 5, maps 4, coils 3, spokes 2.
    three = torch.cat([k, torch.zeros(*k.shape[:-1], 1)], -1)
    ones = (1,) * 7
    kk = three.permute(1, 0, 2, 3, 4)
    yy = y.permute(2, 1, 0, 3, 4)
    write("traj", kk.reshape(SLICES, *ones, TIMES, 1, 1, SPOKES, samples, 3))
    write("ksp", yy.reshape(SLICES, *ones, TIMES, 1, COILS, SPOKES, samples, 1))
    write("TI", t.reshape(TIMES, 1, 1, 1, 1, 1))
    late, along = slice(TIMES - LATE, TIMES), LATE * SPOKES
    kk, yy = kk[:, late], yy[:, late].transpose(1, 2)
    write("traj_late", kk.reshape(SLICES, *ones, 1, 1, 1, along, samples, 3))
    write("ksp_late", yy.reshape(SLICES, *ones, 1, 1, COILS, along, samples, 1))


def phases() -> torch.Tensor:
    """``(slices, partitions)``: BART's Fourier transform along the slices."""
    turns = torch.arange(SLICES)[:, None] * torch.arange(SLICES) / SLICES
    return torch.polar(torch.ones(SLICES, SLICES), -2 * math.pi * turns)


def run_bart(device: str) -> None:
    n = torch.load("slices.pt")[3]
    options = "-M -L -d4 -l1 -i8 -C100 -j0.09 -B0.0".split()
    options += "--other pinit=1:1:2:1 --scale_data=5000. --scale_psf=1000.".split()
    options += ["--normalize_scaling", f"-x{n}:{n}:1"]
    flags = ["-g"] * (device == "cuda")
    files = ("-t", "traj", "ksp", "TI", "bart_maps", "bart_sens")
    late = ("-t", "traj_late", "ksp_late", "bart_image", "bart_coils")
    how = ("-S", "-i10", f"-x{n}:{n}:1")
    for name, run in (
        ("moba", ("moba", *options, *flags, *files)),
        ("nlinv", ("nlinv", *how, *flags, *late)),
    ):
        start = time.time()
        with card(device) as held:
            bart(*run, capture_output=True)
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        print(
            f"BART {name}, {device}: {time.time() - start:.1f} s, "
            f"peak {peak:.0f} MiB of RAM{said(held)}"
        )


def scales(E, y, k, n: int) -> tuple[float, float]:
    """As in bench_bart_t1.py, for data that are as much for every slice."""
    import mrlang as mr

    def energy(x: torch.Tensor) -> float:
        return float(torch.view_as_real(x).square().sum())

    pattern = 0.0
    for one in k.flatten(0, 1):
        A = mr.NUFFT(2 * one, (1, 2 * n, 2 * n))
        ones = torch.ones(1, *one.shape[:-1], dtype=y.dtype, device=y.device)
        pattern += energy(A.H(ones))
    return math.sqrt(SLICES) * 5000 / energy(E.H(y)) ** 0.5, 1000 / (4 * pattern**0.5)


def fit(y, k, t, n: int) -> torch.Tensor:
    import mrlang as mr

    P = mr.priors
    M = mr.LookLocker(t.to(y.device), (SLICES, n, n))
    G = mr.JointCoils(M, COILS, slices=True)
    E = mr.DynamicNUFFT(k, G.oshape, slice_phase=phases())
    data, psf = scales(E, y, k, n)
    wavelet = P.Wavelet((-2, -1), 1.0, joint_axes=0)
    maps = P.Successive(wavelet, P.Parts((1, P.RealAbove()), (2, None)))
    return mr.irgnm(
        *(psf**0.5 * (E @ G), data / psf**0.5 * y),
        G.initial(2.0, 1.0, 1.0, device=y.device),
        cg_tol=1e-3,
        prior=P.Parts((3, maps), (G.pages, None)),
        ridge=torch.tensor([0.0] * 3 + [1.0] * G.pages).reshape(-1, 1, 1, 1),
        **SETTINGS,
    )


def coil_fit(y, k, n: int):
    from mrlang import tools

    late = slice(TIMES - LATE, TIMES)
    yy, kk = y[:, late].transpose(1, 2), k[late].transpose(0, 1)
    how = dict(size=None, radius=None, iters=10)
    return tools.nlinv(yy, (SLICES, n, n), kk, slice_phase=phases(), **how)


def run_mrlang(device: str, budget: str | None) -> None:
    y, k, t, n = torch.load("slices.pt")
    y, k = y.to(device), k.to(device)
    made = {}
    for name, run in (
        ("irgnm", lambda: fit(y, k, t, n)),
        ("nlinv", lambda: coil_fit(y, k, n)),
    ):
        for turn in ("first", "second") if device == "cuda" else ("only",):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = time.time()
            with card(device) as held, limited(budget):
                made[name] = run()
                if device == "cuda":
                    torch.cuda.synchronize()
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            line = f"mrlang {name}, {device}, {turn} run: {time.time() - start:.2f} s, "
            line += f"peak {peak:.0f} MiB of RAM"
            if device == "cuda":
                most = torch.cuda.max_memory_allocated() / 2**20
                line += f", {most:.0f} MiB by PyTorch"
            print(line + said(held) + (f", budget {budget}" if budget else ""))
    found = made["nlinv"]
    torch.save((made["irgnm"].cpu(), found.image.cpu()), "mrlang_slices.pt")


def compare() -> None:
    _, _, _, n = torch.load("slices.pt")
    x = truth(n)
    theirs = read("bart_maps")  # (slices, .., maps, .., y, x)
    theirs = theirs.reshape(SLICES, 3, n, n).transpose(0, 1)
    mine, image = torch.load("mrlang_slices.pt")

    def T1(R1s, Mss, M0):  # as they are defined, without BART's delay
        return M0.abs() / (Mss.abs() * R1s.abs())

    want, inside = T1(*x), x[2] > 0
    a, b = T1(*mine[:3]), T1(theirs[2], theirs[0], theirs[1])
    for name, got in (("mrlang", a), ("BART", b)):
        for s in range(SLICES):
            off = (got[s] - want[s])[inside[s]] / want[s][inside[s]]
            print(
                f"{name}, slice {s}: T1 off by {100 * off.abs().median():.2f} % "
                f"(median), mean {100 * off.mean():+.2f} %"
            )
    off = ((a - b) / b)[inside]
    print(f"between the two: {100 * off.abs().median():.2f} % (median)")
    theirs = read("bart_image").reshape(SLICES, n, n).abs()
    image = image.abs()
    image = image * ((image * theirs).sum() / image.square().sum())
    print(f"nlinv, images: {100 * (image - theirs).norm() / theirs.norm():.2f} % apart")


if __name__ == "__main__":
    folder, what, *rest = sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    device = rest[0] if rest else "cpu"
    if what == "prepare":
        prepare(*map(int, rest))
    elif what == "bart":
        run_bart(device)
    elif what == "mrlang":
        run_mrlang(device, next((r for r in rest if r.endswith("G")), None))
    else:
        compare()
