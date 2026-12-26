"""BART's water, fat, R2* and field maps from radial multi-echo data, by BART and
by mrlang: values against known ones, times and peak memory.

``moba -G -m1`` (Tan et al., Magn Reson Med 2019) as in BART's own test
``test-moba-meco-noncart-wfr2s``, larger and with tubes that differ in R2*:
seven echoes, each with spokes of its own, coil maps unknown, the field smooth.
Squared norms alone hold the unknowns, so both solve by conjugate gradients.
All data are simulated by BART's commands.  4 CPU cores: mrlang 26 s and 321 MiB
(PyTorch included), BART 96 s and 222 MiB, the same maps.  One program per run::

    python bench_bart_echoes.py FOLDER prepare
    python bench_bart_echoes.py FOLDER bart [cpu|cuda]
    python bench_bart_echoes.py FOLDER mrlang [cpu|cuda] [8G]
    python bench_bart_echoes.py FOLDER compare
"""

import os
import resource
import sys
import time

import torch
from bench_bart_t1 import bart, card, limited, read, said, write

SIDE, SPOKES, ECHOES, COILS = 160, 21, 7, 8
SPACING = 1.6e-3  # s
#: T2* in seconds, tube by tube, the water around them first.
T2 = [0.05, 0.08, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.012, 0.01, 0.03]
T2 += [0.02, 0.05, 0.04]
FAT, FIELD = 0.2, 20.0  # what ``signal --fat`` has for all of them
SCALE = 1000.0  # of R2* and the field
ITERS, STEPS = 12, 100


def prepare() -> None:
    way = f"-x{2 * SIDE} -y{SPOKES} -r -D -E -e{ECHOES} -c".split()
    bart("traj", *way, "a")
    bart("scale", 0.5, "a", "traj")
    for i, t2 in enumerate(T2):
        times = ("-1", "3:3:1", "-2", f"{t2}:{t2}:1")
        bart("signal", "-G", "--fat", f"-n{ECHOES + 1}", *times, "a")
        # Without the first: `extract`, but bartorch takes its numbers for files.
        write(f"tube{i}", read("a").narrow(-6, 1, ECHOES))
    bart("join", 6, *(f"tube{i}" for i in range(len(T2))), "curves")
    bart("phantom", "--NIST", f"-s{COILS}", "-b", "-k", "-t", "traj", "shapes")
    bart("fmac", "-s", 64, "shapes", "curves", "ksp")
    bart("noise", "-n", 1, "-s", 42, "ksp", "data")
    bart("phantom", "--NIST", f"-x{SIDE}", "-b", "tubes")
    bart("morphop", "-e", 3, "tubes", "rois")
    t = SPACING * torch.arange(1, ECHOES + 1)
    write("TE", t.reshape(ECHOES, *(1,) * 5).to(torch.complex64))


def run_bart(device: str) -> None:
    options = f"-G -m1 --other=pscale=1:1:{SCALE:g}:{SCALE:g} -i{ITERS} -C{STEPS}"
    options += " -R3 --temporal_damping 0.9 -o1 -d4"
    options = options.split() + ["-g"] * (device == "cuda")
    start = time.time()
    with card(device) as held:
        bart("moba", *options, "-t", "traj", "data", "TE", "bart_maps", "bart_sens")
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(
        f"BART, {device}: {time.time() - start:.1f} s, "
        f"peak {peak:.0f} MiB of RAM{said(held)}"
    )


def load(device: str):
    y = read("data").reshape(ECHOES, COILS, SPOKES, 2 * SIDE).transpose(0, 1)
    k = read("traj").real.reshape(ECHOES, SPOKES, 2 * SIDE, 3)[..., :2]
    return y.contiguous().to(device), k.contiguous().to(device)


def scales(y, k) -> tuple[float, float]:
    """What BART multiplies the data and the encoding by (``recon_meco.c``): the
    images of the data have the norm 100, the pattern the mean 0.1."""
    import mrlang as mr

    images = mr.DynamicNUFFT(k, (COILS, ECHOES, SIDE, SIDE)).H(y)
    ones = torch.ones_like(y[:1])
    centre = mr.DynamicNUFFT(k, (1, ECHOES, SIDE, SIDE)).H(ones)
    centre = float(centre[0, :, SIDE // 2, SIDE // 2].real.mean())
    data = 100 / float(torch.view_as_real(images).square().sum()) ** 0.5
    # The transform is orthonormal: the pattern's mean is that over the root of
    # the number of voxels.
    return data, 0.1 / (centre / SIDE)


def run_mrlang(device: str, budget: str | None) -> None:
    import mrlang as mr

    y, k = load(device)
    data, psf = scales(y, k)
    print(f"scales {data:.4g} {psf:.4g}")
    t = SPACING * torch.arange(1, ECHOES + 1)
    M = mr.MultiEcho(
        *(t, (SIDE, SIDE)),
        fat=mr.fat_signal(t, 3.0),
        scale={"R2": SCALE, "field": SCALE},
        smooth=(222.0, 32.0),
    )
    G = mr.JointCoils(M, COILS)
    E = mr.DynamicNUFFT(k, G.oshape)
    F = psf**0.5 * (E @ G)
    y = data / psf**0.5 * y
    x0 = torch.zeros(G.ishape, dtype=torch.complex64, device=device)
    x0[: G.maps] = M.initial(water=0.1, fat=0.1, device=device)
    for name in ("first", "second") if device == "cuda" else ("only",):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        with card(device) as held, limited(budget):
            how = {"iters": ITERS, "cg_iters": STEPS, "cg_tol": 0.01}
            x = mr.irgnm(F, y, x0, 0.9 * x0, alpha=1.0, redu=3.0, **how)
            if device == "cuda":
                torch.cuda.synchronize()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        line = f"mrlang, {device}, {name} run: {time.time() - start:.2f} s, "
        line += f"peak {peak:.0f} MiB of RAM"
        if device == "cuda":
            line += f", {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB by PyTorch"
        print(line + said(held) + (f", budget {budget}" if budget else ""))
    torch.save(
        {n: m.cpu().clone() for n, m in M.split(G.split(x)[0]).items()}, "mrlang.pt"
    )


def compare() -> None:
    rois = read("rois").real.reshape(len(T2), SIDE, SIDE) > 0
    p = torch.load("mrlang.pt")
    share = p["fat"].abs() / (p["water"] + p["fat"]).abs()
    found = {"mrlang": (p["R2"], share, p["field"])}
    if os.path.exists("bart_maps.cfl"):
        w, f, r2, field = read("bart_maps").squeeze()
        found["BART"] = (r2.real, f.abs() / (w + f).abs(), field.real)
    print("tube  R2* [1/s] | R2* [%], fat [points], field [Hz] off, and deviations")
    for i in range(1, len(T2)):
        line = f"{i:4d}  {1 / T2[i]:6.1f}"
        for name, (r2, share, field) in found.items():
            line += f" | {name}"
            r2 = 100 * (r2[rois[i]] * T2[i] - 1)
            for v in (r2, 100 * (share[rois[i]] - FAT), field[rois[i]] - FIELD):
                line += f" {float(v.mean()):+6.2f} ({float(v.std()):.2f})"
        print(line)


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    os.chdir(folder)
    device = "cuda" if "cuda" in more else "cpu"
    if what == "prepare":
        prepare()
    elif what == "bart":
        run_bart(device)
    elif what == "mrlang":
        run_mrlang(device, next((r for r in more if r.endswith("G")), None))
    else:
        compare()
