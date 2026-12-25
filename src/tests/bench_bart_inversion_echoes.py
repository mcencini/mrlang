"""BART's T1 of water and of fat, R2* and field maps from echo trains after an
inversion, by BART and by mrlang: values against known ones, times, peak memory.

``moba -D -m7`` as in BART's own test ``test-moba-ir-meco-traj``, larger and
with tubes that differ in T1 and R2*: 27 inversion times of 7 echoes, 189
images, each with spokes of its own, coil maps unknown, the field smooth,
wavelets on the other seven maps together.  All data are simulated by BART's
commands.  The settings are those of BART's test, but for the smoothness of the
field (``-b222:32``) and without its filter of k-space.  One program per run
(``SIDE=64`` in the environment for a smaller one)::

    python bench_bart_inversion_echoes.py FOLDER prepare
    python bench_bart_inversion_echoes.py FOLDER bart [cpu|cuda]
    python bench_bart_inversion_echoes.py FOLDER mrlang [cpu|cuda]
    python bench_bart_inversion_echoes.py FOLDER compare

A40 (BART's whole program, mrlang's fit): BART 103.0 s, 5006 MiB of the card;
mrlang 44.9 s, 886 MiB, of which 545 were held before.  Two threads of a
processor at 64 x 64: BART 1714 s, 794 MiB; mrlang 366 s, 359 MiB.  The maps
are the same: T1 of water within 0.4 points of each other in every tube, and
1 % of the truth at 128 x 128.
"""

import os
import resource
import sys
import time

import torch
from bench_bart_t1 import bart, card, read, said, scales, write

SIDE = int(os.environ.get("SIDE", 128))
COILS, ECHOES, SPACING = 6, 7, 1.6e-3  # s
TIMES, SPOKES, TR = 27, 10, 0.0127
SHOTS = TIMES * SPOKES
#: Seconds, tube by tube, the water around them first; fat has 0.3 everywhere.
T1 = [2.5, 2.0, 1.75, 1.5, 1.25, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 1.4, 1.6, 1.2]
T2 = [0.05, 0.08, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.05, 0.035, 0.03, 0.06]
T2 += [0.02, 0.05, 0.04]
T1_FAT, FAT, FIELD = 0.3, 0.2, 30.0
#: Of R1* of water and fat, R2* and the field.
SCALE = {"R1s": 1.0, "R1s_fat": 1.0, "R2": 50.0, "field": 50.0}
SCALE |= {"Mss_fat": 0.5, "M0_fat": 0.5}
#: ``moba -o1.25``: the maps are fitted on a field of view this much larger.
WIDER = 1.25
GRID = int(SIDE * WIDER)
#: ``moba -i12 -C300 -R3 -s0.95``, as BART's own test
SETTINGS = {"iters": 12, "alpha": 1.0, "redu": 3.0, "cg_iters": 300, "step": 0.95}


def prepare() -> None:
    way = f"-x{2 * SIDE} -y{SPOKES} -t{TIMES} -r -D -E -G -s2 -e{ECHOES} -c"
    bart("traj", *way.split(), "a")
    # (inversions, echoes, spokes, samples, 3)
    k = 0.5 * read("a").reshape(TIMES, ECHOES, SPOKES, 2 * SIDE, 3)
    shots = k.transpose(1, 2).reshape(1, SHOTS, ECHOES, 1, 2 * SIDE, 3)
    write("b", shots.movedim(1, 2).reshape(ECHOES, 1, 1, SHOTS, 2 * SIDE, 3))
    bart("phantom", "--NIST", f"-s{COILS}", "-b", "-k", "-t", "b", "a")
    shapes = read("a").reshape(len(T1), ECHOES, COILS, SHOTS, 2 * SIDE)
    ksp = torch.zeros(shapes.shape[1:], dtype=torch.complex64)
    for i, (t1, t2) in enumerate(zip(T1, T2, strict=True)):
        maps = f"-d{FAT} -1 {t1}:{t1}:1 -2 {t2}:{t2}:1 -0 {FIELD}:{FIELD}:1"
        train = f"-I -C -r{TR} -e{SPACING} -n{SHOTS * (ECHOES + 1)} -m{ECHOES + 1}"
        bart(
            "signal",
            *train.split(),
            *maps.split(),
            *f"-4 {T1_FAT}:{T1_FAT}:1 a".split(),
        )
        curve = read("a").reshape(ECHOES + 1, SHOTS)[1:]  # the first is at 0 s
        ksp += shapes[i] * curve[:, None, :, None]
    ksp = ksp.reshape(ECHOES, COILS, TIMES, SPOKES, 2 * SIDE).permute(2, 0, 1, 3, 4)
    # BART's dimensions: echoes are 9, inversion times 5.
    write(
        "b",
        ksp.transpose(0, 1).reshape(ECHOES, 1, 1, 1, TIMES, 1, COILS, SPOKES, -1, 1),
    )
    bart("noise", "-n", 1, "-s", 42, "b", "data")
    write(
        "traj", k.transpose(0, 1).reshape(ECHOES, 1, 1, 1, TIMES, 1, 1, SPOKES, -1, 3)
    )
    bart("phantom", "--NIST", f"-x{SIDE}", "-b", "tubes")
    bart("morphop", "-e", 3, "tubes", "rois")
    after, echoes = times()
    write("TI", after.reshape(TIMES, *(1,) * 5).to(torch.complex64))
    write("TE", echoes.reshape(ECHOES, *(1,) * 9).to(torch.complex64))
    for name in ("a", "b"):
        for end in (".hdr", ".cfl"):
            os.remove(name + end)


def times() -> tuple[torch.Tensor, torch.Tensor]:
    """The middle of each image's spokes, and the echoes."""
    after = TR * (SPOKES * torch.arange(TIMES) + (SPOKES - 1) / 2)
    return after, SPACING * torch.arange(1, ECHOES + 1)


def run_bart(device: str) -> None:
    options = ["-D", "-m7", "--img_dims", f"{GRID}:{GRID}:1", "--other"]
    options.append("pinit=1:1:1:0.5:0.5:1:50:0,pscale=1:1:1:0.5:0.5:1:50:50,echo=TE")
    options += "--scale_data=750. --scale_psf=500. --normalize_scaling".split()
    options += f"-i12 -C300 -s0.95 -B0. -d4 -o{WIDER} -R3 -b222:32".split()
    options += ["-g"] * (device == "cuda")
    start = time.time()
    with card(device) as held:
        bart("moba", *options, "-t", "traj", "data", "TI", "bart_maps", "bart_sens")
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(
        f"BART, {device}: {time.time() - start:.1f} s, "
        f"peak {peak:.0f} MiB of RAM{said(held)}"
    )


def run_mrlang(device: str) -> None:
    import mrlang as mr

    P, images = mr.priors, TIMES * ECHOES
    y = read("data").reshape(ECHOES, TIMES, COILS, -1).permute(2, 1, 0, 3)
    y = y.reshape(COILS, images, -1).contiguous().to(device)
    k = read("traj").real.reshape(ECHOES, TIMES, -1, 3)[..., :2].transpose(0, 1)
    k = WIDER * k.reshape(images, -1, 2).contiguous().to(device)
    data, psf = scales(y, k, (GRID, GRID))
    data, psf = data * 750 / 5000, psf * 500 / 1000  # its scales are of 5000, 1000
    after, echoes = times()
    M = mr.InversionMultiEcho(
        *(after, echoes, (GRID, GRID)),
        fat=mr.fat_signal(echoes, 3.0),
        scale=SCALE,
        smooth=(222.0, 32.0),
    )
    G = mr.JointCoils(M, COILS)
    F = psf**0.5 * (mr.DynamicNUFFT(k, G.oshape) @ G)
    y = data / psf**0.5 * y
    wavelets = P.Wavelet((-2, -1), 1.0, joint_axes=0)
    above = P.Parts((3, P.RealAbove(0.0)), (4, None))  # R2* and both R1*
    x0 = G.initial(0.0, *[1.0] * 7, device=y.device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with card(device) as held:
        x = mr.irgnm(
            *(F, y, x0),
            cg_tol=0.01,
            prior=P.Parts(
                (1, None), (7, P.Successive(wavelets, above)), (G.pages, None)
            ),
            ridge=torch.tensor([1.0] + [0.0] * 7 + [1.0] * G.pages).reshape(-1, 1, 1),
            **SETTINGS,
        )
        if device == "cuda":
            torch.cuda.synchronize()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    line = f"mrlang, {device}: {time.time() - start:.1f} s, peak {peak:.0f} MiB of RAM"
    if device == "cuda":
        line += f", {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB by PyTorch"
    print(line + said(held))
    p = G.split(x)[0]
    maps = M.T1(p) | {n: v for n, v in M.split(p).items() if n in ("R2", "field")}
    torch.save({n: v.cpu().clone() for n, v in maps.items()}, "mrlang.pt")


def cut(maps: torch.Tensor) -> torch.Tensor:
    first = (GRID - SIDE) // 2
    return maps[..., first : first + SIDE, first : first + SIDE]


def compare() -> None:
    rois = read("rois").real.reshape(len(T1), SIDE, SIDE) > 0
    found = {"mrlang": {n: cut(m) for n, m in torch.load("mrlang.pt").items()}}
    if os.path.exists("bart_maps.cfl"):
        b = cut(read("bart_maps").squeeze())
        t1 = [(b[i + 1].abs() / (b[i].abs() * b[i + 2].abs())) for i in (0, 3)]
        maps = {"T1": t1[0], "T1_fat": t1[1], "R2": b[6].real, "field": b[7].real}
        found["BART"] = maps
    print("tube  T1 [s], R2* [1/s] | T1, T1 of fat, R2* [%], field [Hz] off")
    for i in range(len(T1)):
        line = f"{i:4d}  {T1[i]:5.2f} {1 / T2[i]:5.1f}"
        for name, m in found.items():
            line += f" | {name}"
            m = {n: float(v[rois[i]].median()) for n, v in m.items()}
            known = {"T1": T1[i], "T1_fat": T1_FAT, "R2": 1 / T2[i]}
            for n, v in known.items():
                line += f" {100 * (m[n] / v - 1):+6.2f}"
            line += f" {m['field'] - FIELD:+5.2f}"
        print(line)


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    os.chdir(folder)
    run = {"prepare": prepare, "bart": run_bart, "mrlang": run_mrlang}
    run.get(what, compare)(*more or ["cpu"] * (what in ("bart", "mrlang")))
