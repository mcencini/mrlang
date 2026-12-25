"""BART's reconstruction with the Bloch equations, by BART and by mrlang: T1
and T2 maps against known values, times and peak memory.

``05a_IR-bSSFP_NIST_simulation`` of github.com/mrirecon/bloch-moba (Scholand et
al., Magn Reson Med 2023): a digital NIST phantom behind an inversion-recovery
bSSFP train of 1000 pulses with a slice profile, one golden-angle spoke after
each, 3 virtual coils.  R1, M0, R2 and the coil maps together, wavelets on the
normalized maps, 15 Newton steps of which the first 4 go half way.  All data
are simulated by BART's own commands, by its ODE solver on 31 slice positions
and with noise; both programs reconstruct with 21.

mrlang solves BART's problem: all 1000 images, each with its own spoke.  With a
number of ``coefficients`` it solves another one, in which the images are
combinations of that many: a choice of the user's, not made anywhere else.
One program per run::

    python bench_bart_bloch.py FOLDER prepare
    python bench_bart_bloch.py FOLDER bart [cpu|cuda]
    python bench_bart_bloch.py FOLDER mrlang [cpu|cuda] [coefficients] [8G]
    python bench_bart_bloch.py FOLDER compare [coefficients]
"""

import math
import os
import resource
import sys
import time

import torch
from bench_bart_t1 import bart, called, card, limited, read, said, scales

# ``func/opts.sh``
SIDE, PULSES, COILS = 192, 1000, 3
FLIP, TR, TE, RF, SPOILER = 45.0, 4.88e-3, 2.44e-3, 1e-3, 15e-3
GRADIENT, THICKNESS, NOMINAL, SPINS = 0.012, 0.02, 0.005, 21  # T/m, m, m
T2_SCALE = 30.0
PARTS = 6  # of a pulse, between which the tissue relaxes
#: Seconds, tube by tube, the water around them first (``simulation.sh``).
T1 = "3 2.965 2.224 1.934 1.582 1.529 1.047 0.839 0.630 0.455 0.310 0.327 0.196"
T1 = [float(t) for t in (T1 + " 0.139 0.116").split()]
T2 = "1 1.450 0.388 0.271 0.183 0.175 0.098 0.071 0.049 0.033 0.023 0.018 0.018"
T2 = [float(t) for t in (T2 + " 0.026 0.006").split()]
#: ``moba -i15 -C250 -s0.95 -R3 -j0.0005 --pusteps 4 --ratio 0.5``
SETTINGS = {"iters": 15, "alpha": 1.0, "alpha_min": 0.0005, "redu": 3.0}
#: ``VOXELWISE=0.02,5,3``: solve the steps by `mr.Voxelwise` with these.
VOXELWISE = [float(v) for v in os.environ.get("VOXELWISE", "").split(",") if v]
SETTINGS |= {"cg_iters": 250, "step": 0.95, "relax": (4, 0.5)}


def prepare() -> None:
    way = f"-x{2 * SIDE} -y1 -s7 -c -G -t{PULSES} -D -r".split()
    bart("traj", *way, "a")
    bart("scale", "--", 0.5, "a", "b")
    bart("transpose", 5, 10, "b", "traj")  # one pulse after the other
    train = f"IR-BSSFP,TR={TR},TE={TE},FA={FLIP},Nrep={PULSES},Trf={RF},BWTP=4,"
    train += f"ipl=0.01,ppl={TE},sl-grad={GRADIENT},isp=0.005,"
    train += f"slice-thickness={THICKNESS},Nspins=31"
    for i, (t1, t2) in enumerate(zip(T1, T2, strict=True)):
        times = ("-1", f"{t1}:{t1}:1", "-2", f"{t2}:{t2}:1")
        bart("sim", "--ODE", "--seq", train, *times, f"tube{i}")
    bart("join", 6, *(f"tube{i}" for i in range(len(T1))), "curves")
    bart("phantom", "--NIST", "-s8", "-b", "-k", "-t", "traj", "shapes")
    bart("fmac", "-s", 64, "shapes", "curves", "ksp")
    bart("noise", "-n", 1, "-s", 42, "ksp", "noisy")
    bart("cc", "-p", COILS, "-A", "noisy", "data")
    bart("phantom", "--NIST", f"-x{SIDE}", "-b", "tubes")
    bart("morphop", "-e", 3, "tubes", "rois")
    bart("index", 5, PULSES, "a")
    bart("scale", TR, "a", "TI")
    for name in ("a", "b", "ksp", "noisy", "shapes"):
        for end in (".hdr", ".cfl"):
            os.remove(name + end)


def run_bart(device: str) -> None:
    train = f"IR-BSSFP,TR={TR},TE={TE},FA={FLIP},Trf={RF},BWTP=4,pinv,ipl=0,"
    train += f"ppl={TE},sl-grad={GRADIENT},isp={SPOILER},av-spokes=1,"
    train += f"slice-thickness={THICKNESS},nom-slice-thickness={NOMINAL},"
    train += f"Nspins={SPINS}"
    options = ["--bloch", "--sim", "STM", "--img_dims", f"{SIDE}:{SIDE}:1"]
    options += ["--seq", train]
    options += ["--other", f"pinit=1:1:1:0,pscale=1:1:{T2_SCALE:g}:0"]
    options += "--scale_data=5000. --scale_psf=1000. --normalize_scaling".split()
    options += "-i15 -C250 -s0.95 -B0.001 -d4 -o1 -R3 -j0.0005 -N".split()
    options += "--pusteps 4 --ratio 0.5".split()
    options += ["-g"] * (device == "cuda")
    start = time.time()
    with card(device) as held:
        bart("moba", *options, "-t", "traj", "data", "TI", "bart_maps", "bart_sens")
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(
        f"BART, {device}: {time.time() - start:.1f} s, "
        f"peak {peak:.0f} MiB of RAM{said(held)}"
    )


def sequence():
    """The train, its slice profile and BART's scale of the signal."""
    import mrlang as mr

    shape, a = mr.PulseShape.sinc(1e3 * RF, 4.0, samples=240), math.radians(FLIP)
    train = mr.Train().invert().wait(SPOILER)
    train.pulse(a / 2, math.pi, shape, parts=PARTS).wait(TE - RF)
    for i in range(PULSES):
        train.pulse(a, math.pi * (i % 2), shape, parts=PARTS).wait(TE - RF)
        train.sample(math.pi * (i % 2)).wait(TR - TE)
    selected = 4 / RF / (42.577478e6 * GRADIENT)  # m
    made = mr.EPGSequence(
        train, states=1, slice_samples=SPINS, slice_extent=THICKNESS / selected
    )
    # Relative to 1 mm of slice and to the steady state (``blochfun.c``), and
    # turned from the imaginary axis, where these pulses leave it, to the real.
    made.receiver = -1j * THICKNESS / NOMINAL / math.sin(a / 2)
    return made


def basis(size: int) -> torch.Tensor:
    """The leading singular vectors of trains over T1 and T2."""
    t1 = torch.logspace(math.log10(80), math.log10(4000), 40)
    t2 = torch.logspace(math.log10(4), math.log10(2000), 40)
    t1, t2 = (t.flatten() for t in torch.meshgrid(t1, t2, indexing="ij"))
    curves = sequence()(t1[t2 <= t1], t2[t2 <= t1]).real
    U, s, _ = torch.linalg.svd(curves / curves.norm(dim=0), full_matrices=False)
    print("singular values", " ".join(f"{float(v / s[0]):.1e}" for v in s[: size + 1]))
    return U[:, :size].mT.contiguous()


def load(device: str):
    y = read("data").reshape(PULSES, COILS, 1, 2 * SIDE).transpose(0, 1)
    k = read("traj").real.reshape(PULSES, 1, 2 * SIDE, 3)[..., :2]
    return y.contiguous().to(device), k.contiguous().to(device)


def run_mrlang(device: str, size: int | None, budget: str | None) -> None:
    import mrlang as mr

    P = mr.priors
    y, k = load(device)
    data, psf = scales(y, k, (SIDE, SIDE))
    print(f"scales {data:.4f} {psf:.4f}")
    B = None if size is None else basis(size).to(device)
    M = sequence().operator(
        (SIDE, SIDE), "T1", "T2", rates=("T1", "T2"), scale={"T2": T2_SCALE}, basis=B
    )
    G = mr.JointCoils(M, COILS)
    if B is None:
        E = mr.DynamicNUFFT(k, G.oshape)
    else:
        E = mr.NUFFT(k, G.oshape, basis=B)
    F = psf**0.5 * (E @ G)
    y = data / psf**0.5 * y
    maps = P.Successive(
        P.Normalized(P.Wavelet((-2, -1), 1.0, joint_axes=0)),
        P.Parts((2, P.RealAbove(1e-3)), (1, None)),
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with card(device) as held, limited(budget):
        x = mr.irgnm(
            *(F, y, G.initial(1.0, 1 / T2_SCALE, 1.0, device=y.device)),
            cg_tol=1e-3,
            prior=P.Parts((3, maps), (G.pages, None)),
            ridge=torch.tensor([0.0] * 3 + [1.0] * G.pages).reshape(-1, 1, 1),
            precond=mr.Voxelwise(*VOXELWISE) if VOXELWISE else None,
            **SETTINGS,
        )
        if device == "cuda":
            torch.cuda.synchronize()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    line = f"mrlang, {device}, {called(size)}: {time.time() - start:.1f} s, "
    line += f"peak {peak:.0f} MiB of RAM"
    if device == "cuda":
        line += f", {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB by PyTorch"
    print(line + said(held) + (f", budget {budget}" if budget else ""))
    torch.save(x.cpu(), f"mrlang_{size or 'all'}.pt")


def compare(size: int | None) -> None:
    rois = read("rois").real.reshape(len(T1), SIDE, SIDE) > 0
    ours = torch.load(f"mrlang_{size or 'all'}.pt")
    found = {"mrlang": (1 / ours[0].real, 1 / (T2_SCALE * ours[1].real))}
    if os.path.exists("bart_maps.cfl"):
        maps = read("bart_maps").squeeze()
        if float(maps[0].abs().std()) < 1e-6:
            raise SystemExit("BART's maps are flat: it did not finish")
        found["BART"] = (1 / maps[0].real, 1 / maps[2].real)
    print("tube  T1 [ms]  T2 [ms] | mean and deviation of T1 and T2, in %")
    for i in range(1, len(T1)):  # the water is not of interest
        line = f"{i:4d}  {1e3 * T1[i]:7.0f}  {1e3 * T2[i]:7.0f}"
        for name, (t1, t2) in found.items():
            line += f" | {name}"
            for t, true in ((t1, T1[i]), (t2, T2[i])):
                off = 100 * (t[rois[i]] / true - 1)
                line += f" {float(off.mean()):+6.1f} ({float(off.std()):.1f})"
        print(line)


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    os.chdir(folder)
    if what == "prepare":
        prepare()
    elif what == "bart":
        run_bart(*(more or ["cpu"]))
    elif what == "mrlang":
        numbers = [int(r) for r in more if r.isdigit()]
        budget = next((r for r in more if r.endswith("G")), None)
        device = "cuda" if "cuda" in more else "cpu"
        run_mrlang(device, *(numbers or [None]), budget)
    else:
        compare(int(more[0]) if more else None)
