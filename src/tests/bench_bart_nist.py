"""BART's reconstruction with the Bloch equations from measured data, by BART
and by mrlang: T1 and T2 of the NIST phantom, times and peak memory.

``05b_IR-bSSFP_NIST`` of github.com/mrirecon/bloch-moba (Scholand et al., Magn
Reson Med 2023), its model with a slice profile and the scanner's inversion
pulse: 1000 pulses of an inversion-recovery bSSFP train at 3 T, one
golden-angle spoke after each, 10 averaged in an image, gradient delays from
the data, 3 virtual coils, and a measured map of the flip angle.  R1, M0, R2
and the coil maps together, wavelets on the normalized maps, 12 Newton steps.

``FOLDER`` holds ``data_05b_kspace`` and ``data_05b_b1map`` (.cfl and .hdr) of
https://zenodo.org/records/7654462; ``REGIONS`` is ``05b_IR-bSSFP_NIST`` of a
clone of that repository, with the outlines of the tubes and their reference
values.  One program per run::

    python bench_bart_nist.py FOLDER prepare
    python bench_bart_nist.py FOLDER bart [cpu|cuda]
    python bench_bart_nist.py FOLDER mrlang [cpu|cuda]
    python bench_bart_nist.py FOLDER compare REGIONS

T2 of tubes 4 to 10 comes out 5 to 30 % low, by BART and in the paper too.  Judge
by tubes 1 to 10: the spin echoes behind the reference values of the others (TE 15,
55 ms, ...) end in noise.  With T1 and T2 fixed at the reference, a wait 20 to 30 ms
longer after the inversion and a field of 20 to 40 Hz explain most of the misfit; so
would a larger flip angle.  The data hold no map of the field, so the model has none.
"""

import math
import os
import resource
import sys
import time

import torch
from bench_bart_t1 import bart, card, read, said, scales, write

# ``func/opts_sp.sh``
SIDE, PULSES, COILS, SPOKES = 192, 1000, 3, 10
IMAGES = PULSES // SPOKES
FLIP, TR, TE, RF = 45.0, 4.88e-3, 2.44e-3, 1e-3
INVERSION, SPOILER = 10e-3, 5e-3
GRADIENT, THICKNESS, NOMINAL, SPINS = 0.019, 0.02, 0.005, 21  # T/m, m, m
T2_SCALE = 30.0
SETTINGS = {"iters": 12, "alpha": 1.0, "alpha_min": 0.0005, "redu": 3.0}
#: ``VOXELWISE=0.02,5,3``: solve the steps by `mr.Voxelwise` with these.
VOXELWISE = [float(v) for v in os.environ.get("VOXELWISE", "").split(",") if v]
SETTINGS |= {"cg_iters": 250, "step": 0.95, "relax": (4, 0.5)}


def prepare() -> None:
    """``func/prepare_data.sh`` and ``b1map/load_b1map.sh``."""
    # Cut and reshaped here: bartorch's command line takes the numbers of
    # BART's ``extract``, ``reshape`` and ``resize`` for files.
    bart("cc", "-p", COILS, "-A", "data_05b_kspace", "a")
    lines = read("a").reshape(PULSES, COILS, 2 * SIDE)
    way = f"-x{2 * SIDE} -y1 -s7 -G -t{PULSES} -D -r".split()
    bart("traj", *way, "a")
    # The last 150 spokes, latest first.
    latest = lines[-150:].flip(0).transpose(0, 1)
    write("steady", latest.reshape(COILS, 150, 2 * SIDE, 1))
    write("ideal", read("a").reshape(PULSES, 2 * SIDE, 3)[-150:].flip(0))
    delays = bart("estdelay", "-R", "ideal", "steady", capture_output=True, text=True)
    delays = delays.stdout.strip().split("\n")[-1]
    print("gradient delays", delays)
    bart("traj", *way, "-O", "-q", delays, "a")
    write("traj", 0.5 * read("a").reshape(IMAGES, 1, 1, SPOKES, 2 * SIDE, 3))
    data = lines.reshape(IMAGES, SPOKES, COILS, 2 * SIDE).transpose(1, 2)
    write("data", data.reshape(IMAGES, 1, COILS, SPOKES, 2 * SIDE, 1))
    bart("index", 5, IMAGES, "a")
    bart("scale", TR * SPOKES, "a", "TI")
    # The map of the flip angle: arccos(prepared / not) / 80 degrees.
    raw = read("data_05b_b1map").squeeze()  # (2, coils, phase, frequency)
    phase, frequency = raw.shape[-2:]  # phase is SIDE
    missing = 2 * phase - frequency
    whole = torch.zeros(*raw.shape[:-1], 2 * phase, dtype=raw.dtype)
    whole[..., missing:] = raw
    whole[..., :missing] = raw[..., frequency - missing :].flip(-1)
    write("b", whole.reshape(2, 1, 1, 1, 1, 1, 1, -1, 1, phase, 2 * phase))
    bart("ecalib", "-c", 0, "-m", 1, "b", "sens")
    bart("pics", "-e", "-S", "-d", 0, "b", "sens", "a")
    images = read("a").reshape(2, phase, 2 * phase)[..., phase // 2 : -phase // 2]
    ratio = (images[1] / images[0]).real.clamp(-1, 1)
    b1 = torch.nan_to_num(torch.arccos(ratio) / math.radians(80.0))
    write("b1map", b1.T.to(torch.complex64))
    for name in ("a", "b", "steady", "ideal", "sens"):
        for end in (".hdr", ".cfl"):
            os.remove(name + end)


def run_bart(device: str) -> None:
    train = f"IR-BSSFP,TR={TR},TE={TE},FA={FLIP},Trf={RF},BWTP=4,ipl={INVERSION},"
    train += f"ppl={TE},sl-grad={GRADIENT},isp={SPOILER},av-spokes={SPOKES},"
    train += f"slice-thickness={THICKNESS},nom-slice-thickness={NOMINAL},"
    train += f"Nspins={SPINS}"
    options = ["--bloch", "--sim", "STM", "--img_dims", f"{SIDE}:{SIDE}:1"]
    options += ["--seq", train]
    options += ["--other", f"pinit=1:1:1:0,pscale=1:1:{T2_SCALE:g}:0,b1map=b1map"]
    options += "--scale_data=5000. --scale_psf=1000. --normalize_scaling".split()
    options += "-i12 -C250 -s0.95 -B0.001 -d4 -o1 -R3 -j0.0005 -N".split()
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


def inverted(train, parts: int = 100):
    """BART's hyperbolic secant (``src/seq/pulse.c``: 14 uT, 800/s, mu 4.9) as
    short pulses between which the tissue relaxes."""
    peak, beta, mu = 2 * math.pi * 42.577478e6 * 14e-6, 800.0, 4.9
    dt = INVERSION / parts
    for i in range(parts):
        sech = 1 / math.cosh(beta * ((i + 0.5) * dt - INVERSION / 2))
        train.wait(dt / 2).pulse(peak * sech * dt, mu * math.log(sech)).wait(dt / 2)
    return train


def sequence():
    """The train with the mean over each image's spokes, its slice profile and
    BART's scale of the signal."""
    import mrlang as mr

    shape, a = mr.PulseShape.sinc(1e3 * RF, 4.0, samples=240), math.radians(FLIP)
    train = inverted(mr.Train()).spoil().wait(SPOILER)
    train.pulse(a / 2, math.pi, shape, parts=6).wait(TE - RF)
    for i in range(PULSES):
        train.pulse(a, math.pi * (i % 2), shape, parts=6).wait(TE - RF)
        train.sample(math.pi * (i % 2)).wait(TR - TE)
    selected = 4 / RF / (42.577478e6 * GRADIENT)  # m
    made = mr.EPGSequence(
        train, states=1, slice_samples=SPINS, slice_extent=THICKNESS / selected
    )
    # As in bench_bart_bloch.py.
    made.receiver = -1j * THICKNESS / NOMINAL / math.sin(a / 2)
    means = torch.zeros(IMAGES, PULSES)
    for i in range(IMAGES):
        means[i, i * SPOKES : (i + 1) * SPOKES] = 1 / SPOKES
    return made, means


def run_mrlang(device: str) -> None:
    import mrlang as mr

    P = mr.priors
    y = read("data").reshape(IMAGES, COILS, -1).transpose(0, 1).contiguous()
    k = read("traj").real.reshape(IMAGES, -1, 3)[..., :2].contiguous()
    b1 = read("b1map").real.reshape(SIDE, SIDE).contiguous()
    y, k = y.to(device), k.to(device)
    data, psf = scales(y, k, (SIDE, SIDE))
    train, means = sequence()
    M = train.operator(
        *((SIDE, SIDE), "T1", "T2"),
        known={"B1": b1},
        rates=("T1", "T2"),
        scale={"T2": T2_SCALE},
        basis=means,
    )
    G = mr.JointCoils(M, COILS)
    F = psf**0.5 * (mr.DynamicNUFFT(k, G.oshape) @ G)
    y = data / psf**0.5 * y
    maps = P.Successive(
        P.Normalized(P.Wavelet((-2, -1), 1.0, joint_axes=0)),
        P.Parts((2, P.RealAbove(1e-3)), (1, None)),
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with card(device) as held:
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
    line = f"mrlang, {device}: {time.time() - start:.1f} s, peak {peak:.0f} MiB of RAM"
    if device == "cuda":
        line += f", {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB by PyTorch"
    print(line + said(held))
    torch.save(x.cpu(), "mrlang.pt")


def compare(regions: str) -> None:
    known = {}
    with open(os.path.join(regions, "ref_values_nist.txt")) as f:
        for line in f:
            tube, t1, _, t2, _ = map(float, line.split())
            known[int(tube)] = 1e3 * t1, 1e3 * t2
    x = torch.load("mrlang.pt").real
    found = {"mrlang": (1e3 / x[0], 1e3 / (T2_SCALE * x[1]))}
    if os.path.exists("bart_maps.cfl"):
        maps = read("bart_maps").squeeze().real
        found["BART"] = 1e3 / maps[0], 1e3 / maps[2]
    print("tube  T1 [ms]  T2 [ms] | median T1 and T2 found [ms]")
    for i in range(14):
        # The outlines begin with the last tube.
        roi = read(os.path.join(regions, "vertices", f"v{13 - i:03d}")).real > 0
        roi = roi.reshape(SIDE, SIDE)
        t1, t2 = known[i + 1]
        line = f"{i + 1:4d}  {t1:7.0f}  {t2:7.0f}"
        for name, (a, b) in found.items():
            line += f" | {name} {float(a[roi].median()):7.1f} "
            line += f"{float(b[roi].median()):7.1f}"
        print(line)


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    more = [os.path.abspath(m) if what == "compare" else m for m in more]
    os.chdir(folder)
    run = {"prepare": prepare, "bart": run_bart, "mrlang": run_mrlang}
    run.get(what, compare)(*more or ["cpu"] * (what in ("bart", "mrlang")))
