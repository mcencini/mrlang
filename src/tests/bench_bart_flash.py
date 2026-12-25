"""BART's fit of T1 and the flip angle with the Bloch equations, by BART and by
mrlang: maps against known values, times and peak memory.

``04a_IR-FLASH_num_phantom`` of github.com/mrirecon/bloch-moba (Scholand et
al., Magn Reson Med 2023), model ``Bloch``: a digital phantom behind an
inversion-recovery FLASH train of 1000 pulses with a slice profile, one
golden-angle spoke after each, 5 virtual coils; 15 spokes make an image, whose
signal is the mean of theirs.  R1, M0, a smooth map of the flip angle and the
coil maps together, wavelets on R1 and M0, 10 Newton steps.  The other model of
the example, ``looklocker`` (``moba -P``), has the relaxation that the readout
adds in the place of the flip angle, and a formula for the signal.  The data are
simulated by BART's own commands with a real inversion and 41 slice positions;
both programs reconstruct with one position and a perfect inversion.

One program per run::

    python bench_bart_flash.py FOLDER prepare
    python bench_bart_flash.py FOLDER bart cpu|cuda [bloch|looklocker]
    python bench_bart_flash.py FOLDER mrlang cpu|cuda [bloch|looklocker]
    python bench_bart_flash.py FOLDER compare [bloch|looklocker]
"""

import math
import os
import resource
import sys
import time

import torch
from bench_bart_t1 import bart, card, read, said, scales, write

# ``func/opts.sh``
SIDE, PULSES, COILS, SPOKES = 192, 1000, 5, 15
IMAGES = PULSES // SPOKES
FLIP, TR, TE, RF = 6.0, 4.1e-3, 1.84e-3, 1e-3
#: Seconds, tube by tube, the water around them last (``simulation.sh``).
T1 = [3, 0.311, 0.458, 0.633, 0.805, 1.1158, 1.441, 3]
T2 = [1, 0.046, 0.081, 0.101, 0.132, 0.138, 0.166, 1]
DELAY = 0.015  # of the inversion, which the model does not know
B1_SCALE, SMOOTH = 0.1, (44.0, 22.0)
ADDED_SCALE = 0.2  # of the relaxation that the readout adds
#: ``moba -i10 -C250 -s0.95 -R3 -j0.0025``
SETTINGS = {"iters": 10, "alpha": 1.0, "alpha_min": 0.0025, "redu": 3.0}
#: ``VOXELWISE=0.02,5,3``: solve the steps by `mr.Voxelwise` with these.
VOXELWISE = [float(v) for v in os.environ.get("VOXELWISE", "").split(",") if v]
SETTINGS |= {"cg_iters": 250, "step": 0.95}


def prepare() -> None:
    used = IMAGES * SPOKES
    bart("traj", *f"-x{2 * SIDE} -y1 -s7 -c -G -t{PULSES} -D -r".split(), "a")
    # Cut and reshaped here: bartorch's command line takes the numbers of
    # BART's ``extract`` and ``reshape`` for files.
    k = 0.5 * read("a").reshape(PULSES, 2 * SIDE, 3)[:used]
    write("traj", k.reshape(IMAGES, 1, 1, SPOKES, 2 * SIDE, 3))
    train = f"IR-FLASH,TR={TR},TE={TE},FA={FLIP},Nrep={used},Trf={RF},BWTP=4,"
    train += "ipl=0.01,ppl=0,sl-grad=0.012,isp=0.005,slice-thickness=0.03,Nspins=41"
    for i, (t1, t2) in enumerate(zip(T1, T2, strict=True)):
        times = ("-1", f"{t1}:{t1}:1", "-2", f"{t2}:{t2}:1")
        bart("sim", "--ODE", "--seq", train, *times, f"tube{i}")
    bart("join", 6, *(f"tube{i}" for i in range(len(T1))), "curves")
    bart("phantom", "--SONAR", "-s8", "-b", "-k", "-t", "traj", "a")
    shapes = read("a").squeeze()  # (tubes, images, coils, spokes, samples)
    curves = read("curves").reshape(len(T1), IMAGES, 1, SPOKES, 1)
    ksp = (shapes * curves).sum(0)
    write("b", ksp.reshape(IMAGES, 1, -1, SPOKES, 2 * SIDE, 1))
    bart("noise", "-n", 1, "-s", 42, "b", "a")
    bart("cc", "-p", COILS, "-A", "a", "data")
    bart("phantom", "--SONAR", f"-x{SIDE}", "-b", "tubes")
    bart("morphop", "-e", 3, "tubes", "rois")
    bart("index", 5, IMAGES, "a")
    bart("scale", TR * SPOKES, "a", "TI")
    # The middle of each image's spokes, which only the formula reads.
    write("TI", read("TI") + TR * (SPOKES // 2))
    for name in ("a", "b"):
        for end in (".hdr", ".cfl"):
            os.remove(name + end)


def run_bart(device: str, model: str = "bloch") -> None:
    train = f"IR-FLASH,TR={TR},TE={TE},FA={FLIP},Trf={RF},BWTP=4,pinv,ipl=0,"
    train += f"ppl=0,isp=0,av-spokes={SPOKES}"
    smooth = f"b1-sobolev-a={SMOOTH[0]:g},b1-sobolev-b={SMOOTH[1]:g}"
    if model == "bloch":
        options = ["--bloch", "--sim", "STM", "--seq", train]
        other = f"pinit=1:1:1:0,pscale=1:1:1:{B1_SCALE:g}"
    else:
        options = ["-P", "--seq", f"TR={TR},FA={FLIP}"]
        other = f"pinit=1:1:0:1,pscale=1:1:{ADDED_SCALE:g}:1"
    options += ["--other", f"{other},{smooth}", "--img_dims", f"{SIDE}:{SIDE}:1"]
    options += "--scale_data=5000. --scale_psf=1000. --normalize_scaling".split()
    options += "-i10 -C250 -s0.95 -B0.001 -d4 -o1 -R3 -j0.0025 -N".split()
    options += ["-g"] * (device == "cuda")
    start = time.time()
    with card(device) as held:
        bart("moba", *options, "-t", "traj", "data", "TI", f"bart_{model}", "bart_sens")
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(
        f"BART, {model}, {device}: {time.time() - start:.1f} s, "
        f"peak {peak:.0f} MiB of RAM{said(held)}"
    )


def sequence():
    """The train, with the mean over each image's spokes, and BART's scale of
    the signal (``blochfun.c``), turned to the real axis."""
    import mrlang as mr

    shape, a = mr.PulseShape.sinc(1e3 * RF, 4.0, samples=240), math.radians(FLIP)
    train = mr.Train().invert()
    for _ in range(IMAGES * SPOKES):
        train.pulse(a, 0.0, shape, parts=6).wait(TE - RF)
        train.sample(0.0).wait(TR - TE).spoil()
    made = mr.EPGSequence(train, states=1)
    made.receiver = -1j / math.sin(a)
    means = torch.zeros(IMAGES, IMAGES * SPOKES)
    for i in range(IMAGES):
        means[i, i * SPOKES : (i + 1) * SPOKES] = 1 / SPOKES
    return made, means


def model(name: str):
    import mrlang as mr

    if name == "looklocker":
        times = read("TI").real.flatten()
        given = {"tr": TR, "flip": math.radians(FLIP), "scale": ADDED_SCALE}
        M = mr.LookLockerT1(times, (SIDE, SIDE), **given)
        return M, mr.SmoothUnknown(M.ishape, 0, *SMOOTH)
    train, means = sequence()
    M = train.operator(
        (SIDE, SIDE),
        *("B1", "T1"),
        known={"T2": 1000.0},  # BART holds it with FLASH
        rates=("T1",),
        scale={"B1": B1_SCALE},
        around={"B1": 1.0},
        basis=means,
    )
    return M, mr.SmoothUnknown(M.ishape, 0, *SMOOTH)


def run_mrlang(device: str, name: str = "bloch") -> None:
    import mrlang as mr

    P = mr.priors
    y = read("data").reshape(IMAGES, COILS, -1).transpose(0, 1).contiguous()
    k = read("traj").real.reshape(IMAGES, -1, 3)[..., :2].contiguous()
    y, k = y.to(device), k.to(device)
    data, psf = scales(y, k, (SIDE, SIDE))
    M, S = model(name)
    G = mr.JointCoils(M @ S, COILS)
    F = psf**0.5 * (mr.DynamicNUFFT(k, G.oshape) @ G)
    y = data / psf**0.5 * y
    wavelets = P.Normalized(P.Wavelet((-2, -1), 1.0, joint_axes=0))
    maps = P.Successive(wavelets, P.Parts((1, P.RealAbove(1e-3)), (1, None)))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with card(device) as held:
        x = mr.irgnm(
            *(F, y, G.initial(0.0, 1.0, 1.0, device=y.device)),
            cg_tol=1e-3,
            prior=P.Parts((1, None), (2, maps), (G.pages, None)),
            ridge=torch.tensor([1.0, 0.0, 0.0] + [1.0] * G.pages).reshape(-1, 1, 1),
            precond=mr.Voxelwise(*VOXELWISE) if VOXELWISE else None,
            **SETTINGS,
        )
        if device == "cuda":
            torch.cuda.synchronize()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    line = f"mrlang, {name}, {device}: {time.time() - start:.1f} s, "
    line += f"peak {peak:.0f} MiB of RAM"
    if device == "cuda":
        line += f", {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB by PyTorch"
    print(line + said(held))
    x = S(x[:3])
    flip = M.flip(x) / math.radians(FLIP) if name != "bloch" else M.split(x)["B1"]
    torch.save((1e3 / x[1].real.cpu(), flip.cpu()), f"mrlang_{name}.pt")


def compare(name: str = "bloch") -> None:
    rois = read("rois").real.reshape(len(T1), SIDE, SIDE) > 0
    t1, flip = torch.load(f"mrlang_{name}.pt")
    found = {"mrlang": (t1, FLIP * flip)}
    if os.path.exists(f"bart_{name}.cfl"):
        maps = read(f"bart_{name}").squeeze().real
        if name == "bloch":  # R1, M0, R2, B1; the other M0, R1, degrees x scale
            found["BART"] = 1e3 / maps[0], FLIP * maps[3]
        else:
            found["BART"] = 1e3 / maps[1], maps[2] / ADDED_SCALE
    print("tube  T1 [ms] | T1 off, in % (quarter to three quarters), flip angle")
    for i in range(len(T1)):
        line = f"{i:4d}  {1e3 * T1[i]:7.0f}"
        for name, (t1, flip) in found.items():
            off = 100 * ((t1[rois[i]] + 2e3 * DELAY) / (1e3 * T1[i]) - 1)
            low, middle, high = (float(off.quantile(q)) for q in (0.25, 0.5, 0.75))
            line += f" | {name} {middle:+6.2f} ({low:+.2f} to {high:+.2f})"
            line += f" {float(flip[rois[i]].median()):.3f}"
        print(line)


if __name__ == "__main__":
    folder, what, *more = sys.argv[1:]
    os.chdir(folder)
    run = {"prepare": prepare, "bart": run_bart, "mrlang": run_mrlang}
    run.get(what, compare)(*more or ["cpu"] * (what in ("bart", "mrlang")))
