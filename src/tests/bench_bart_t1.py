"""BART's T1 notebook, by BART and by mrlang: the maps, times and peak memory.

The IR-FLASH part of ``ismrm2021/model_based/bart_moba.ipynb`` in
github.com/mrirecon/bart-workshop: a brain slice, single-shot inversion
recovery, golden-angle radial, 3 virtual coils, 51 times of 20 spokes; coil
maps, ``Mss``, ``M0`` and ``R1*`` together, wavelets on the maps, 8 Newton
steps.  Data: ``IR-FLASH.cfl`` and ``.hdr`` from zenodo.org/records/4060287
(CC BY 4.0), 67 MB, in the folder given.

mrlang solves BART's problem: all 51 images, each with its own encoding.  With
a number of ``coefficients`` it solves another one, in which the images are
combinations of that many: a choice of the user's, not made anywhere else.
One program per run; ``time`` it with ``once`` for what a command such as
BART's takes, start-up and files included::

    python bench_bart_t1.py FOLDER prepare
    python bench_bart_t1.py FOLDER bart [cpu|cuda]
    python bench_bart_t1.py FOLDER mrlang [cpu|cuda] [coefficients] [8G] [once]
    python bench_bart_t1.py FOLDER compare [coefficients]
"""

import contextlib
import os
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

TR, SPOKES = 4.1e-3, 20
#: The notebook's settings: ``moba -L -l1 -i8 -C100 -j0.09 -B0.0 -n``.
SETTINGS = {"iters": 8, "alpha": 1.0, "alpha_min": 0.09, "redu": 2.0, "cg_iters": 100}


def read(name: str) -> torch.Tensor:
    """A BART file, its first axis last here."""
    with open(name + ".hdr") as f:
        dims = [int(n) for n in f.read().split("\n")[1].split()]
    return torch.from_numpy(
        np.fromfile(name + ".cfl", np.complex64).reshape(dims[::-1])
    )


def write(name: str, x: torch.Tensor) -> None:
    with open(name + ".hdr", "w") as f:
        f.write("# Dimensions\n" + " ".join(map(str, reversed(x.shape))) + "\n")
    x.contiguous().numpy().astype(np.complex64).tofile(name + ".cfl")


def bart(*arguments, **how) -> subprocess.CompletedProcess:
    """BART itself where it is installed, else as bartorch carries it: the
    command, not the app of its own that bartorch answers ``moba`` with, and
    BART's gridding, not FINUFFT (which does not take a trajectory per image)."""
    program = [shutil.which("bart")]
    if program == [None]:
        start = "import sys; from bartorch import _dispatch, _finufft, cli; "
        start += "cli.ADAPTERS.clear(); _dispatch._ensure_ready(); "
        start += "_finufft.use_in_tools(False); "
        program = [sys.executable, "-c", start + "sys.exit(cli.main())"]
    return subprocess.run([*program, *map(str, arguments)], check=True, **how)


@contextlib.contextmanager
def card(device: str):
    """The most memory the card held meanwhile, all of it, in what is given:
    asked of the driver, as BART says nothing of its own."""
    held: list[int] = []
    if device != "cuda":
        yield held
        return
    ask = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
    before = int(subprocess.check_output(ask.split()).split()[0])
    watch = subprocess.Popen([*ask.split(), "-lms", "100"], stdout=subprocess.PIPE)
    try:
        yield held
    finally:
        watch.terminate()
        seen = [int(n) for n in watch.communicate()[0].split() if n.isdigit()]
        held += [max([before, *seen]), before]


def said(held: list[int]) -> str:
    if not held:
        return ""
    return f", card's peak {held[0]} MiB ({held[1]} before)"


def limited(budget: str | None):
    """At most ``budget`` ("8G") of the card, for the planner and by force."""
    import mrlang as mr

    if budget is None:
        return contextlib.nullcontext()
    whole = torch.cuda.get_device_properties(0).total_memory
    share = float(budget.rstrip("G")) * 2**30 / whole
    torch.cuda.set_per_process_memory_fraction(share)
    return mr.memory(budget=budget)


def prepare() -> None:
    raw = read("IR-FLASH").squeeze()  # (1020 spokes, 16 coils, 512 samples)
    spokes, _, samples = raw.shape
    ones = (1,) * 5
    write("ksp", raw.reshape(1, *ones[:4], spokes, *ones, 1, -1, 1, samples, 1))
    bart("cc", "-A", "-p", 3, "ksp", "ksp_cc")
    way = ("-r", "-c", "-D", "-G", f"-x{samples}", "-y1", "-s7", f"-t{spokes}")
    bart("traj", *way, "traj")
    # Gradient delays, from spokes of the steady state.
    late = slice(920, 1020)
    k = read("traj").reshape(spokes, samples, 3)
    y = read("ksp_cc").reshape(spokes, 3, samples)
    write("traj_late", k[late].reshape(100, samples, 3))
    write("ksp_late", y[late].transpose(0, 1).reshape(3, 100, samples, 1))
    found = bart("estdelay", "-R", "traj_late", "ksp_late", capture_output=True)
    delays = found.stdout.decode().split()[-1]
    print("gradient delays", delays)
    bart("traj", *way, "-q", delays, "traj")
    k = read("traj").reshape(-1, SPOKES, samples, 3)[:, :, 64:448]
    y = y.reshape(-1, SPOKES, 3, samples).transpose(1, 2)[..., 64:448]
    n = len(y)
    write("traj_moba", k.reshape(n, 1, 1, SPOKES, 384, 3))
    write("ksp_moba", y.reshape(n, 1, 3, SPOKES, 384, 1))
    t = SPOKES * TR * torch.arange(n) + SPOKES // 2 * TR
    write("TI", t.reshape(n, *ones))


def run_bart(device: str) -> None:
    options = "-L -d4 -l1 -i8 -C100 -j0.09 -B0.0 -n".split()
    # What moba did by itself when the notebook was written, and its own tests
    # ask for since: without it the penalty leaves nothing of the maps.
    options += "--other pinit=1:1:2:1 --scale_data=5000. --scale_psf=1000.".split()
    options += ["--normalize_scaling"]
    options += ["-g"] * (device == "cuda")
    start = time.time()
    with card(device) as held:
        files = ("traj_moba", "ksp_moba", "TI", "bart_maps", "bart_sens")
        bart("moba", *options, "-t", *files)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(
        f"BART, {device}: {time.time() - start:.1f} s, "
        f"peak {peak:.0f} MiB of RAM{said(held)}"
    )


def load(device: str):
    y = read("ksp_moba").squeeze().transpose(0, 1).contiguous()
    k = read("traj_moba").real.squeeze()[..., :2].contiguous()
    return y.to(device), k.to(device), read("TI").real.reshape(-1)


def curves(t: torch.Tensor, size: int) -> torch.Tensor:
    """A basis of the signals of any ``R1*`` from 0.03 to 30 per second."""
    rates = torch.logspace(-1.5, 1.5, 400)
    D = torch.cat([torch.ones(1, len(t)), torch.exp(-rates[:, None] * t)])
    D = D / D.norm(dim=1, keepdim=True)
    return torch.linalg.svd(D, full_matrices=False)[2][:size].contiguous()


def scales(y, k, spatial) -> tuple[float, float]:
    """What ``moba --normalize_scaling`` multiplies the data's images and the
    encoding's normal operator by, for ``--scale_data=5000 --scale_psf=1000``:
    from the norm of the images of every frame, and of the pattern on a grid
    twice as wide, 4 times the density there."""
    import mrlang as mr

    def energy(x: torch.Tensor) -> float:  # torch's norm of 2e7 numbers is 2 % off
        return float(torch.view_as_real(x).square().sum())

    images = pattern = 0.0
    for part in torch.arange(len(k)).split(50):
        each = torch.eye(len(part), device=y.device)  # keeps the frames apart
        A = mr.NUFFT(k[part], (len(y), len(part), *spatial), basis=each)
        images += energy(A.H(y[:, part]))
        wide = (1, len(part), *(2 * n for n in spatial))
        A = mr.NUFFT(2 * k[part], wide, basis=each)
        pattern += energy(A.H(torch.ones_like(y[:1, part])))
    return 5000 / images**0.5, 1000 / (2 ** len(spatial) * pattern**0.5)


def fit(y, k, t, spatial, size: int | None, **changes) -> torch.Tensor:
    """The maps, from all the images or from ``size`` coefficients of them."""
    import mrlang as mr

    P, coils = mr.priors, y.shape[0]
    B = None if size is None else curves(t, size).to(y.device)
    M = mr.LookLocker(t.to(y.device), spatial, basis=B)
    G = mr.JointCoils(M, coils)
    data, psf = scales(y, k, spatial)
    if B is None:
        E = mr.DynamicNUFFT(k, G.oshape)
    else:
        E = mr.NUFFT(k, G.oshape, basis=B)
    F = psf**0.5 * (E @ G)
    wavelet = P.Wavelet((-2, -1), 1.0, joint_axes=0)
    maps = P.Successive(wavelet, P.Parts((1, P.RealAbove()), (2, None)))
    return mr.irgnm(
        *(F, data / psf**0.5 * y, G.initial(2.0, 1.0, 1.0, device=y.device)),
        cg_tol=1e-3,
        prior=P.Parts((3, maps), (G.pages, None)),
        ridge=torch.tensor([0.0] * 3 + [1.0] * G.pages).reshape(-1, 1, 1),
        **(SETTINGS | changes),
    )


def called(size: int | None) -> str:
    return "every image" if size is None else f"{size} coefficients"


def run_mrlang(
    device: str, size: int | None, budget: str | None, once: bool = False
) -> None:
    y, k, t = load(device)
    spatial = (386, 384)  # what BART finds for this trajectory
    twice = device == "cuda" and not once
    for name in ("first", "second") if twice else ("only",):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        with card(device) as held, limited(budget):
            x = fit(y, k, t, spatial, size)
            if device == "cuda":
                torch.cuda.synchronize()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        line = f"mrlang, {device}, {called(size)}, {name} run: "
        line += f"{time.time() - start:.2f} s, peak {peak:.0f} MiB of RAM"
        if device == "cuda":
            line += f", {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB by PyTorch"
        print(line + said(held) + (f", budget {budget}" if budget else ""))
    torch.save(x.cpu(), f"mrlang_{size or 'all'}.pt")


def t1(R1s, Mss, M0) -> torch.Tensor:
    """BART's ``looklocker -t0.2 -D15.3e-3``."""
    T1 = M0.abs() / (Mss.abs() * R1s.abs()) + 2 * 15.3e-3
    return torch.where((Mss.abs() < 0.2) | ~T1.isfinite(), 0.0, T1)


def compare(size: int | None) -> None:
    Mss, M0, R1s = read("bart_maps").squeeze()
    theirs = t1(R1s, Mss, M0)[97:289, 96:288]
    ours = t1(*torch.load(f"mrlang_{size or 'all'}.pt")[:3])[97:289, 96:288]
    if float(theirs.std()) < 1e-3:
        raise SystemExit("BART's map is flat: the data were not scaled")
    down, right = torch.meshgrid(*[torch.arange(192.0)] * 2, indexing="ij")
    brain = ((down - 95) / 62) ** 2 + ((right - 97) / 78) ** 2 < 1
    both = brain & (theirs > 0) & (ours > 0)
    a, b = ours[both], theirs[both]
    print(f"{len(a)} voxels of the brain, ", end="")
    print(
        f"median T1: BART {float(b.median()):.3f} s, mrlang {float(a.median()):.3f} s"
    )
    away = (a - b).abs() / b
    points = torch.quantile(away, torch.tensor([0.5, 0.9, 0.99])).tolist()
    print("difference, median, 90 % and 99 % of the voxels:", end=" ")
    print(", ".join(f"{100 * p:.2f} %" for p in points))


if __name__ == "__main__":
    folder, what, *rest = sys.argv[1:]
    os.chdir(folder)
    numbers = [int(r) for r in rest if r.isdigit()]
    device = "cuda" if "cuda" in rest else "cpu"
    if what == "prepare":
        prepare()
    elif what == "bart":
        run_bart(device)
    elif what == "mrlang":
        budget = next((r for r in rest if r.endswith("G")), None)
        run_mrlang(device, *(numbers or [None]), budget, "once" in rest)
    else:
        compare(*(numbers or [None]))
