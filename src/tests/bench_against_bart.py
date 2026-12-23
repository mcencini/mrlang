"""mrlang against BART on the CPU: 3-D radial data, a real temporal subspace,
several coils, conjugate gradients with an l2 penalty.

Both get the same samples, trajectory, coil maps and basis, the same penalty,
number of iterations and threads, and both use the convolution (Toeplitz) form
of ``A^H A``.  The samples come from neither: FINUFFT in double precision.

    pip install finufft
    export BART=/path/to/bart
    python src/tests/bench_against_bart.py data   DIR --n 64
    python src/tests/bench_against_bart.py exact  DIR     # reference solutions
    python src/tests/bench_against_bart.py run    DIR     # everything timed
    python src/tests/bench_against_bart.py report DIR
    python src/tests/bench_against_bart.py tolerances DIR # what accuracy costs

Each timed run is a process of its own.  A solve of one iteration and one of
``--iters`` tell the time per iteration from the rest, which is reading the
data, making the Toeplitz function and the right-hand side.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument(
    "what", choices=["data", "exact", "run", "one", "report", "tolerances"]
)
parser.add_argument("dir", type=pathlib.Path)
parser.add_argument("--n", type=int, default=64)
parser.add_argument("--coils", type=int, default=8)
parser.add_argument("--rank", type=int, default=4)
parser.add_argument("--frames", type=int, default=200)
parser.add_argument("--spokes", type=int, default=16, help="per frame")
parser.add_argument("--iters", type=int, default=30)
parser.add_argument("--lam", type=float, default=1e-2, help="of the largest eigenvalue")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--only", default="")
parser.add_argument("--options", default="{}")
args = parser.parse_args()
D = args.dir


# --- files --------------------------------------------------------------------------


def write_cfl(name, a):
    """BART's file pair; ``a`` has BART's axes in reverse (C) order."""
    a = np.asarray(a, dtype=np.complex64)
    dims = list(a.shape[::-1]) + [1] * (16 - a.ndim)
    (D / f"{name}.hdr").write_text("# Dimensions\n" + " ".join(map(str, dims)) + "\n")
    a.tofile(D / f"{name}.cfl")


def read_cfl(name):
    dims = (D / f"{name}.hdr").read_text().splitlines()[1].split()
    a = np.fromfile(D / f"{name}.cfl", dtype=np.complex64)
    return a.reshape([int(d) for d in dims][::-1])


# --- the problem --------------------------------------------------------------------


def problem():
    """Object ``(rank, z, y, x)``, maps, trajectory in cycles per field of view
    ``(frames, samples, 3)`` with x last as arrays are, and the real basis."""
    n, rng = args.n, np.random.default_rng(0)
    t = np.arange(1, args.frames + 1) / args.frames * 1.5
    signals = np.stack(
        [
            (1 - 2 * np.exp(-t / t1)) * np.exp(-0.3 * t / t2)
            for t1 in np.linspace(0.2, 2.5, 40)
            for t2 in np.linspace(0.05, 0.6, 12)
        ]
    )
    basis = np.linalg.svd(signals, full_matrices=False)[2][: args.rank]
    axis = (np.arange(n) - n // 2) / (n / 2)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    image = np.zeros((args.rank, n, n, n), dtype=np.complex128)
    parts = [  # centre, half axes, density, T1, T2
        ((0, 0, 0), (0.85, 0.7, 0.75), 1.0, 1.2, 0.09),
        ((0, 0, 0), (0.75, 0.6, 0.65), 0.8, 0.8, 0.07),
        ((0.1, -0.2, 0.1), (0.3, 0.12, 0.2), 1.0, 2.4, 0.6),
        ((0.1, 0.2, 0.1), (0.3, 0.12, 0.2), 1.0, 2.4, 0.6),
        ((-0.3, 0, -0.2), (0.15, 0.3, 0.1), 0.9, 0.4, 0.05),
    ]
    for centre, half, rho, t1, t2 in parts:
        r = sum(
            ((a - c) / h) ** 2 for a, c, h in zip((z, y, x), centre, half, strict=True)
        )
        s = (1 - 2 * np.exp(-t / t1)) * np.exp(-0.3 * t / t2)
        image[:, r < 1] = rho * (basis @ s)[:, None]
    image *= np.exp(1j * (0.6 * x + 0.4 * y * z))
    maps = []
    for c in range(args.coils):
        a = 2 * np.pi * c / args.coils
        cz = 0.7 * (-1) ** c
        far = (x - 1.3 * np.cos(a)) ** 2 + (y - 1.3 * np.sin(a)) ** 2 + (z - cz) ** 2
        maps.append(np.exp(-0.5 * far + 1j * (a + 0.8 * x * np.cos(a) - 0.5 * y)))
    maps = np.stack(maps)
    maps /= np.sqrt((abs(maps) ** 2).sum(0))
    # Directions by the 3-D golden means, spokes through the centre.
    i = np.arange(args.frames * args.spokes)
    uz = 2 * ((i * 0.4656) % 1) - 1
    phi = 2 * np.pi * ((i * 0.6823) % 1)
    ring = np.sqrt(1 - uz**2)
    u = np.stack([uz, ring * np.sin(phi), ring * np.cos(phi)], -1)
    r = (np.arange(2 * n) - n + 0.5) / 2
    traj = (u[:, None] * r[:, None]).reshape(args.frames, -1, 3)
    return image, maps, traj, basis, rng


def data():
    import finufft

    D.mkdir(parents=True, exist_ok=True)
    image, maps, traj, basis, rng = problem()
    n = args.n
    k = 2 * np.pi * traj.reshape(-1, 3).T / n
    points = [np.ascontiguousarray(a) for a in k]
    plan = finufft.Plan(
        2, (n,) * 3, args.rank, eps=1e-9, isign=-1, nthreads=args.threads
    )
    plan.setpts(*points)
    y = np.empty((args.coils, *traj.shape[:2]), dtype=np.complex64)
    for c, s in enumerate(maps):
        each = plan.execute(s * image).reshape(args.rank, *traj.shape[:2])
        y[c] = np.einsum("kt,kts->ts", basis, each) / n**1.5
    level = 0.05 * np.sqrt((abs(y) ** 2).mean())
    noise = rng.standard_normal((*y.shape, 2)) @ np.array([1, 1j])
    y += (level / math.sqrt(2) * noise).astype(np.complex64)
    arrays = {"image": image, "maps": maps, "y": y}
    for name, a in arrays.items():
        np.save(D / f"{name}.npy", a.astype(np.complex64))
    np.save(D / "traj.npy", traj[..., ::-1].astype(np.float32))  # x first
    np.save(D / "basis.npy", basis.astype(np.float32))
    # BART: coordinates x, y, z first; frames are axis 5, coefficients axis 6.
    ro = 2 * n
    shaped = traj.reshape(args.frames, 1, 1, args.spokes, ro, 3)[..., ::-1]
    write_cfl("traj", shaped)
    write_cfl("maps", maps)
    write_cfl("basis", basis.reshape(args.rank, args.frames, 1, 1, 1, 1, 1))
    write_cfl(
        "y",
        y.reshape(args.coils, args.frames, args.spokes, ro, 1).transpose(1, 0, 2, 3, 4)[
            :, None
        ],
    )
    keep = ("n", "coils", "rank", "frames", "spokes", "lam", "iters", "threads")
    (D / "case.json").write_text(json.dumps({v: getattr(args, v) for v in keep}))


def exact():
    """The system both solve, with FINUFFT at 1e-9 in double precision: its
    iterate at ``iters`` and its solution.  From 96^3 on, to fit in memory, the
    transforms run in single precision (1e-7), and it stops at ``iters``."""
    import finufft
    import scipy.fft

    case = json.loads((D / "case.json").read_text())
    n, rank = case["n"], case["rank"]
    large = n >= 96
    kind = np.complex64 if large else np.complex128
    maps = np.load(D / "maps.npy").astype(kind)
    traj, basis = np.load(D / "traj.npy"), np.load(D / "basis.npy").astype(np.float64)
    y = np.load(D / "y.npy")
    k = 2 * np.pi * traj.reshape(-1, 3).T[::-1].astype(np.float64) / n
    points = [np.ascontiguousarray(a) for a in k]
    with scipy.fft.set_workers(args.threads):
        pairs = [(a, b) for a in range(rank) for b in range(a, rank)]
        psf = {}
        for a, b in pairs:
            w = np.repeat((basis[a] * basis[b])[:, None], traj.shape[1], 1).ravel()
            h = finufft.nufft3d1(
                *points, w.astype(np.complex128), (2 * n,) * 3, eps=1e-9, isign=1
            )
            h = scipy.fft.fftn(scipy.fft.ifftshift(h), overwrite_x=True)
            psf[a, b] = psf[b, a] = (h / n**3).astype(kind)
        rhs = np.zeros((rank, n, n, n), dtype=np.complex128)
        for s, one in zip(maps, y, strict=True):
            v = np.einsum("kt,ts->kts", basis, one).reshape(rank, -1)
            g = finufft.nufft3d1(*points, v, (n,) * 3, eps=1e-9, isign=1)
            rhs += s.conj() * g / n**1.5

        def normal(x):
            out = np.zeros_like(x)
            for s in maps:
                f = scipy.fft.fftn((s * x).astype(kind), (2 * n,) * 3, axes=(1, 2, 3))
                for a in range(rank):
                    g = psf[a, 0] * f[0]
                    for b in range(1, rank):
                        g += psf[a, b] * f[b]
                    g = scipy.fft.ifftn(g, overwrite_x=True)
                    out[a] += s.conj() * g[:n, :n, :n]
            return out

        v = rhs / np.linalg.norm(rhs)
        for _ in range(12):
            v = normal(v)
            top = np.linalg.norm(v)
            v /= top
        lam = case["lam"] * top
        x, r = np.zeros_like(rhs), rhs.copy()
        p, rr = r.copy(), np.vdot(r, r).real
        for i in range(1, case["iters"] + 1 if large else 400):
            q = normal(p) + lam * p
            a = rr / np.vdot(p, q).real
            x += a * p
            r -= a * q
            rr, was = np.vdot(r, r).real, rr
            p = r + rr / was * p
            print(i, math.sqrt(rr) / np.linalg.norm(rhs), flush=True)
            if i == case["iters"]:
                np.save(D / f"exact{i}.npy", x)
            left = math.sqrt(rr) / np.linalg.norm(rhs)
            if left < 1e-7 and i > case["iters"]:
                break
    np.save(D / "exact.npy", x)
    case.update(lam_value=lam, top=top, steps_to_converge=i)
    (D / "case.json").write_text(json.dumps(case))
    print(case)


# --- the two ------------------------------------------------------------------------

#: BART's options, tried one by one on 4 cores of a Xeon at 64^3: its defaults
#: were its fastest, ``-U`` its leanest.  ``compress-psf`` and ``upper-triag-psf``
#: took 2 to 3 s per iteration there, ``real-psf`` changed little.
BART = {"BART, defaults": [], "BART, low memory (-U)": ["-U"]}

#: The Toeplitz function comes with the operator's tolerance.  Both at the
#: default, 1e-3, leave an error of 0.8 %, all but 0.007 % of it from A^H y; so
#: the finer option is for A^H y, and the function stays at the default.
DEFAULT = [1e-3, 1.25]
FINE = {"tolerance": 1e-5, "upsampling": 2.0, "function": DEFAULT}
MRLANG = {
    "mrlang, defaults": {},
    "mrlang, A^H y at 1e-5": FINE,
    "mrlang, low memory, A^H y at 1e-5": {"low_memory": True, **FINE},
}


#: bartorch as it comes: samples and Toeplitz function both at 1e-3 and 1.25.
BARTORCH = {"bartorch, defaults": {"library": "bartorch"}}
SOLVERS = {**MRLANG, **BARTORCH}


def peak_since():
    """MiB at the peak of this process since the last call (Linux)."""
    status = pathlib.Path("/proc/self/status").read_text()
    mib = int(status.split("VmHWM:")[1].split()[0]) / 1024
    pathlib.Path("/proc/self/clear_refs").write_text("5")
    return mib


def one():
    """One solve by mrlang or bartorch, in this process, with the time and the
    peak of each stage.  ``function`` in the options is a tolerance and an
    upsampling to make mrlang's Toeplitz function with, instead of its own."""
    import torch

    options = json.loads(args.options)
    library, function = options.pop("library", "mrlang"), options.pop("function", None)
    torch.set_num_threads(args.threads)
    case = json.loads((D / "case.json").read_text())

    def load(name):
        return torch.from_numpy(np.load(D / f"{name}.npy"))

    maps, traj, basis = load("maps"), load("traj"), load("basis")
    y = load("y").to(torch.complex64)
    lam, stages = case["lam_value"], {}
    peak_since()
    start = last = time.perf_counter()

    def done(stage):
        nonlocal last
        now = time.perf_counter()
        stages[stage] = [now - last, peak_since()]
        last = time.perf_counter()

    if library == "bartorch":
        from bartorch import linop, optim

        n = case["n"]
        # A frame is one shot of all its samples; the penalty is on |x|^2.
        A = linop.NoncartesianSense(
            maps, (case["rank"], n, n, n), traj=traj[:, None], basis=basis
        )
        y = y.reshape(A.oshape)
        done("operator")
        x = optim.cg(y, A, lam, maxiter=args.iters)
    else:
        import mrlang as mr

        if function:
            _nufft = sys.modules["mrlang._nufft"]
            _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = function
        A = mr.Sense(maps, traj=traj, basis=basis, **options)
        done("operator")
        b = A.H(y)
        done("A^H y")
        N = A.N
        N(b)
        done("function")
        N(b)
        done("normal")
        start += stages["normal"][0]  # run once more than the solve needs
        x = mr.cg(N, b, lam=lam, iters=args.iters, tol=0.0)
    done("cg")
    np.save(D / "out.npy", x.numpy())
    print(json.dumps({"solve": last - start, "stages": stages}))


def measured(command):
    """Seconds and MiB at the peak of a process."""
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads)}
    log = open(D / "log.txt", "w")
    start = time.perf_counter()
    p = subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=log, text=True
    )
    said = p.stdout.read()
    _, status, usage = os.wait4(p.pid, 0)
    if status:
        raise SystemExit(f"{command} failed: {said}")
    return time.perf_counter() - start, usage.ru_maxrss / 1024, said


def run():
    case = json.loads((D / "case.json").read_text())
    iters, lam = case["iters"], case["lam_value"]
    truth = np.load(D / "image.npy")
    goals = {
        "iterate": np.load(D / f"exact{iters}.npy"),
        "solution": np.load(D / "exact.npy"),
    }

    def off(x, y):
        return float(np.linalg.norm(x - y) / np.linalg.norm(y))

    def solve(name, count):
        if name in BART:
            files = [str(D / f) for f in ("y", "maps", "out")]
            command = [os.environ["BART"], "pics", "-l2", "-r", repr(lam), "-w", "1"]
            command += ["-i", str(count), "-t", str(D / "traj"), "-B", str(D / "basis")]
            seconds, peak, _ = measured(command + BART[name] + files)
            return seconds, peak, read_cfl("out").squeeze()
        command = [sys.executable, "-W", "ignore", __file__, "one", str(D)]
        command += ["--iters", str(count), "--threads", str(args.threads)]
        command += ["--options", json.dumps(SOLVERS[name])]
        _, peak, said = measured(command)
        return json.loads(said)["solve"], peak, np.load(D / "out.npy")

    path = D / f"results{args.threads}.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    names = [n for n in (*SOLVERS, *BART) if args.only in n]
    for _ in range(args.repeats):  # in turn, so that a slow spell hits all
        for name in names:
            # Runs of an earlier call count too: the best of all is reported.
            row = rows.setdefault(name, {"short": [], "full": []})
            row["short"].append(solve(name, 1)[0])
            full, peak, x = solve(name, iters)
            row["full"].append(full)
            best = min(row["full"])
            each = (best - min(row["short"])) / (iters - 1)
            row |= {
                "total s": best,
                "set-up s": best - iters * each,
                "iteration s": each,
                "peak MiB": peak,
                "to the solution": off(x, goals["solution"]),
                "to the exact iterate": off(x, goals["iterate"]),
                "to the truth": off(x, truth),
            }
            rows[name] = row
            path.write_text(json.dumps(rows, indent=1))
    report()


def report():
    case = json.loads((D / "case.json").read_text())
    print(case)
    for path in sorted(D.glob("results*.json")):
        rows = json.loads(path.read_text())
        heads = [h for h in next(iter(rows.values())) if h not in ("short", "full")]
        print(f"\n{path.stem[7:]} threads\n| | " + " | ".join(heads) + " |")
        print("|---" * (len(heads) + 1) + "|")
        for name, row in rows.items():
            print(f"| {name} | " + " | ".join(f"{row[h]:.3g}" for h in heads) + " |")


#: (tolerance, upsampling) of a transform.
ACCURACY = [(1e-3, 1.25), (3e-4, 1.25), (1e-4, 1.25), (1e-5, 1.25), (1e-5, 2.0)]


def tolerances():
    """What accuracy costs, and what it buys, apart for the Toeplitz function
    and for ``A^H y``: one of the two varies, the other is made at its best."""
    exact_x = np.load(D / f"exact{args.iters}.npy")

    def solve(function, own):
        options = {"tolerance": own[0], "upsampling": own[1], "function": function}
        command = [sys.executable, "-W", "ignore", __file__, "one", str(D)]
        command += ["--iters", str(args.iters), "--threads", str(args.threads)]
        _, _, said = measured(command + ["--options", json.dumps(options)])
        x = np.load(D / "out.npy")
        off = np.linalg.norm(x - exact_x) / np.linalg.norm(exact_x)
        return json.loads(said)["stages"], float(off)

    best = (1e-6, 2.0)
    print("| varies | tolerance, upsampling | s | peak MiB | error of the image |")
    print("|---" * 5 + "|", flush=True)
    for stage in ("function", "A^H y"):
        if args.only not in stage:
            continue
        for how in (*ACCURACY, best):
            given = (how, best) if stage == "function" else (best, how)
            runs = [solve(*given) for _ in range(args.repeats)]
            seconds = min(r[0][stage][0] for r in runs)
            peak, off = runs[0][0][stage][1], runs[0][1]
            text = f"{how[0]:g}, {how[1]:g} | {seconds:.2f} | {peak:.0f} | {off:.1e}"
            print(f"| {stage} | {text} |", flush=True)


globals()[args.what]()
