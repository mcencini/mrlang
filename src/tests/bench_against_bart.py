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
parser.add_argument("what", choices=["data", "exact", "run", "one", "report"])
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
    """The system both solve, in double precision with FINUFFT at 1e-9: its
    iterates at ``iters`` and its solution."""
    import finufft
    import scipy.fft

    case = json.loads((D / "case.json").read_text())
    n, rank = case["n"], case["rank"]
    maps = np.load(D / "maps.npy").astype(np.complex128)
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
            psf[a, b] = psf[b, a] = scipy.fft.fftn(scipy.fft.ifftshift(h)) / n**3
        rhs = np.zeros((rank, n, n, n), dtype=np.complex128)
        for s, one in zip(maps, y, strict=True):
            v = np.einsum("kt,ts->kts", basis, one).reshape(rank, -1)
            g = finufft.nufft3d1(*points, v, (n,) * 3, eps=1e-9, isign=1)
            rhs += s.conj() * g / n**1.5

        def normal(x):
            out = np.zeros_like(x)
            for s in maps:
                f = scipy.fft.fftn(s * x, (2 * n,) * 3, axes=(1, 2, 3))
                for a in range(rank):
                    g = sum(psf[a, b] * f[b] for b in range(rank))
                    out[a] += s.conj() * scipy.fft.ifftn(g)[:n, :n, :n]
            return out

        v = rhs / np.linalg.norm(rhs)
        for _ in range(12):
            v = normal(v)
            top = np.linalg.norm(v)
            v /= top
        lam = case["lam"] * top
        x, r = np.zeros_like(rhs), rhs.copy()
        p, rr = r.copy(), np.vdot(r, r).real
        for i in range(1, 400):
            q = normal(p) + lam * p
            a = rr / np.vdot(p, q).real
            x += a * p
            r -= a * q
            rr, was = np.vdot(r, r).real, rr
            p = r + rr / was * p
            if i in (10, case["iters"]):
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

#: The Toeplitz function is made to 1e-6 whatever the tolerance, which so is
#: that of the right-hand side.  The default, 1e-3, leaves an error of 0.8 % here.
FINE = {"tolerance": 1e-5, "upsampling": 2.0}
MRLANG = {
    "mrlang, generated panels": {"toeplitz": "lines", **FINE},
    "mrlang, automatic choice": FINE,
    "mrlang, automatic, tolerance 1e-3": {},
}


def one():
    """One mrlang solve, in this process."""
    import mrlang as mr
    import torch

    torch.set_num_threads(args.threads)
    case = json.loads((D / "case.json").read_text())

    def load(name):
        return torch.from_numpy(np.load(D / f"{name}.npy"))

    start = time.perf_counter()
    A = mr.Sense(
        load("maps"), traj=load("traj"), basis=load("basis"), **json.loads(args.options)
    )
    b = A.H(load("y").to(torch.complex64))
    x = mr.cg(A.N, b, lam=case["lam_value"], iters=args.iters, tol=0.0)
    seconds = time.perf_counter() - start
    np.save(D / "out.npy", x.numpy())
    print(json.dumps({"solve": seconds}))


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
        command += ["--options", json.dumps(MRLANG[name])]
        _, peak, said = measured(command)
        return json.loads(said)["solve"], peak, np.load(D / "out.npy")

    path = D / f"results{args.threads}.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    names = [n for n in (*MRLANG, *BART) if args.only in n]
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


globals()[args.what]()
