"""The Deli-CS case reconstructed by BART, bartorch and mrlang: one problem for all.

    python paper/mrm/delics_against.py export WORK OUT --matrix 128
    BART=/path/to/bart python paper/mrm/delics_against.py run OUT --iters 40
    python paper/mrm/delics_against.py objective OUT

``WORK/prepared.pt`` comes from ``delics_recon.py prepare``: whitened, compressed and
shifted real data.  ``--matrix 256`` is the whole scan; a smaller one keeps the first
samples of every readout, up to the edge of that k-space, for the same field of view.
``export`` makes the coil maps once and scales the problem so that the normal operator's
largest eigenvalue and the peak of ``A^H y`` over it are 1.  Then every library solves

    1/2 ||W (A x - y)||^2 + lam LLR(x)

by FISTA from zero with step 0.95, blocks of 8^3 on a grid that does not move, the
weight that stands for the authors' (``delics_recon.weight_of``): BART's scale of a
block's threshold is the one all three have.  ``--solver cg`` solves the same with
``L2/2 ||x||^2`` for a prior, by conjugate gradients from zero (figure 3).  A solve is a
process of its own; one of a single iteration tells set-up and iteration apart.  Memory
is the peak of the process and, with ``--device cuda``, the most the whole card holds.
What fails, or would not fit, stays in the result with its reason.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import numpy as np

RANK = 5
#: BART's options; its Toeplitz function in one piece, or made and used in parts.
BART = {"BART": [], "BART, -U": ["-U"]}
#: Coils as full maps, as the others have them, or as small k-space kernels.
PYTHON = {"bartorch": "maps", "MRLang": "maps", "MRLang, kernels": "kernels"}
ROWS = (*BART, *PYTHON)


def write_cfl(path, a) -> None:
    """BART's file pair; ``a`` has BART's axes in reverse (C) order."""
    dims = [*a.shape[::-1], *[1] * (16 - a.ndim)]
    text = "# Dimensions\n" + " ".join(map(str, dims)) + "\n"
    path.with_suffix(".hdr").write_text(text)
    np.asarray(a, dtype=np.complex64).tofile(path.with_suffix(".cfl"))


def read_cfl(path) -> np.ndarray:
    dims = path.with_suffix(".hdr").read_text().splitlines()[1].split()
    a = np.fromfile(path.with_suffix(".cfl"), dtype=np.complex64)
    return a.reshape([int(d) for d in dims][::-1])


def export(args) -> None:
    import torch
    from delics_recon import weight_of

    import mrlang as mr
    from mrlang import tools

    given = torch.load(args.work / "prepared.pt", mmap=True)
    n, traj = args.matrix, given["traj"]
    far = traj.abs().amax((0, 1, 3))
    keep = int((far < n / 2).int().cumprod(0).sum())
    traj = traj[:, :, :keep].contiguous()
    y, root = given["y"][..., :keep].contiguous(), given["dcf"][..., :keep].sqrt()
    basis, shape = given["basis"], (n,) * 3
    late, centre = slice(200, None, 4), slice(0, 160)
    to, start = args.device, time.perf_counter()
    fit = tools.nlinv(
        y[:, late, :, centre].contiguous().to(to),
        shape,
        traj[late, :, centre].contiguous().to(to),
        radius=12.0,
        iters=12,
    )
    coils = fit.coils()
    maps_s = time.perf_counter() - start
    maps = coils(torch.ones(shape, dtype=torch.complex64, device=to)).cpu()
    A = mr.Sense(
        coils,
        (RANK, *shape),
        traj=traj.to(to),
        weights=root.to(to),
        basis=basis.to(to),
    )
    b = A.H((y * root).to(to))
    top = float(mr.max_eig(A.N, b, iters=args.power))
    peak = float(b.abs().max())
    weight = weight_of(args.lam, y * root, top) / peak  # for an image of peak 1
    root = root / top**0.5
    y = y * (top / peak)
    args.out.mkdir(parents=True, exist_ok=True)
    arrays = {"y": y, "traj": traj, "root": root, "basis": basis, "maps": maps}
    for name, a in arrays.items():
        np.save(args.out / f"{name}.npy", a.numpy())
    torch.save(fit, args.out / "fit.pt")
    frames, turns = traj.shape[:2]
    # BART: x, y, z first; coils are axis 3, frames axis 5, coefficients axis 6.
    write_cfl(args.out / "traj", traj.view(frames, 1, 1, turns, keep, 3).numpy())
    write_cfl(args.out / "root", root.view(frames, 1, 1, turns, keep, 1).numpy())
    write_cfl(args.out / "maps", maps.numpy())
    write_cfl(args.out / "basis", basis.view(RANK, frames, 1, 1, 1, 1, 1).numpy())
    y = y.permute(1, 0, 2, 3)[:, None, ..., None]
    write_cfl(args.out / "y", y.numpy())
    case = {"matrix": n, "field of view": "that of the scan", "samples": keep}
    case |= {"coils": len(maps), "rank": RANK, "frames": frames, "readouts": turns}
    case |= {"minutes": given["minutes"], "maps s": maps_s, "eigenvalue": top}
    case |= {"weight": weight, "lam on data of unit norm": args.lam}
    (args.out / "case.json").write_text(json.dumps(case, indent=1) + "\n")
    print(case)


def one(args) -> None:
    """One solve by mrlang or bartorch in this process."""
    import torch

    def load(name):
        return torch.from_numpy(np.load(args.out / f"{name}.npy")).to(args.device)

    if args.threads:
        torch.set_num_threads(args.threads)
    case = json.loads((args.out / "case.json").read_text())
    shape = (case["rank"], *[case["matrix"]] * 3)
    y, traj, root, basis = (load(k) for k in ("y", "traj", "root", "basis"))
    volume, lam, cg = (-3, -2, -1), case["weight"], args.solver == "cg"
    if args.name == "bartorch":
        from bartorch import linop, optim, priors

        maps = load("maps")
        start = time.perf_counter()
        A = linop.NoncartesianSense(maps, shape, traj=traj, basis=basis, weights=root)
        prior = priors.LocallyLowRank(
            volume, lam, joint_axes=volume, block=8, randshift=False
        )
        y = (y * root).reshape(A.oshape)
        if cg:
            x = optim.cg(y, A, args.l2, maxiter=args.iters)
        else:
            x = optim.fista(y, A, [prior], maxiter=args.iters, step=0.95)
    else:
        import mrlang as mr

        if PYTHON[args.name] == "kernels":
            maps = torch.load(args.out / "fit.pt", weights_only=False)
            maps = maps.coils().to(args.device)
        else:
            maps = load("maps")
        start = time.perf_counter()
        A = mr.Sense(maps, shape, traj=traj, weights=root, basis=basis)
        prior = mr.priors.LocallyLowRank(volume, lam, block=8, randshift=False)
        y *= root
        b = A.H(y)
        del y
        if cg:
            x = mr.cg(A.N, b, lam=args.l2, iters=args.iters)
        else:
            x = mr.fista(A.N, b, prior, step=0.95, pqr=(1, 1, 4), iters=args.iters)
    x = x.cpu()  # waits for the card
    seconds = time.perf_counter() - start
    np.save(args.out / "x.npy", x.numpy())
    print(json.dumps({"s": seconds}))


def card_used() -> float:
    ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    done = subprocess.run(ask, capture_output=True, text=True, check=True)
    return float(done.stdout.split()[0])


def measured(command, args) -> dict:
    """Seconds, the process's peak and the card's, or why there are none."""
    env = dict(os.environ)
    if args.threads:
        env["OMP_NUM_THREADS"] = str(args.threads)
    most, over, before = [0.0], threading.Event(), 0.0

    def watch():
        while not over.wait(0.05):
            most[0] = max(most[0], card_used())

    if args.device == "cuda":
        before = card_used()
        threading.Thread(target=watch, daemon=True).start()
    start, log = time.perf_counter(), args.out / "log.txt"
    with open(log, "w") as f:
        p = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=f)
        clock = threading.Timer(args.limit, p.kill)
        clock.start()
        said = p.stdout.read().decode()
        _, status, usage = os.wait4(p.pid, 0)
        clock.cancel()
    seconds = time.perf_counter() - start
    over.set()
    row = {"s": seconds, "peak MiB": usage.ru_maxrss / 1024}
    if args.device == "cuda":
        row["card MiB"] = most[0] - before
    if status:
        last = (log.read_text().strip().splitlines() or ["no message"])[-1]
        late = "time limit; " if seconds > args.limit else ""
        return row | {"failed": f"{late}status {status}: {last[:200]}"}
    if said.strip().startswith("{"):  # without the start of Python
        row["s"] = json.loads(said)["s"]
    return row


def run(args) -> None:
    case = json.loads((args.out / "case.json").read_text())
    kind_of = "" if args.solver == "fista" else "-cg"
    path = args.out / f"{args.device}{kind_of}.json"
    said = json.loads(path.read_text()) if path.exists() else {"rows": {}}
    said |= {"case": case, "iters": args.iters, "solver": args.solver, "l2": args.l2}
    said |= {"threads": args.threads, "machine": args.machine}

    def solve(name, iters):
        if name not in BART:
            command = [sys.executable, __file__, "one", str(args.out), "--name", name]
            command += ["--iters", str(iters), "--solver", args.solver]
            command += ["--l2", repr(args.l2)]
            command += ["--device", args.device, "--threads", str(args.threads)]
            return measured(command, args)
        files = {k: str(args.out / k) for k in ("y", "maps", "x", "traj", "root")}
        command = [os.environ["BART"], "pics", "-w", "1", "-i", str(iters)]
        if args.solver == "cg":
            command += ["-l2", "-r", repr(args.l2)]
        else:
            command += ["--fista", "-s", "0.95", "-n", "-b", "8"]
            command += ["-R", f"L:7:7:{case['weight']!r}"]
        command += ["-t", files["traj"], "-p", files["root"]]
        command += ["-B", str(args.out / "basis"), *BART[name]]
        # Without the second one BART grids on the processor, its Toeplitz function too.
        command += ["-g", "--gpu-gridding"] if args.device == "cuda" else []
        return measured(command + [files[k] for k in ("y", "maps", "x")], args)

    for name in args.only or ROWS:
        row = {"short": [], "full": []}
        for _ in range(args.repeats):
            for kind, iters in (("short", 1), ("full", args.iters)):
                row[kind].append(solve(name, iters))
                if "failed" in row[kind][-1]:
                    row["failed"] = row[kind][-1]["failed"]
                    break
            if "failed" in row:
                break
        if "failed" not in row:
            total = min(r["s"] for r in row["full"])
            each = (total - min(r["s"] for r in row["short"])) / (args.iters - 1)
            row |= {"total s": total, "iteration s": each}
            row["set-up s"] = total - args.iters * each
            for key in ("peak MiB", "card MiB"):
                if key in row["full"][0]:
                    row[key] = max(r[key] for r in row["full"])
            x = args.out / "x"
            image = read_cfl(x).squeeze() if name in BART else np.load(f"{x}.npy")
            np.save(args.out / f"{args.device}{kind_of} {name}.npy", image)
        said["rows"][name] = row
        path.write_text(json.dumps(said, indent=1) + "\n")
        shown = {k: v for k, v in row.items() if k not in ("short", "full")}
        print(name, shown, flush=True)


def objective(args) -> None:
    """What every saved image makes of the one function that all minimize, by one
    operator and at a finer tolerance than any had, and how far it is from MRLang's."""
    import torch

    import mrlang as mr

    def load(name):
        return torch.from_numpy(np.load(args.out / f"{name}.npy")).to(args.device)

    case = json.loads((args.out / "case.json").read_text())
    shape = (case["rank"], *[case["matrix"]] * 3)
    y, root = load("y"), load("root")
    how = dict(traj=load("traj"), weights=root, basis=load("basis"))
    A = mr.Sense(load("maps"), shape, tolerance=args.tolerance, **how)
    y *= root
    b, half = A.H(y), 0.5 * float(y.norm()) ** 2
    del y
    prior = mr.priors.LocallyLowRank(
        (-3, -2, -1), case["weight"], block=8, randshift=False
    )
    _, sizes, weight = prior._grid(shape)
    if list(sizes) != list(shape[1:]):
        raise ValueError("a matrix that blocks of 8 do not divide")

    def nuclear(x):
        for a in (3, 2, 1):  # blocks before their voxels
            x = x.unflatten(a, (-1, 8))
        x = x.permute(1, 3, 5, 0, 2, 4, 6).reshape(-1, shape[0], 512)
        parts = x.to(torch.complex128).split(4096)
        return sum(
            float(torch.linalg.eigvalsh(p @ p.mH).clamp(min=0).sqrt().sum())
            for p in parts
        )

    path = args.out / f"{args.device}.objective.json"
    said = {"tolerance": args.tolerance, "of zero": half, "solvers": {}}
    for solver, kind in (("fista", f"{args.device} "), ("cg", f"{args.device}-cg ")):
        files = sorted(args.out.glob(f"{kind}*.npy"))
        rows, first = {}, args.out / f"{kind}MRLang.npy"
        ref = np.load(first) if first.exists() else None
        for f in files:
            image = np.load(f).reshape(shape)
            x = torch.from_numpy(image).to(args.device)
            fit = 0.5 * float(torch.vdot(x.flatten(), A.N(x).flatten()).real)
            fit += half - float(torch.vdot(x.flatten(), b.flatten()).real)
            if solver == "fista":
                penalty = weight * nuclear(x)
            else:
                penalty = 0.5 * args.l2 * float(x.norm()) ** 2
            row = {"objective": fit + penalty, "data": fit, "penalty": penalty}
            if ref is not None:
                off = np.linalg.norm(image - ref) / np.linalg.norm(ref)
                row["from MRLang"] = float(off)
            rows[f.stem[len(kind) :]] = row
            print(solver, f.stem[len(kind) :], row, flush=True)
        said["solvers"][solver] = rows
    path.write_text(json.dumps(said, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("export")
    p.add_argument("work", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--matrix", type=int, default=256)
    p.add_argument("--power", type=int, default=30)
    p.add_argument("--lam", type=float, default=5e-5, help="on data of unit norm")
    p.add_argument("--device", default="cpu")
    p.set_defaults(run=export)
    for name, does in (("run", run), ("one", one)):
        p = sub.add_parser(name)
        p.add_argument("out", type=pathlib.Path)
        p.add_argument("--iters", type=int, default=40)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--solver", choices=["fista", "cg"], default="fista")
        p.add_argument("--l2", type=float, default=1e-3, help="of the eigenvalue")
        p.set_defaults(run=does)
        if name == "one":
            p.add_argument("--name", choices=list(PYTHON), required=True)
            continue
        p.add_argument("--only", nargs="+", choices=ROWS)
        p.add_argument("--repeats", type=int, default=1)
        p.add_argument("--limit", type=float, default=7200, help="seconds a solve")
        p.add_argument(
            "--machine", default="", help="processor or card, for the record"
        )
    p = sub.add_parser("objective")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--l2", type=float, default=1e-3, help="as the solves had it")
    p.add_argument("--tolerance", type=float, default=1e-5)
    p.set_defaults(run=objective)
    args = ap.parse_args()
    args.run(args)
