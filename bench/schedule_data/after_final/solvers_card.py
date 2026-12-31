"""Time, peak memory and image of every solver of mr.least_squares, and the timed choice.

    python solvers_card.py OUT.json [--device cuda] [--rounds 9] [--problems NAMES]

Every method solves min |A x - b|^2 + 0.1^2 |x|^2 to a relative normal residual of 1e-4,
which is computed again from x.  `image`: distance from a solve by LSMR to 3e-6 on
the processor (2-D cases only).  Peak: above the encoding and the data.
"""

import argparse
import json
import statistics
import time

import mrlang as mr
import torch

HOW = {"damp": 0.1, "tol": 1e-4, "iters": 400}
METHODS = ("lsqr", "lsmr", "cg", "direct")


def maps(coils, shape):
    axes = [torch.linspace(-1, 1, n) for n in shape]
    x = torch.meshgrid(*axes, indexing="ij")
    out = []
    for k in range(coils):
        a = torch.tensor(2 * torch.pi * k / coils)
        r = (x[-1] - a.cos()) ** 2 + (x[-2] - a.sin()) ** 2
        out.append(torch.exp(-r / 2 + 1j * (x[-1] * a.cos() + x[-2] * a.sin() + a)))
    m = torch.stack(out)
    return (m / m.abs().square().sum(0).sqrt()).to(torch.complex64)


def problems():
    g = torch.Generator().manual_seed(4)
    flat, volume = (256, 256), (128, 192, 192)
    # Whole readouts along the last axis are missing or there.
    lines = (torch.rand(256, 1, generator=g) < 0.35).float().expand(flat).clone()
    lines[120:136] = 1
    every = torch.zeros(flat)
    every[:, ::2] = 1
    both = torch.zeros(flat)
    both[::2, ::2] = 1
    some = (torch.rand(128, 192, 1, generator=g) < 0.3).float().expand(volume).clone()
    twice = torch.zeros(volume)
    twice[::2, ::2] = 1
    dense = torch.randn(12, 4, *flat, dtype=torch.complex64, generator=g)
    return {
        "random 256^2": (flat, lines),
        "every 2nd 256^2": (flat, every),
        "2 x 2 256^2": (flat, both),
        "Mix 12 x 4 at each voxel": (None, dense),
        "random 128 x 192^2": (volume, some),
        "2 x 2 128 x 192^2": (volume, twice),
    }


def operator(shape, given, to):
    if shape is None:
        return mr.Mix(to(given), (given.shape[1], *given.shape[2:]))
    axes = tuple(range(1, len(shape) + 1))
    E = mr.FFT((8, *shape), axes) @ mr.Coils(to(maps(8, shape)), shape)
    return mr.Diagonal(to(given), (8, *shape)) @ E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--problems", nargs="+")
    ap.add_argument("--budget", help='bytes, or "256MiB": mr.memory(budget=...)')
    args = ap.parse_args()
    card = args.device != "cpu"
    wait = torch.cuda.synchronize if card else lambda: None
    rows = {}
    for name, (shape, given) in problems().items():
        if args.problems and name not in args.problems:
            continue
        A = operator(shape, given, lambda t: t.to(args.device))
        g = torch.Generator().manual_seed(5)
        x = torch.randn(A.ishape, dtype=torch.complex64, generator=g).to(args.device)
        b = A(x)
        noise = torch.randn(b.shape, dtype=b.dtype, generator=g).to(args.device)
        b += 0.02 * b.abs().square().mean().sqrt() * noise
        del x, noise
        right = A.H(b)
        truth = None
        if shape is None or len(shape) == 2:
            tight = HOW | {"tol": 3e-6, "iters": 4000}
            host = operator(shape, given, lambda t: t)
            truth = mr.least_squares(host, b.cpu(), method="lsmr", **tight).x

        def look(x):
            r = A.H(A(x) - b) + HOW["damp"] ** 2 * x
            said = {"residual": float(r.norm() / right.norm())}
            if truth is not None:
                off = (x.cpu().to(truth.dtype) - truth).norm() / truth.norm()
                said["image"] = float(off)
            return said

        def once(call):
            wait()
            start = time.perf_counter()
            out = call()
            wait()
            return out, 1e3 * (time.perf_counter() - start)

        row = rows[name] = {}
        ways = {m: {"method": m} for m in METHODS}
        ways["auto"] = {"method": "auto", "allow_normal": True}
        for way, more in ways.items():
            
            def solve(more=more):
                with mr.memory(budget=args.budget):
                    return mr.least_squares(A, b, **HOW, **more)

            try:
                once(solve)  # kernels and trials
            except (ValueError, MemoryError, RuntimeError) as error:
                row[way] = {"refused": str(error)[:160]}
                continue
            peak = None
            if card:
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            found, _ = once(solve)
            if card:
                peak = torch.cuda.max_memory_allocated() - before
            said = {"method": found.method, "steps": found.iterations}
            said |= {"converged": found.converged} | look(found.x)
            said["peak_mib"] = peak and round(peak / 2**20, 2)
            del found
            ms = [once(solve)[1] for _ in range(args.rounds)]
            said["ms"] = round(statistics.median(ms), 3)
            said["range"] = [round(min(ms), 3), round(max(ms), 3)]
            row[way] = said
        start = time.perf_counter()
        with mr.memory(budget=args.budget):
            plan = mr.tune_least_squares(A, b, allow_normal=True, **HOW)
        row["timed choice"] = {
            "method": plan.method,
            "tuning_ms": round(1e3 * (time.perf_counter() - start), 1),
            "trials": [
                {
                    "method": t.method,
                    "check": t.check,
                    "ms": t.median_ns and t.median_ns / 1e6,
                    "peak_bytes": t.peak_bytes,
                    "refused": t.rejection,
                }
                for t in plan.trials
            ],
        }
        print(name)
        for way, said in row.items():
            print("  ", way, {k: v for k, v in said.items() if k != "trials"}, flush=True)
        with open(args.out, "w") as f:
            json.dump({"budget": args.budget, "torch": torch.__version__, "rows": rows}, f, indent=1)
        del A, b, right, plan
        if card:
            torch.cuda.empty_cache()


main()
