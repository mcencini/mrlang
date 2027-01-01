"""Image and poses fitted together: a whole solve, bench_motion.py's case.

    python src/tests/bench_joint.py [--way mrlang|bartorch] [--device cuda]

Both minimise ``||A(poses) x - y||^2`` over the image and the poses by Gauss-Newton
steps of conjugate gradients, from the image that a solve at rest gives: as many
steps, and as many iterations in each.  bartorch's ``estimate_rigid_motion`` holds
the derivative of every sample by six numbers, mrlang two volumes.  A line has the
time of the solve, the memory it adds at its peak, what is left of the data, and
how far poses and image are from those the data were made with.

``--random``: three fifths of the lines, in no order, which determine both; the
regular lattice of the scan leaves the poses open (docs/design/motion.md).
"""

import argparse
import ctypes
import gc
import json
import subprocess
import sys
import time

import torch
from bench_motion import (
    SHAPE,
    VOXEL,
    measured,
    memory,
    poses,
    scene,
    shots,
    start_cpu_peak,
)
from card_memory import Taken


def once(f, device):
    """Time and added peak memory of one run."""
    from mrlang import _runtime

    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated() / 2**20
    else:
        # What earlier runs left to the next one counts for this one.
        gc.collect()
        _runtime.release_scratch()
        ctypes.CDLL(None).malloc_trim(0)
        base = start_cpu_peak()
    start = time.perf_counter()
    f()
    if cuda:
        torch.cuda.synchronize()
    spent = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else memory("VmHWM")
    return {
        "s": round(spent, 2),
        "added MiB": None if base is None else round(peak - base),
    }


def problem(args):
    shape = tuple(n // args.part for n in SHAPE)
    voxel = tuple(v * args.part for v in VOXEL)
    maps, image = scene(shape, args.coils)
    if args.random:
        g = torch.Generator().manual_seed(3)
        owner = torch.randint(0, 5, shape[:2], generator=g)
        masks = torch.stack([owner == s for s in range(3)])
    else:
        masks = shots(shape)
    turns, shifts = poses(oblique=True)
    # Relative to the first shot, whose pose the image is in.
    first = turns[0]
    shifts = (shifts - shifts[0]) @ first
    return maps, image, masks, voxel, first.mT @ turns, shifts


def one(args):
    import mrlang as mr

    device = args.device
    if args.free:  # the card is as full as one with so much memory
        free = torch.cuda.mem_get_info()[0] - args.free * 2**20
        ballast = Taken(free)  # noqa: F841
    maps, image, masks, voxel, turns, shifts = problem(args)
    maps, image = maps.to(device), image.to(device)
    E = mr.ShotSense(maps, masks, voxel)
    y = E.posed(turns, shifts)(image)
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(y.shape, dtype=y.dtype, generator=g).to(device)
    y += args.noise * float(y.abs().max()) * noise * (y != 0)
    del noise
    start = mr.cg(E.posed().N, E.posed().H(y), lam=1e-4, iters=10)
    kept = {}
    if args.way == "bartorch":
        import bartorch.tools._motion._shots as bart

        def solve(steps=args.steps, iters=args.iters):
            fit = bart.estimate_rigid_motion(
                *(y, maps, masks, start, voxel),
                steps=steps,
                iterations=iters,
                lambda_=0.0,
                fixed_coils=True,
                device=device,
            )
            R, d, x, _ = fit  # a plain tuple before bartorch named its parts
            kept["fit"] = x, R, d

    else:
        hold = {"auto": None, "yes": True, "no": False}[args.hold]
        F = E.joint(hold=hold, like=start)

        def solve(steps=args.steps, iters=args.iters):
            x = mr.gauss_newton(
                *(F, y, F.join(start)),
                iters=steps,
                cg_iters=iters,
                damping=args.damping,
            )
            kept["fit"] = F.split(x)

        if args.normal:
            J = F.linearize(F.join(start))
            d = F.join(start, torch.ones(F.encoding.shots - 1, 6))
            J.N(d)  # makes the columns, if they are held
            for name, op in (("one normal", J.N), ("of known poses", None)):
                op = op or E.posed(turns, shifts).N
                at = d if name == "one normal" else start
                print(name, measured(lambda op=op, at=at: op(at), device, 5))
    solve(1, 2)
    kept.clear()
    out = {"way": args.way, **once(solve, device)}
    x, R, d = kept["fit"]
    left = E.posed(R, d)(x) - y
    out["misfit"] = float(f"{float(left.norm() / y.norm()):.3e}")
    out["turns off"] = float(f"{float((R - turns).abs().max()):.1e}")
    out["shifts off"] = float(f"{float((d - shifts).abs().max()):.1e}")
    out["image off"] = float(f"{float((x - image).norm() / image.norm()):.3e}")
    print(json.dumps(out), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--way", choices=("mrlang", "bartorch"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--part", type=int, default=1, help="divides every size")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--free", type=int, help="MiB left free on the card")
    parser.add_argument("--damping", type=float, default=0.0)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--hold", choices=("auto", "yes", "no"), default="auto")
    parser.add_argument("--normal", action="store_true", help="one iteration too")
    args = parser.parse_args()
    if args.way:
        return one(args)
    for way in ("bartorch", "mrlang"):
        subprocess.run([sys.executable, *sys.argv, "--way", way], check=False)


if __name__ == "__main__":
    main()
