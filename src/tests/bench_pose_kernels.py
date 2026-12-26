"""Rotations with a basis or a phase and the derivatives by the pose, case by case.

    python src/tests/bench_pose_kernels.py [--device cuda] [--answers FOLDER]

Every case is a process of its own: the time, what it adds to the memory at its peak,
and how far the answer is from the one that an earlier run left in ``--answers``.
With PYTHONPATH naming another version of mrlang that is a comparison of the two:
the handmade passes went after 17a02d44.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import time

import mrlang as mr
import torch
from bench_motion import VOXEL, measured, poses, scene, shots
from mrlang._rigid import _jvp

CASES = (
    *("rotation", "change", "gradient"),
    *("shots", "shots, basis", "shots, phase", "shots, both"),
    *("shots, gradient", "joint fit", "joint fit, basis"),
)


def case_of(name, shape, coils, device):
    """A function without arguments that returns the answers."""
    turns, shifts = poses(oblique=True)
    if name in ("rotation", "change", "gradient"):
        _, x = scene(shape, 1)
        x = x.to(device)
        v = x.roll(3, -1) * (1 + 1j)
        d = shifts[1]

        def pose(d):
            return mr.RigidTransform(shape, VOXEL, turns[1], d)

        if name == "rotation":
            T = pose(d)
            return lambda: [T(x)]
        if name == "change":
            return lambda: [_jvp(lambda x, d: pose(d)(x), (x, d), (v, d))]

        def both():
            at, by = x.clone().requires_grad_(), d.clone().requires_grad_()
            return list(torch.autograd.grad(pose(by)(at), (at, by), v))

        return both
    maps, image = (t.to(device) for t in scene(shape, coils))
    lines, more, x = {"masks": shots(shape).to(device)}, {}, image
    if "basis" in name or "both" in name:
        count = 12  # four frames of three shots
        turns, shifts = poses(oblique=True, count=count)
        lines = {"positions": positions(shots(shape).repeat(4, 1, 1)).to(device)}
        g = torch.Generator().manual_seed(1)
        q = torch.linalg.qr(torch.randn(count, 4, generator=g, dtype=torch.complex64))
        more["basis"] = q[0].T.to(device)
        x = torch.stack([image * (1 + 0.2 * k) for k in range(4)])
    if "phase" in name or "both" in name:
        more["moving_phase"] = torch.polar(
            torch.ones(shape), 0.3 * torch.linspace(-1, 1, shape[-1]).expand(shape)
        ).to(device)
    E = mr.ShotSense(maps, voxel_size=VOXEL, **lines, **more)
    if "joint" in name:
        F = E.joint(turns, shifts)
        x0 = F.join(x, turns, shifts)
        J = F.linearize(x0)
        u = x0 + 0.1 * x0.roll(1)
        N = J.N
        return lambda: [N(u)]
    if "gradient" in name:
        y = E.posed(turns, shifts)(x)

        def by_poses():
            by = shifts.clone().requires_grad_()
            return list(torch.autograd.grad(E.posed(turns, by)(x), by, y * (1 + 1j)))

        return by_poses
    N = E.posed(turns, shifts).N
    return lambda: [N(x)]


def positions(masks):
    at = [m.nonzero() for m in masks]
    n = min(len(p) for p in at)
    return torch.stack([p[:n] for p in at])


def one(args):
    shape = tuple(int(n) for n in args.shape.split("x"))
    start = time.perf_counter()
    f = case_of(args.case, shape, args.coils, args.device)
    out = {"made s": round(time.perf_counter() - start, 2)}
    answers = [t.cpu() for t in f()]
    if args.answers:
        folder = pathlib.Path(args.answers)
        folder.mkdir(exist_ok=True, parents=True)
        name = f"{args.case}_{args.shape}_{args.coils}".replace(" ", "_")
        kept = folder / f"{name}.pt"
        if kept.exists():
            theirs = torch.load(kept)
            out["off"] = [
                float(f"{float((a - b).norm() / b.norm()):.1e}")
                for a, b in zip(answers, theirs, strict=True)
            ]
        else:
            torch.save(answers, kept)
    out |= measured(f, args.device, args.repeats)
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        f()
        if args.device == "cuda":
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    out["ms"] = [round(t, 2) for t in sorted(times)[:3]]
    print(json.dumps(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shape", default="32x432x496")
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--answers")
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.case:
        return one(args)
    for case in CASES:
        again = [sys.executable, __file__, *sys.argv[1:], "--case", case]
        ran = subprocess.run(again, capture_output=True, text=True)
        said = (ran.stdout if ran.returncode == 0 else ran.stderr).strip()
        print(f"{case} | {said.splitlines()[-1]}", flush=True)


if __name__ == "__main__":
    main()
