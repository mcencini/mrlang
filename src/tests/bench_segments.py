"""Segments along the readout (off-resonance, T2* decay) on a card: the
normal of ``mr.Segmented`` in its one-operator form against the chains, with
the card's peak beside the time.  One form a process.

    python tests/bench_segments.py --form basis --only 192 --coils 4 --segments 6
    python tests/bench_segments.py --form chains --cartesian
    python tests/bench_segments.py --form basis --only 256 --coils 8 --segments 6 \
        --basis 5 --frames 48 --shots 8     # flat radial fingerprinting
"""

import argparse
import json
import math
import statistics
import time

import mrlang as mr
import torch
from mrlang import _runtime

parser = argparse.ArgumentParser()
parser.add_argument("--form", default="auto", choices=["auto", "basis", "chains"])
parser.add_argument("--only", type=int, default=192)
parser.add_argument("--coils", type=int, default=4)
parser.add_argument("--segments", type=int, default=6)
parser.add_argument("--samples", type=float, default=1.0, help="per voxel")
parser.add_argument("--basis", type=int, default=0, help="coefficients, a flat image")
parser.add_argument("--frames", type=int, default=48, help="with a basis")
parser.add_argument("--shots", type=int, default=8, help="spokes a frame, with a basis")
parser.add_argument("--cartesian", action="store_true")
parser.add_argument("--repeats", type=int, default=15)
parser.add_argument("--budget", default=None)
parser.add_argument("--cpu", action="store_true", help="a dry run of this script")
args = parser.parse_args()
dev = "cpu" if args.cpu else "cuda"
if args.budget:
    _budget = mr.memory(budget=args.budget)  # held: it ends with its object
    _budget.__enter__()


def card() -> float:
    if dev == "cpu":
        return 0.0
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


g = torch.Generator().manual_seed(1)
n, L = args.only, args.segments
spatial = (n, n) if args.basis else (n, n, n)
maps = torch.randn(args.coils, *spatial, dtype=torch.complex64, generator=g).to(dev)
out = {"n": n, "coils": args.coils, "segments": L, "form": args.form}
if args.basis:
    T, R = args.frames, args.basis
    turn = 2 * math.pi * torch.rand(T, args.shots, 1, generator=g)
    r = torch.linspace(-n / 2, n / 2 - 1, 2 * n)
    traj = torch.stack([torch.cos(turn) * r, torch.sin(turn) * r], -1).to(dev)
    basis = torch.linalg.qr(torch.randn(T, R, generator=g))[0].T.contiguous().to(dev)
    E = mr.Sense(maps, traj=traj, basis=basis)
    t = torch.linspace(0, 1, 2 * n)
    b = torch.exp(2j * math.pi * torch.arange(L)[:, None] * t[None, :] / L)
    out.update(basis=R, frames=T, shots=args.shots, samples=traj[..., 0].numel())
elif args.cartesian:
    mask = (torch.rand(spatial, generator=g) < 0.3).float().to(dev)
    E = mr.Sense(maps, mask=mask)
    # The readout is the last axis: time runs along it.
    t = torch.linspace(0, 1, n)
    b = torch.exp(2j * math.pi * torch.arange(L)[:, None] * t[None, :] / L)
else:
    readout = 1024
    shots = max(1, int(args.samples * math.prod(spatial) / readout))
    traj = ((torch.rand(shots, readout, 3, generator=g) - 0.5) * n).to(dev)
    E = mr.Sense(maps, traj=traj)
    t = torch.linspace(0, 1, readout)
    b = torch.exp(2j * math.pi * torch.arange(L)[:, None] * t[None, :] / L)
    out["samples"] = shots * readout
c = torch.randn(L, *spatial, dtype=torch.complex64, generator=g).to(dev)
before = card()
t0 = time.perf_counter()
S = mr.Segmented(E, b.to(torch.complex64).to(dev), c, form=args.form)
N = S.N
x = torch.randn(N.ishape, dtype=torch.complex64, generator=g).to(dev)
was = dict(_runtime.LINE_CALLS)
y = N(x)
if dev == "cuda":
    torch.cuda.synchronize()
out["setup_s"] = round(time.perf_counter() - t0, 2)
out["setup_MiB"] = round(card())
times, peak = [], card()
for _ in range(args.repeats):
    t0 = time.perf_counter()
    y = N(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    times.append(1e3 * (time.perf_counter() - t0))
    peak = max(peak, card())
out.update(
    ms=round(statistics.median(times), 2),
    min=round(min(times), 2),
    max=round(max(times), 2),
    card_MiB=round(peak),
    before_MiB=round(before),
    line_calls={k: _runtime.LINE_CALLS[k] - was[k] for k in was},
    norm=float(y.norm()),
)
print(json.dumps(out))
try:
    print(N.plan(dev))
except Exception as e:  # the plan is only for reading
    print("plan:", e)
