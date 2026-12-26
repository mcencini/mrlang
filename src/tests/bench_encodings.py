"""One representative normal operator of each kind of encoding on a card:
time and the card's peak, once with the plain fused kernel (cuFFT between
generated loops, MRLANG_LINES=0 in the environment) and once with the
generated line kernel (MRLANG_LINES=1); without either, what is the default.
One case a process.

    MRLANG_LINES=0 python tests/bench_encodings.py --case cartesian --only 192 --coils 8
    MRLANG_LINES=1 python tests/bench_encodings.py --case wave
"""

import argparse
import json
import os
import statistics
import time

import mrlang as mr
import torch
from mrlang import _runtime

CASES = (
    "cartesian",  # 3-D mask
    "subspace",  # 3-D masks, a basis of 4 over 20 frames
    "igrog",  # samples on the grid (after iGROG), a basis of 4
    "cine",  # 2-D + time, a mask per frame
    "wave",  # wave-CAIPI, readout oversampled three times
    "shuffling",  # wave with 20 frames on a basis of 4
    "wavesegments",  # wave with 4 segments along the readout
    "stack",  # stack of stars
)
parser = argparse.ArgumentParser()
parser.add_argument("--case", required=True, choices=CASES)
parser.add_argument("--only", type=int, default=192)
parser.add_argument(
    "--shape",
    type=int,
    nargs=3,
    default=None,
    help="z y x of the Cartesian, subspace and wave cases, which are often "
    "far from cubes: few partitions, a long readout",
)
parser.add_argument("--coils", type=int, default=8)
parser.add_argument(
    "--kernels",
    type=int,
    default=0,
    help="the coils are k-space kernels of this size, as NLINV finds them, and "
    "full maps never exist (cartesian, subspace, igrog)",
)
parser.add_argument(
    "--bartorch", action="store_true", help="bartorch's normal of the same case"
)
parser.add_argument("--repeats", type=int, default=15)
parser.add_argument("--budget", default=None)
parser.add_argument(
    "--solve",
    type=int,
    default=0,
    help="time this many steps of regularized conjugate gradients instead of "
    "the operator alone, with their inner product in the operator's last "
    "store under MRLANG_ENDS=1 MRLANG_LINES=1; ms are of one step",
)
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


g = torch.Generator().manual_seed(2)
n, coils, rank, frames = args.only, args.coils, 4, 20


nz, ny, nx = args.shape or (n, n, n)


def rnd(*shape):
    return torch.randn(*shape, dtype=torch.complex64, generator=g).to(dev)


def encoded(maps, shape, mask=None, positions=None, basis=None):
    """The encoding by mrlang, or bartorch's with its normal as ``N``."""
    if not args.bartorch:
        how = {"mask": mask, "positions": positions, "basis": basis}
        return mr.Sense(maps, shape, kernels=bool(args.kernels), **how)
    import types

    import bartorch

    if basis is not None:
        basis = basis.to(torch.complex64)
    A = bartorch.linop.CartesianSense(
        maps,
        shape,
        mask,
        positions=positions,
        basis=basis,
        device=dev,
        kernels=bool(args.kernels),
        ndim=3,
    )
    return types.SimpleNamespace(N=A.gram())


def sensitivities(*spatial):
    """Every coil's map, or its kernel."""
    return rnd(coils, *([args.kernels] * 3 if args.kernels else spatial))


before = card()
t0 = time.perf_counter()
if args.case == "cartesian":
    mask = (torch.rand(nz, ny, nx, generator=g) < 0.3).float().to(dev)
    given, shape = {"mask": mask}, (nz, ny, nx)
    E = encoded(sensitivities(*shape), shape, **given)
elif args.case == "subspace":
    mask = (torch.rand(frames, nz, ny, 1, generator=g) < 0.1).float()
    mask = mask.expand(frames, nz, ny, nx).contiguous().to(dev)
    basis = torch.randn(rank, frames, generator=g).to(dev)
    shape = (rank, nz, ny, nx)
    E = encoded(sensitivities(nz, ny, nx), shape, mask=mask, basis=basis)
elif args.case == "igrog":
    count = n * n * n // (2 * frames)
    positions = torch.randint(0, n, (frames, count, 3), generator=g).to(dev)
    basis = torch.randn(rank, frames, generator=g).to(dev)
    shape = (rank, n, n, n)
    E = encoded(sensitivities(n, n, n), shape, positions=positions, basis=basis)
elif args.case == "cine":
    m = 2 * n
    mask = (torch.rand(frames, m, m, generator=g) < 0.2).float().to(dev)
    E = mr.Sense(rnd(coils, m, m), mask=mask, basis=(None,))
    shape = (frames, m, m)
elif args.case in ("shuffling", "wavesegments"):
    # Several images behind the wave's transforms: a temporal basis, or
    # segments along the readout.
    readout = 3 * nx
    psf = mr.wave_psf(readout, (nz, ny), 4.0, 18000.0, 8, 5.0, 0.1).to(dev)
    some = (frames,) if args.case == "shuffling" else ()
    mask = (torch.rand(*some, nz, ny, 1, generator=g) < 0.1).float()
    mask = mask.expand(*some, nz, ny, readout).contiguous().to(dev)
    maps = rnd(coils, nz, ny, nx)
    if args.case == "shuffling":
        basis = torch.randn(rank, frames, generator=g).to(dev)
        E = mr.Wave(maps, readout, psf, mask=mask, basis=basis)
        shape = (rank, nz, ny, nx)
    else:
        E = mr.Wave(maps, readout, psf, mask=mask)
        E = mr.Segmented(E, rnd(rank, readout), rnd(rank, nz, ny, nx), form="basis")
        shape = (nz, ny, nx)
elif args.case == "wave":
    readout = 3 * nx
    psf = mr.wave_psf(readout, (nz, ny), 4.0, 18000.0, 8, 5.0, 0.1).to(dev)
    mask = (torch.rand(nz, ny, 1, generator=g) < 0.3).float()
    mask = mask.expand(nz, ny, readout).contiguous().to(dev)
    E = mr.Wave(rnd(coils, nz, ny, nx), readout, psf, mask=mask)
    shape = (nz, ny, nx)
else:
    spokes, readout = n, n
    angle = torch.rand(spokes, generator=g) * 3.14159
    r = torch.linspace(-n / 2, n / 2 - 1, readout)
    plane = torch.stack(
        [r[None] * angle.sin()[:, None], r[None] * angle.cos()[:, None]], -1
    )
    z = torch.arange(n) - n // 2
    traj = torch.cat(
        [z[:, None, None, None].expand(n, spokes, readout, 1).float(),
         plane[None].expand(n, spokes, readout, 2)], -1
    )  # fmt: skip
    E = mr.Sense(rnd(coils, n, n, n), traj=traj.reshape(-1, readout, 3).to(dev))
    shape = (n, n, n)
N = E.N
x = rnd(*shape)
apply, per = N, 1
if args.solve:
    from mrlang import _native

    per = args.solve

    def apply(b):
        return _native.cg(N, b, 0.01, None, per, 0.0, 1)


was = dict(_runtime.LINE_CALLS)
y = apply(x)
if dev == "cuda":
    torch.cuda.synchronize()
out = {"case": args.case, "n": n, "coils": coils}
out["lines"] = os.environ.get("MRLANG_LINES", "default")
out["solve"], out["ends"] = args.solve, os.environ.get("MRLANG_ENDS") == "1"
out["setup_s"] = round(time.perf_counter() - t0, 2)
out["setup_MiB"] = round(card())
times, peak = [], card()
for _ in range(args.repeats):
    t0 = time.perf_counter()
    y = apply(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    times.append(1e3 * (time.perf_counter() - t0) / per)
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
