"""Coil maps inside the NUFFT, forward and adjoint apart: time, peaks, error.

    python bench/map_banks.py small|2d|3d KEEP [BUDGET ...]     # none, 512MiB, 1GiB

``small`` compares with the written sum in double precision.  The others store their
answers in the folder KEEP, or compare with what an earlier version stored there."""
import math
import os
import pathlib
import statistics
import sys
import time

import mrlang as mr
import torch
from card_memory import peak

DEVICE = os.environ.get("ON", "cuda")
what, keep, budgets = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:] or ["none"]
keep.mkdir(exist_ok=True)


def wait():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def measured(f):
    f()
    f()
    most = peak(f) if DEVICE == "cuda" else (0.0, 0.0)
    f()
    times, until = [], time.perf_counter() + 1.5
    while len(times) < 5 or (time.perf_counter() < until and len(times) < 40):
        wait()
        begun = time.perf_counter()
        f()
        wait()
        times.append(1e3 * (time.perf_counter() - begun))
    return statistics.median(times), *most


def rel(a, b):
    return float((a - b).norm() / b.norm())


def case(kind, rank, shape, coils, frames, spokes, read):
    """The operator, its maps as (coils, sets, rank or 1, voxels) and its samples."""
    g = torch.Generator().manual_seed(174)

    def cplx(*s):
        return torch.randn(*s, dtype=torch.complex64, generator=g)

    d = len(shape)
    way = torch.nn.functional.normalize(torch.randn(frames, spokes, 1, d, generator=g), dim=-1)
    along = (torch.arange(read) + 0.5) / read - 0.5
    axes = torch.tensor([n - 0.1 for n in reversed(shape)])
    traj = (along[:, None] * way * axes).reshape(frames, spokes * read, d)
    basis = torch.linalg.qr(torch.randn(frames, frames, generator=g))[0][:, :rank].T.contiguous() if rank else None
    if not rank:
        traj = traj.reshape(-1, d)
    image = (rank, *shape) if rank else shape
    on = {"basis": None if basis is None else basis.to(DEVICE)}
    if kind in ("shared", "sets"):
        n = 2 if kind == "sets" else 1
        maps = cplx(n, coils, *shape)
        given = (maps if n > 1 else maps[0]).to(DEVICE)
        A = mr.Sense(given, traj=traj.to(DEVICE), sets=n > 1, toeplitz=False, **on)
        M = maps.transpose(0, 1)[:, :, None]
    else:
        maps = cplx(coils, *image)
        half = torch.bfloat16 if kind.startswith("pairs") else None
        if kind == "pairs shared":
            maps = maps[:, :1] if rank else maps
        C = mr.Coils(maps.to(DEVICE), image, storage=half)
        A = mr.NUFFT(traj.to(DEVICE), (coils, *image), toeplitz=False, **on) @ C
        if half:
            maps = torch.view_as_complex(torch.view_as_real(maps).to(half).float())
        M = maps.reshape(coils, 1, -1, *shape)
    x = cplx(*A.ishape).to(DEVICE)
    y = cplx(*A.oshape).to(DEVICE)
    return A, M, traj, basis, x, y


def written(M, traj, basis, x, y, shape):
    """Forward and adjoint as sums over all samples and voxels, in double precision."""
    at = torch.stack(torch.meshgrid(*[torch.arange(n) - n // 2 for n in shape], indexing="ij"), -1)
    k = traj.reshape(-1, len(shape)).to(DEVICE).double()
    turn = k / torch.tensor(shape[::-1], device=DEVICE).double()
    r = at.reshape(-1, len(shape)).flip(-1).to(DEVICE).double()
    E = torch.exp(-2j * math.pi * (turn @ r.T)) / math.sqrt(math.prod(shape))
    M = M.to(DEVICE).to(torch.complex128)
    B = torch.ones(1, 1, device=DEVICE) if basis is None else basis.to(DEVICE)
    R = B.repeat_interleave(len(k) // B.shape[1], 1).to(torch.complex128)
    M = M.flatten(3).expand(-1, -1, len(R), -1)
    X = x.to(torch.complex128).reshape(M.shape[1], len(R), -1)
    Y = y.to(torch.complex128).reshape(len(M), -1)
    fwd = torch.einsum("csav,sav,pv,ap->cp", M, X, E, R)
    adj = torch.einsum("csav,cp,pv,ap->sav", M.conj(), Y, E.conj(), R.conj())
    return fwd.reshape(y.shape), adj.reshape(x.shape)


KINDS = ("shared", "sets", "coefficients", "pairs", "pairs shared")
if what == "small":
    sizes = [((24, 20), 3, 12, 2, 40), ((25, 21), 3, 12, 2, 40), ((12, 10, 14), 3, 12, 4, 24)]
elif what == "2d":  # few and many spokes
    sizes = [((256, 256), 8, 40, 1, 512), ((256, 256), 8, 40, 16, 512)]
else:
    sizes = [((128, 128, 128), 8, 20, 20, 256), ((128, 128, 128), 8, 20, 400, 256)]
for shape, coils, frames, spokes, read in sizes:
    for rank in (None, 4):
        for kind in KINDS:
            if rank is None and kind in ("coefficients", "pairs shared"):
                continue
            size = "x".join(map(str, shape))
            name = f"{size} c{coils} {frames * spokes} spokes rank {rank or 1} {kind}"
            for budget in budgets:
                try:
                    if DEVICE == "cuda":
                        torch.cuda.empty_cache()
                    room = mr.memory(budget=None if budget == "none" else budget)
                    with room:
                        A, M, traj, basis, x, y = case(kind, rank, shape, coils, frames, spokes, read)
                        before = torch.cuda.memory_allocated() if DEVICE == "cuda" else 0
                        a, b = A(x), A.H(y)
                        dot = torch.vdot(a.flatten(), y.flatten()) - torch.vdot(x.flatten(), b.flatten())
                        dot = float(dot.abs() / (a.norm() * y.norm()))
                        mine = sum(t.untyped_storage().nbytes() for t in (a, b))
                        held = (torch.cuda.memory_allocated() - before - mine) / 2**20 if DEVICE == "cuda" else 0

                        def back():
                            z = x.clone().requires_grad_()
                            r = A(z) - y
                            (r.real.square().sum() + r.imag.square().sum()).backward()
                            return z.grad

                        if what == "small":
                            fwd, adj = written(M, traj, basis, x, y, shape)
                            wrong = f"off A {rel(a, fwd):.1e}, A.H {rel(b, adj):.1e}"
                            slope = 2 * A.H(a - y)
                            wrong += f", gradient {rel(back(), slope):.1e}"
                            print(f"{name} | {budget} | {wrong}, dot {dot:.1e}", flush=True)
                            continue
                        file = keep / (name.replace(" ", "_") + ".pt")
                        now = [t.cpu() for t in (a, b)]
                        wrong = "stored"
                        if file.exists():
                            was = torch.load(file)
                            wrong = f"A {rel(now[0], was[0]):.1e}, A.H {rel(now[1], was[1]):.1e}"
                        else:
                            torch.save(now, file)
                        del a, b, now
                        text = []
                        ways = {"A": lambda: A(x), "A.H": lambda: A.H(y), "gradient": back}
                        for part, f in ways.items():
                            ms, tensors, driver = measured(f)
                            text.append(f"{part} {ms:.2f} ms {tensors:.0f} / {driver:.0f}")
                    print(f"{name} | {budget} | " + " | ".join(text) + f" | held {held:.0f} | off {wrong}, dot {dot:.1e}", flush=True)
                    if budget == "none":
                        for part, op in (("A", A), ("A.H", A.H)):
                            for line in op.plan(DEVICE).strip().splitlines():
                                print("    ", part, line.strip()[:300], flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"{name} | {budget} | {type(e).__name__}: {str(e)[:200]}", flush=True)
if DEVICE == "cuda":
    print(f"reserved at most {torch.cuda.max_memory_reserved() >> 20} MiB")
