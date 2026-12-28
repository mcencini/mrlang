"""Cartesian lines read by their index, without coil images: A, A.H and CG.

    python bench/indexed_reads.py small|2d|3d|others|flat KEEP [BUDGET ...]"""

import sys

import mrlang as mr
import torch
from mrlang._sampled import Sampled
from on_card import DEVICE, dot, kept, measured, plans, rel

what, keep, budgets = sys.argv[1], sys.argv[2], sys.argv[3:] or ["none"]


def case(shape, d, share, coils=8, centred=True, pairs=False, weighted=False, seed=178, compact=False):
    """A as the product the test file builds, x, y, and A in double precision."""
    g = torch.Generator().manual_seed(seed)
    many = 1
    for n in shape[:d]:
        many *= n
    reads = max(2, round(share * many))
    flat = torch.randperm(many, generator=g)[:reads]
    flat[1] = flat[0]  # one line twice
    pos = torch.stack(torch.unravel_index(flat, shape[:d]), -1)
    if reads > 4:
        pos[2] = -1  # and a place left empty
    w = torch.randn(reads, dtype=torch.complex64, generator=g) if weighted else None
    if compact:
        maps = torch.randn(coils, *(5,) * len(shape), dtype=torch.complex64, generator=g)
        from mrlang._coils import CoilKernels

        C = CoilKernels(maps.to(DEVICE), shape)
        full = None
    else:
        maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps.to(DEVICE), shape, storage=torch.bfloat16 if pairs else None)
        full = torch.view_as_complex(torch.view_as_real(maps).bfloat16().float()) if pairs else maps
    F = mr.FFT(C.oshape, axes=range(1, len(shape) + 1), centred=centred)
    S = Sampled(pos.to(DEVICE), C.oshape, ndim=len(shape), weights=None if w is None else w.to(DEVICE))
    A = S @ F @ C
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g).to(DEVICE)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g).to(DEVICE)

    def written(v):
        axes = tuple(range(1, len(shape) + 1))
        z = full.to(DEVICE).cdouble() * v
        z = torch.fft.ifftshift(z, dim=axes) if centred else z
        z = torch.fft.fftn(z, dim=axes, norm="ortho")
        z = torch.fft.fftshift(z, dim=axes) if centred else z
        by = torch.where(pos[:, 0] < 0, 0, 1 if w is None else w).to(DEVICE)
        by = by.reshape(1, -1, *(1,) * (len(shape) - d))
        return z[(slice(None), *pos.clamp(min=0).T.to(DEVICE))] * by

    return A, x, y, written


def route(A):
    text = A.plan(DEVICE)
    return "lines alone" if "sampled phase encodes before" in text else "earlier way"


if what == "small":
    shapes = [((18, 36), 1), ((6, 30, 16), 2), ((4, 48, 20), 1), ((8, 90, 24), 2), ((5, 50, 16), 1)]
    shapes += [((64, 96), 1), ((32, 48, 64), 2), ((7, 45, 19), 2), ((18, 37), 1)]  # odd ones last
    for seed, (shape, d) in enumerate(shapes, 178):
        for share in (0.1, 0.4, 0.9):
            for centred, pairs, weighted in [(1, 0, 1), (0, 0, 0), (1, 1, 0), (0, 1, 1)]:
                A, x, y, written = case(shape, d, share, 4, bool(centred), bool(pairs), bool(weighted), seed)
                zero = torch.zeros(A.ishape, dtype=torch.complex128, device=DEVICE, requires_grad=True)
                (back,) = torch.autograd.grad(written(zero), zero, y.cdouble())
                off = rel(A(x), written(x.cdouble())), rel(A.H(y), back)
                flag = "WRONG" if max(off) > 5e-6 * (1 if not pairs else 1) else "ok"
                print(
                    f"{flag} {shape} by {d}, {share}, centred {centred}, pairs {pairs}, weights {weighted}: "
                    f"A {off[0]:.1e}, A.H {off[1]:.1e} | {route(A)}, {route(A.H)}",
                    flush=True,
                )
    sys.exit()

if what == "2d":
    cases = [((256, 256), 1, s, {}) for s in (0.05, 0.25, 0.8)]
    cases += [((256, 256), 1, 0.25, {"centred": False}), ((256, 256), 1, 0.25, {"pairs": True})]
elif what == "flat":  # around the place where the model changes its mind
    sizes = [(256, 8), (256, 32), (320, 16), (512, 8), (512, 32)]
    cases = [((n, n), 1, 0.25, {"coils": c}) for n, c in sizes]
elif what == "3d":
    cases = [((128, 128, 128), d, s, {}) for d in (2, 1) for s in (0.05, 0.25, 0.8)]
    cases += [((192, 192, 192), 2, 0.1, {})]
    cases += [((128, 128, 128), 2, 0.25, k) for k in ({"centred": False}, {"pairs": True}, {"weighted": True})]
else:  # what should keep its earlier way
    cases = [((128, 129, 128), 2, 0.25, {}), ((128, 128, 128), 2, 0.25, {"compact": True})]
    cases += [((128, 128, 128), 3, 0.05, {})]
for shape, d, share, more in cases:
    said = "x".join(map(str, shape)) + f" by {d} {round(100 * share)} percent" + "".join(f" {k} {v}" for k, v in more.items())
    for budget in budgets:
        try:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            with mr.memory(budget=None if budget == "none" else budget):
                A, x, y, _ = case(shape, d, share, **more)
                a, b = A(x), A.H(y)
                near, off = dot(A, x, y, a, b), kept(keep, said, (a, b))
                rhs = A.H(a)
                del a, b
                text = [f"A {measured(lambda: A(x))}", f"A.H {measured(lambda: A.H(y))}"]
                solve = lambda: mr.cg(A.N, rhs, lam=0.05, iters=20)  # noqa: E731
                image = kept(keep, said + " cg", (solve(),))
                text.append(f"CG 20 {measured(solve)}")
                print(
                    f"{said} | {budget} | " + " | ".join(text) + f" | off {off}, image {image}, dot {near:.1e}"
                    f" | {route(A)}, {route(A.H)}",
                    flush=True,
                )
                if budget == "none":
                    plans(A=A, AH=A.H)
        except Exception as e:  # noqa: BLE001
            print(f"{said} | {budget} | {type(e).__name__}: {str(e)[:300]}", flush=True)
