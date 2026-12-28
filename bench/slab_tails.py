"""Solves in slabs that do not divide the planes: is the tolerance kept, at what cost?

    python bench/slab_tails.py small | large [BUDGET ...]

The problems and the residual in double precision are those of test_slab_tolerance.py."""

import os
import random
import sys

import mrlang as mr
import torch
from mrlang import _each
from on_card import DEVICE, measured
from test_slab_tolerance import LAM, TOL, problem, relative_residual

calls = []
_solve = _each.solve


def seen(*args, **kwargs):
    got = _solve(*args, **kwargs)
    calls.append((type(args[0]).__name__, args[0].count, args[0].size, got is not None))
    return got


_each.solve = seen


def on_card(seed, count, axis=0, **more):
    A, b, maps, mask = problem(seed, count, axis, **more)
    maps, mask = maps.to(DEVICE), mask.to(DEVICE)
    shape = tuple(A.ishape)
    A = mr.Sense(maps, shape, mask=mask) if more.get("frames") else mr.Sense(maps, mask=mask)
    return A, b.to(DEVICE), maps, mask


def slabs(width):
    os.environ["MRLANG_PLACES"] = str(width)
    calls.clear()


if sys.argv[1] == "small":
    A, b, maps, mask = on_card(933025, 5, repeated=True)
    slabs(4)
    x = mr.cg(A.N, b, lam=LAM, tol=TOL, iters=100, check=1)
    print("933025:", calls, f"residual {relative_residual(x, b, maps, mask) / TOL:.4f} of the tolerance")
    count = {"native": 0, "refused": 0, "over": 0}
    worst = 0.0
    for seed in range(942300, 942556):
        r = random.Random(seed)
        width = r.randrange(2, 6)
        n = r.randrange(width + 1, width * 3 + 1)
        n += n % width == 0
        if seed % 8 == 3:  # one in eight divides, to compare
            n = width * r.randrange(2, 4)
        frames = seed % 4 == 0
        A, b, maps, mask = on_card(seed, n, r.randrange(3), frames=frames)
        b = b * 10.0 ** r.randrange(-3, 4)
        tol = TOL if seed % 3 else 1e-4
        slabs(width)
        x = mr.cg(A.N, b, x0=b * 0.1 if seed % 2 else None, lam=LAM, tol=tol, iters=150, check=1)
        native = any(c[1] == n and c[3] for c in calls)
        count["native" if native else "refused"] += 1
        far = relative_residual(x, b, maps, mask, frames) / tol
        worst = max(worst, far if native else 0)
        if far > 1.01 or not native:
            count["over"] += far > 1.01
            print(f"{seed}: {n} by {width}, frames {frames}, tol {tol}: {far:.4f} of the tolerance, {calls}", flush=True)
    print(f"256 solves: {count}, worst of the native ones {worst:.4f} of the tolerance")
    sys.exit()

steps = [0]
for frames in (False, True):
    for n in (5, 17, 33, 16, 32):
        g = torch.Generator().manual_seed(183 + n)
        plane = (256, 256)
        maps = torch.randn(8, *(plane if frames else (n, *plane)), dtype=torch.complex64, generator=g).to(DEVICE)
        maps /= maps.abs().square().sum(0).sqrt()
        mask = (torch.rand(*((n, *plane) if frames else (1, *plane)), generator=g) < 0.4).float().to(DEVICE)
        A = mr.Sense(maps, (n, *plane), mask=mask) if frames else mr.Sense(maps, mask=mask)
        b = A.N(torch.randn(n, *plane, dtype=torch.complex64, generator=g).to(DEVICE))
        b = b * torch.linspace(0.2, 2, n, device=DEVICE)[:, None, None]  # planes of unlike size
        for budget in sys.argv[2:] or ["none"]:
            for tol in (1e-3, 1e-4):
                try:
                    slabs(4)
                    with mr.memory(budget=None if budget == "none" else budget):
                        cg = lambda: mr.cg(A.N, b, lam=LAM, tol=tol, iters=200, check=1)  # noqa: E731
                        x = cg()
                        took = calls[:1]
                        far = relative_residual(x, b, maps, mask, frames) / tol
                        text = f"CG {measured(cg)}, residual {far:.3f} of the tolerance"
                        if tol == 1e-3:
                            tv = lambda: mr.admm(  # noqa: E731
                                A.N, b, mr.priors.TotalVariation((-2, -1), 0.01), rho=0.2, iters=20, cg_iters=10
                            )
                            text += f" | ADMM {measured(tv)}"
                    print(f"{'frames' if frames else 'planes'} {n} by 4, tol {tol} | {budget} | {text} | {took}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"{'frames' if frames else 'planes'} {n} | {budget} | {type(e).__name__}: {str(e)[:300]}", flush=True)
