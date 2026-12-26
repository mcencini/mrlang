"""A trial, removed again: temporal bases in slices without the readout's transform.
    MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=.../S.so python bench/cine_trial/basis.py [again]"""
import os, sys, time
import torch
sys.path.insert(0, "bench/plane_in_cache")
import generated as G
import mrlang._layout as L
from mrlang._linop import FFT, Coils, Mix
from mrlang._rewrite import _plain

planes = L.planes
def shim(factors, alike):  # the compiler's rule, not built for this machine yet
    found = planes(factors, alike)
    F, between = factors[-2], factors[2:-2]
    if found is None and type(F) is FFT and len(F.axes) == 2 and type(factors[-1]) is Coils:
        if len(between) == 1 and type(between[0]) is Mix and between[0].axis == 1 and alike(between[0]):
            return 2, factors[-1], F, None, between
    return found
L.planes = shim
series = L.series

problem = G.problem
def made(kind, items, P, coils, rank):
    """Also: stacked with maps in bfloat16 or a complex basis, slices without a basis."""
    if kind in ("half", "complex", "whole"):
        op, x, plain = problem("stacked", items, P, coils, rank)
        C, F, K, *_ = op._factors()[::-1][0], op._factors()[-2], op._factors()[2]
        import mrlang as mr
        if kind == "half":
            C = mr.Coils(C.weights, C.ishape, storage=torch.bfloat16)
        elif kind == "complex":
            K = Mix(K.weights * (1 + 0j), K.ishape, axis=1, packed=True)
        else:
            mask = (torch.rand(items, P, 1, device="cuda") < 0.3).float()
            m = C.weights[:, 0]
            C = mr.Coils(m, (items, P, P))
            F = FFT(C.oshape, axes=(2, 3))
            order = torch.fft.ifftshift(mask, 1)
            def plain(x):
                y = torch.zeros_like(x)
                for c in m:
                    y += c.conj() * torch.fft.ifft2(torch.fft.fft2(c * x) * order)
                return y
            return C.H @ F.H @ mr.Diagonal(mask, C.oshape) @ F @ C, x[0].clone(), plain
        return C.H @ F.H @ K @ F @ C, x, plain
    return problem(kind, items, P, coils, rank)

def one(kind, items, P, coils, rank, way, order="1", most="16"):
    os.environ["TRIAL_ORDER"], os.environ["TRIAL_T"] = order, most
    L.series = series if way == "new" else (lambda *a: None)
    op, x, plain = made(kind, items, P, coils, rank)
    want = plain(x)
    held = torch.cuda.memory_allocated() - want.numel() * 8
    y = op(x)
    off = float((y - want).norm() / want.norm())
    del y, want
    torch.cuda.reset_peak_memory_stats()
    best, turns = 9., 1
    for _ in range(6):
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(turns): op(x)
        torch.cuda.synchronize(); spent = time.perf_counter() - start
        best, turns = min(best, spent / turns), max(3, min(100, int(0.03 / spent) + 1))
    peak = (torch.cuda.max_memory_allocated() - held - x.numel() * 8) / 2**20
    print(f"{kind:7} {items:3} x {P}^2 {coils:2} coils rank {rank} {way:5} strips-first {order} most {most:>2}"
          f" {1e3 * best:8.3f} ms {peak:6.1f} MiB off {off:.1e}", flush=True)
    del op, x, plain
    torch.cuda.empty_cache()

def tried(*a):
    try:
        one(*a)
    except Exception as e:
        print(a, "FAILED", repr(e)[:200], flush=True)
        torch.cuda.empty_cache()

for case in [("stacked", 24, 320, 8, 4), ("stacked", 16, 384, 8, 4), ("stacked", 32, 256, 8, 2), ("stacked", 32, 256, 8, 3),
             ("stacked", 24, 256, 8, 5), ("stacked", 16, 256, 8, 8), ("stacked", 16, 384, 8, 6), ("stacked", 32, 128, 8, 4), ("stacked", 32, 160, 8, 3)]:
    tried(*case, "today")
    for most in ("16", "4", "2", "1"):
        tried(*case, "new", "1", most)
for case in [("half", 32, 256, 8, 4), ("complex", 32, 256, 8, 4), ("basis", 8, 256, 32, 4)]:
    tried(*case, "new")
for case in [("cine", 20, 256, 8, 1), ("cine", 20, 384, 8, 1), ("cine", 20, 512, 8, 1), ("whole", 256, 256, 8, 1), ("whole", 96, 384, 8, 1), ("whole", 192, 192, 8, 1)]:
    for order in "01":
        tried(*case, "new", order)

import mrlang as mr
def solve(way):
    L.series = series if way == "new" else (lambda *a: None)
    op, x, _ = made("basis", 8, 256, 8, 4)
    b = op(x)
    torch.cuda.empty_cache()
    held = torch.cuda.memory_allocated()
    for _ in range(4):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
        y = mr.cg(op, b, iters=10, lam=0.1)
        torch.cuda.synchronize(); spent = time.perf_counter() - start
    print(f"cg, 10 steps, basis 8 x 256^2 {way} {1e3 * spent:.2f} ms, {(torch.cuda.max_memory_allocated() - held) / 2**20:.0f} MiB", flush=True)
    return y
os.environ["TRIAL_ORDER"], os.environ["TRIAL_T"] = "1", "16"
a, b = solve("today"), solve("new")
print("apart", float((a - b).norm() / a.norm()))
