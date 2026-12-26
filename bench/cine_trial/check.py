"""A trial, removed again: temporal bases in slices without the readout's transform.
    MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=.../S.so python bench/cine_trial/check.py"""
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
    if found is None and type(F) is FFT and len(F.axes) == 2 and type(factors[-1]).__name__ in ('Coils', 'CoilKernels'):
        if len(between) == 1 and type(between[0]) is Mix and between[0].axis == 1 and alike(between[0]):
            return 2, factors[-1], F, None, between
        if len(factors[-1].ishape) == 3 and all(alike(_plain(f)[0]) for f in between):
            return 2, factors[-1], F, None, between
    return found
L.planes = shim
series = L.series


import mrlang as mr
from mrlang import _encodings as E

def timed(run, turns=5):
    run(); best = 9.
    for _ in range(turns):
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(3): run()
        torch.cuda.synchronize(); best = min(best, (time.perf_counter() - start) / 3)
    return 1e3 * best

def peak(run):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); held = torch.cuda.memory_allocated()
    run(); return (torch.cuda.max_memory_allocated() - held) / 2**20

print("1. every size and number of coefficients with the final kernel")
worst = 0
for P in (96, 100, 128, 160, 192, 208, 224, 240, 256, 288, 320, 352, 384, 448, 512, 640):
    line = []
    for rank in range(2, 9):
        try:
            op, x, plain = G.problem("stacked", 3, P, 4, rank)
            taken = type(L.apart(op, x.device)).__name__ != "NoneType"
            want = plain(x); off = float((op(x) - want).norm() / want.norm()); worst = max(worst, off)
            line.append(f"{timed(lambda: op(x), 2):.3f}{'' if taken else '-'}")
        except Exception as e:
            line.append("FAILED " + repr(e)[:80])
        op = x = plain = want = None
    print(f"  {P:4}", *line, flush=True)
print("  worst", worst)

print("2. contrasts, points at random: today (together) and as it is now")
for P, I, C, R in ((256, 8, 8, 4), (384, 8, 8, 4), (192, 12, 12, 3), (128, 6, 8, 3)):
    torch.manual_seed(0)
    new = dict(device="cuda", dtype=torch.complex64)
    maps = torch.randn(C, P, P, **new)
    B = torch.linalg.qr(torch.randn(32, R, device="cuda"))[0].T.contiguous()
    mask = (torch.rand(32, I, P, P, device="cuda") < 0.2).float()
    x, said = torch.randn(R, I, P, P, **new), []
    for way in (True, None):
        E._ITEMS_TOGETHER = way
        N = mr.Sense(maps, mask=mask, basis=(B, None)).N
        b = N(x)
        solve = lambda: mr.cg(N, b, iters=10, lam=0.1)
        said.append((b, solve()))
        print(f"  {I} x {P}^2, {C} coils, rank {R}, {'together' if way else 'now':8} N {timed(lambda: N(x)):7.3f} ms {peak(lambda: N(x)):6.1f} MiB, cg {timed(solve, 2):7.2f} ms {peak(solve):6.1f} MiB", flush=True)
        del N, solve
    print("   apart", *(f"{float((p - q).norm() / p.norm()):.1e}" for p, q in zip(*said)))
    del said, b
E._ITEMS_TOGETHER = None

print("3. maps kept as k-space kernels, whole lines, 256^2, 8 coils")
k = torch.randn(8, 24, 24, dtype=torch.complex64, device="cuda")
from mrlang._coils import kernels_to_maps
maps = kernels_to_maps(k, (256, 256))
B = torch.linalg.qr(torch.randn(32, 4, device="cuda"))[0].T.contiguous()
mask = (torch.rand(32, 256, 1, device="cuda") < 0.2).float()
for name, basis, n in (("basis", B, 4), ("frames", (None,), 32)):
    x = torch.randn(n, 256, 256, dtype=torch.complex64, device="cuda")
    out = []
    for way in ("today", "new"):
        L.series = series if way == "new" else (lambda *a: None)
        N = mr.Sense(k, kernels=True, image_shape=x.shape, mask=mask, basis=basis).N
        out.append(N(x))
        print(f"  {name} {way:5} {timed(lambda: N(x)):.3f} ms {peak(lambda: N(x)):.1f} MiB", flush=True)
    full = mr.Sense(maps, mask=mask, basis=basis).N(x)
    print("   against full maps", *(f"{float((full - o).norm() / full.norm()):.1e}" for o in out))
