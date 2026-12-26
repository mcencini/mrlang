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

def one(kind, items, P, coils, rank, way, order="0", most="16"):
    os.environ["TRIAL_ORDER"], os.environ["TRIAL_T"] = order, most
    L.series = series if way == "new" else (lambda *a: None)
    op, x, plain = G.problem(kind, items, P, coils, rank)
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

CASES = [("basis", 1, 256, 8, 4), ("basis", 1, 384, 8, 4), ("basis", 8, 256, 8, 4), ("stacked", 32, 256, 8, 4),
         ("stacked", 32, 192, 8, 4), ("stacked", 24, 320, 8, 4), ("stacked", 16, 384, 8, 4), ("stacked", 32, 256, 8, 2),
         ("stacked", 32, 256, 8, 3), ("stacked", 24, 256, 8, 5), ("stacked", 16, 256, 8, 8), ("stacked", 32, 128, 8, 4)]
for case in CASES:
    one(*case, "today")
    for order in "01":
        for most in ("16", "4", "2") if case[2] <= 256 else ("16", "2", "1"):
            one(*case, "new", order, most)
