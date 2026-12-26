"""Ten steps of CG on lines at random, a few places at a time (MRLANG_PLACES=1) and
whole (0): ms, MiB, and the kernels that take longest."""

import json
import os
import pathlib
import sys
import tempfile

import mrlang as mr
import torch
from by_kernel import grouped
from bench_epi import CASES, lattice, scene, timed
from ramps import any_lines

case, places, regular = sys.argv[1], sys.argv[2], sys.argv[3] == "regular"
os.environ["MRLANG_PLACES"] = places
card = torch.device("cuda")
shape, ry, rz, pf = CASES[case]
maps, x = (t.to(card) for t in scene(shape, 12))
mask = lattice(shape, ry, rz, pf)
mask = (mask if regular else any_lines(mask))[:, :, None].float().to(card)
A = mr.Sense(maps, mask=mask)
b = A.H(A(x))
run = lambda: mr.cg(A.N, b, iters=10)  # noqa: E731
y = run()
got = timed(run, card, 7)
left = float((A.N(y) - b).norm() / b.norm())
row = {"case": case, "regular": regular, "places": places, "10 CG ms": got["ms"]}
print(json.dumps({**row, "MiB": got["added_MiB"], "residual": round(left, 6)}))
acts = torch.profiler.ProfilerActivity
with torch.profiler.profile(activities=[acts.CPU, acts.CUDA]) as seen:
    run()
    torch.cuda.synchronize()
with tempfile.TemporaryDirectory() as work:
    trace = pathlib.Path(work, "t.json")
    seen.export_chrome_trace(str(trace))
    rows, idle = grouped(json.loads(trace.read_text())["traceEvents"])
for name, blocks, block, times, us in rows[:7]:
    print(f"   {us / 1e3:7.2f} ms {times:4d} x {name[:60]} {blocks} blocks {block}")
print(f"   {idle / 1e3:7.2f} ms idle")
