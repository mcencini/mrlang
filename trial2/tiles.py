"""Tiles of the three passes with a basis: python tiles.py CODE n0,n1,n2 COILS RANK KERNELS -"""
import os, sys, time
code, shape, C, R, m, out = sys.argv[1], tuple(map(int, sys.argv[2].split(","))), *map(int, sys.argv[3:6]), sys.argv[6]
sys.path[:0] = [code + "/bench"]
import torch
import mrlang as mr
from cases import _basis
g = torch.Generator().manual_seed(0)
dev, frames = torch.device("cuda"), 16
sync = torch.cuda.synchronize
mask = (torch.rand(frames, *shape[:2], 1, generator=g) < 0.25).float().expand(frames, *shape).to(dev)
full = torch.randn(C, 8, 8, 8, dtype=torch.complex64, generator=g).to(dev)
smooth = torch.stack([torch.complex(*[torch.nn.functional.interpolate(p[None, None], shape, mode="trilinear")[0, 0] for p in (f.real, f.imag)]) for f in full])
A = mr.Sense(smooth, mask=mask, basis=_basis(R, frames, dev), **({"kernels": m} if m else {}))
del full, smooth
x = torch.randn(R, *shape, dtype=torch.complex64, generator=g).to(dev)
N = A.N

import collections, re
from torch.profiler import ProfilerActivity, profile
from mrlang import _runtime
want = None


def timed():
    took = []
    for _ in range(9):
        sync(); t = time.perf_counter(); N(x); sync(); took.append(1e3 * (time.perf_counter() - t))
    return sorted(took)[4]


def parts():
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        N(x); sync()
    t = collections.defaultdict(float)
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            m = re.search(r"Across(In|Middle|Out)", e.name)
            t[m[1] if m else e.name[:40]] += (e.time_range.end - e.time_range.start) / 1e3
    return {k: round(v, 2) for k, v in t.items() if v > 0.05}


ways = [(None, None, None, 1), (None, None, None, 0), (None, None, 256, 1), (None, None, 64, 1)]
if R * 8 <= 32:
    ways += [(8, 8, 256, 1), (8, 8, 256, 0), (8, 8, 128, 0), (8, 8, 192, 0), (8, 4, 256, 0)]
if R == 4:
    ways += [(2, 2, 128, 1), (2, 2, 64, 1)]
print(shape, "coils", C, "rank", R, "kernels", m, flush=True)
for o, i, th, pad in ways:
    for k, v in (("A_OUT", o), ("A_IN", i), ("A_THR", th), ("A_PAD", pad)):
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = str(v)
    y = N(x)
    if want is None:
        want = y.clone()
    off = float((y - want).norm() / want.norm())
    print("  outer %s inner %s threads %s pad %s: %.2f ms" % (o, i, th, pad, timed()), parts(), "off %.0e" % off, dict(_runtime.LINE_CALLS), flush=True)
