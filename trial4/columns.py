"""Normal of Cartesian lines with a basis: python columns.py CODE n0,n1,n2 COILS RANK KERNELS(0|24) OUT"""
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
basis = _basis(R, frames, dev)
if os.environ.get("COMPLEX"):
    basis = basis * torch.exp(1j * torch.linspace(0, 2, frames, device=dev)) * torch.exp(1j * torch.arange(R, device=dev)[:, None] * torch.linspace(0, 1, frames, device=dev) ** 2)
A = mr.Sense(smooth, mask=mask, basis=basis, **({"storage": torch.bfloat16} if os.environ.get("PAIRS") else {}), **({"kernels": m} if m else {}))
del full, smooth
x = torch.randn(R, *shape, dtype=torch.complex64, generator=g).to(dev)
N = A.N
y = N(x); sync()
import gc; gc.collect(); torch.cuda.empty_cache(); base = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats(); N(x); sync()
from mrlang import _runtime
peak = (torch.cuda.max_memory_allocated() - base) / 2**20
held = _runtime.lines().mrlang_lines_held_bytes() / 2**20
took = []
for _ in range(15):
    sync(); t = time.perf_counter(); N(x); sync(); took.append(1e3 * (time.perf_counter() - t))
took.sort()
says = ""
if os.path.exists(out):
    want = torch.load(out); says = "off %.1e" % float((y.cpu() - want).norm() / want.norm())
else:
    torch.save(y.cpu(), out)
print(shape, "coils", C, "rank", R, "kernels", m, "columns", os.environ.get("MRLANG_COLUMNS", "-"), "median %.2f best %.2f ms, peak %.0f, held %.0f MiB" % (took[7], took[0], peak, held), dict(_runtime.LINE_CALLS), says, "complex" if os.environ.get("COMPLEX") else "real", "pairs" if os.environ.get("PAIRS") else "full", flush=True)
