"""A stored function in float32, bfloat16 and float16 with a unit: time, memory, error.
python halves.py CODE radial|points N COILS full|half|unit"""
import math, os, sys, time
os.environ.setdefault("MRLANG_LINES", "1")
code, kind, n, C, how = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path[:0] = [code + "/bench", code + "/src/tests"]
import torch
import mrlang as mr
from cases import _basis, _scene, Case
dev = torch.device(sys.argv[6] if len(sys.argv) > 6 else "cuda")
sync = torch.cuda.synchronize if dev.type == "cuda" else lambda: None
R, frames = 4, 16
maps, x = _scene(Case("x", (n,) * 3, C, R), dev)
g, basis = torch.Generator().manual_seed(1), _basis(R, frames, dev)
if kind == "radial":
    way = torch.nn.functional.normalize(torch.randn(frames, 10 * n * n // (8 * frames), 1, 3, generator=g), dim=-1)
    traj = (torch.linspace(-n / 2, n / 2, 2 * n)[:, None] * way).to(dev)
    A = mr.Sense(maps, traj=traj, basis=basis, toeplitz="lines")
else:
    at = torch.randint(0, n, (frames, n**3 // (4 * frames), 3), generator=g)
    A = mr.Sense(maps, (R, n, n, n), positions=at.to(dev), basis=basis)


def normal(storage):
    for f in A._factors():
        if hasattr(f, "storage"):
            f.storage = storage
            if hasattr(f, "psf_tolerance") and storage is None:
                f.psf_tolerance = 0.999e-3
    A.__dict__.pop("_cache", None)
    for f in (A, *A._factors()):
        f._kept.clear()
    N = A.N
    return N, [m for m in N._factors() if isinstance(m, mr.Mix)]


N, held = normal(None)
exact = [m.weights.float().cpu().clone() for m in held]
want = N(x).cpu()
print("float32 weights:", [(m.weights.dtype, tuple(m.weights.shape)) for m in held])
unit = 1.0
if how != "full":
    del N, held
    N, held = normal(torch.bfloat16)
    print("stored as", [(m.weights.dtype, tuple(m.weights.shape)) for m in held])
    if how == "unit":
        big = max(float(t.abs().max()) for t in exact)
        unit = 2.0 ** math.ceil(math.log2(big / 65000))
        for m, t in zip(held, exact):
            h = (t / unit).to(torch.float16)
            m.weights.copy_(h.view(torch.bfloat16).to(dev))
        print("unit", unit, "largest / smallest not zero",
              big / min(float(t[t != 0].abs().min()) for t in exact))
    else:
        for m, t in zip(held, exact):
            m.weights.copy_(t.to(torch.bfloat16).to(dev))
del exact, A
y = N(x); sync()
if dev.type == "cuda":
    torch.cuda.empty_cache(); base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats(); N(x)
    print("peak MiB beside data %.0f" % ((torch.cuda.max_memory_allocated() - base) / 2**20))
took = []
for _ in range(12):
    sync(); t = time.perf_counter(); N(x); sync(); took.append(1e3 * (time.perf_counter() - t))
got = y.cpu() * unit
from mrlang import _runtime
print(dict(_runtime.LINE_CALLS))
print(f"{kind} {n} {C} coils {how}: median {sorted(took)[6]:.2f} ms, best {min(took):.2f}, off {float((got - want).norm() / want.norm()):.2e}")
