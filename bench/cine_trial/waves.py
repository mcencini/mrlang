"""Wave encoding with slices and a basis.  TRIAL=today: as before, installed library;
new: one weight a readout, one kernel (W.so)."""
import os, sys, time
import torch, mrlang as mr
from mrlang import _coils, _encodings as E, _runtime

mode = os.environ.get("TRIAL", "today")
DEV = os.environ.get("TRIAL_DEV", "cuda")
card = DEV == "cuda"
torch.manual_seed(0)
g = dict(dtype=torch.complex64, device=DEV)
from mrlang import _wave
if mode == "today":
    _wave._in_lines = lambda *a: None


def wait():
    if card:
        torch.cuda.synchronize()


def timed(run, turns=5):
    run(); best = 99.0
    for _ in range(turns):
        wait(); start = time.perf_counter(); run(); wait()
        best = min(best, time.perf_counter() - start)
    return 1e3 * best


def peak(run):
    if not card:
        return 0
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); held = torch.cuda.memory_allocated()
    run(); return (torch.cuda.max_memory_allocated() - held) / 2**20


def shown(name, A, solve=True):
    N, x = A.N, torch.randn(A.ishape, **g)
    y, want = N(x), A.H(A(x))
    off = float((y - want).norm() / want.norm()); del want, y
    line = f"{mode:7} {name:52} off {off:.1e}  N {timed(lambda: N(x)):8.3f} ms {peak(lambda: N(x)):6.0f} MiB"
    if solve:
        b = N(x)
        run = lambda: mr.cg(N, b, iters=10, lam=0.1)
        line += f"  CG10 {timed(run, 3):8.2f} ms {peak(run):6.0f} MiB"
    if solve:
        axes = (-3, -2, -1) if "^3" in name else (-2, -1)
        run = lambda: mr.fista(N, b, mr.priors.Wavelet(axes, 1e-3), iters=10, step=0.1)
        line += f"  FISTA10 {timed(run, 3):8.2f} ms {peak(run):6.0f} MiB"
        run = lambda: mr.admm(N, b, mr.priors.TotalVariation(axes, 1e-3), iters=5, cg_iters=2, rho=1.0)
        line += f"  ADMM5x2 {timed(run, 3):8.2f} ms {peak(run):6.0f} MiB"
    print(line + "  " + N.plan().split("\n")[0][:70], flush=True)


def basis(T, K):
    return torch.linalg.qr(torch.randn(T, T, device=DEV))[0][:K].contiguous()


def unit(*s):
    return torch.polar(torch.ones(s, device=DEV), 6 * torch.rand(s, device=DEV))


def wave(S, K, n, C, T, d=2):
    """n: the image, (y, x) or (z, y, x); S slices or slabs with a wave each, 0: one image."""
    over = (*n[:-1], 2 * n[-1])
    along = (*n[:-1], 1)
    m = (torch.rand(*((T,) if T > 1 else ()), *along, device=DEV) < 0.25).float()
    how = {"basis": basis(T, K) if K else (None,)} if T > 1 else {}
    lead = (S,) if S else ()
    psf = unit(*lead, *over)
    if len(n) == 3:
        psf = unit(*lead, n[0], 1, over[2]) * unit(*lead, 1, n[1], over[2])
    if S:
        how["slice_phase"] = unit(S, *along)
    wait(); start = time.perf_counter(); before = torch.cuda.memory_allocated() if card else 0
    maps = torch.randn(*lead, C, *n, **g)
    A = mr.Wave(maps, over[-1], psf, mask=m, **how)
    A.N(torch.randn(A.ishape, **g)); wait()
    kept = ((torch.cuda.memory_allocated() - before) if card else 0) - 8 * maps.numel()
    print(f"        setup and first {1e3 * (time.perf_counter() - start):.0f} ms, keeps {kept / 2**20:.1f} MiB beside maps")
    size = "x".join(map(str, n)) + ("^3" if len(n) == 3 else "")
    shown(f"wave {S} slices {K} coeff {size} c{C} t{T}", A)


todo = [(2, 0, (256, 256), 16, 1), (3, 0, (256, 256), 16, 1), (3, 0, (256, 256), 16, 8), (0, 4, (256, 256), 16, 48)]
todo += [(2, 3, (256, 256), 16, 48), (3, 2, (256, 256), 32, 48), (3, 4, (256, 256), 16, 48)]
todo += [(0, 4, (64, 256, 256), 8, 48), (0, 3, (128, 192, 192), 8, 48), (2, 0, (32, 256, 256), 8, 1), (2, 2, (32, 192, 192), 8, 24)]
if not card:
    todo = [(S, K, tuple(v // 8 if v > 32 else v // 4 for v in n), 2, T) for S, K, n, C, T in todo]
for a in todo:
    try:
        wave(*a)
    except Exception as e:
        print(f"{mode:7} wave {a} FAILED {e!r}"[:300], flush=True)
        if "-v" in sys.argv:
            raise
    if card:
        torch.cuda.empty_cache()
