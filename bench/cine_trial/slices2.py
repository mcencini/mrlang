"""Slices excited together beside frames, contrasts or a basis.  TRIAL=today: maps repeated
for every coefficient, installed library; passes: maps read once (S.so); new: with the one
pass where the pattern is alike along the readout (S.so)."""
import os, sys, time
import torch, mrlang as mr
from mrlang import _coils, _encodings as E, _runtime

mode = os.environ.get("TRIAL", "today")
DEV = os.environ.get("TRIAL_DEV", "cuda")
card = DEV == "cuda"
torch.manual_seed(0)
g = dict(dtype=torch.complex64, device=DEV)
if mode == "today":
    def repeated(by_coil, rank, storage):
        if rank > 1:
            by_coil = by_coil.repeat_interleave(rank, 1)
        return _coils.Coils(by_coil, by_coil.shape[1:], storage=storage)
    E._served = repeated
if mode != "new":
    E._slices_in_one_pass = lambda *a: None
    _runtime.series_fits = lambda *a, **k: False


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


def alone(S, n, C):
    m = (torch.rand(n, 1, device=DEV) < 0.25).float()
    A = mr.Sense(torch.randn(S, C, n, n, **g), mask=m, slice_phase=unit(S, n, 1))
    shown(f"lines {S} slices, one image {n}^2 c{C}", A)


def basis(T, K):
    return torch.linalg.qr(torch.randn(T, T, device=DEV))[0][:K].contiguous()


def unit(*s):
    return torch.polar(torch.ones(s, device=DEV), 6 * torch.rand(s, device=DEV))


def lines(S, K, n, C, T, points=False, contrasts=0):
    m = (torch.rand(*((contrasts,) if contrasts else ()), T, n, n if points else 1, device=DEV) < 0.25).float()
    how = {"basis": (None, basis(T, K)) if contrasts else basis(T, K)} if K else {}
    if not K:
        how = {"basis": (None,)}
    A = mr.Sense(torch.randn(S, C, n, n, **g), mask=m, slice_phase=unit(S, n, 1), **how)
    shown(f"{'points' if points else 'lines'} {S} slices {K or 'no'} coeff {contrasts or 'no'} contrasts {n}^2 c{C} t{T}", A)


def radial(S, K, n, C, T):
    a = torch.rand(T, 12, 1, device=DEV) * 3.14159
    r = torch.linspace(-0.5, 0.5, 2 * n, device=DEV) * n
    k = torch.stack([r * a.cos(), r * a.sin()], -1)
    A = mr.Sense(torch.randn(S, C, n, n, **g), traj=k, slice_phase=unit(S, T, 12) if 0 else unit(S, 12), basis=basis(T, K))
    shown(f"radial {S} slices {K} coeff {n}^2 c{C} t{T}", A)


def volume(S, K, n, C, T):
    m = (torch.rand(T, n, n, 1, device=DEV) < 0.2).float()
    A = mr.Sense(torch.randn(S, C, n, n, n, **g), mask=m, sets=True, basis=basis(T, K))
    shown(f"volume {S} sets {K} coeff {n}^3 c{C} t{T}", A)


def moved(S, K, n, C, T, on, points=True):
    old = E._moved
    if not on:
        E._moved = lambda *a, **k: None
    m = (torch.rand(T, n, n if points else 1, device=DEV) < 0.25).float()
    y = torch.arange(n, device=DEV, dtype=torch.float64)
    p = torch.stack([torch.exp(-2j * torch.pi * y * (s * (n // S)) / n) for s in range(S)])[..., None].to(torch.complex64)
    A = mr.Sense(torch.randn(S, C, n, n, **g), mask=m, slice_phase=p, basis=basis(T, K) if K else (None,))
    shown(f"shifted {'points' if points else 'lines'} {S} coeff {K} {n}^2 c{C} t{T} moves {'on' if on else 'off'}", A)
    E._moved = old


def wave(S, K, n, C, T):
    m = (torch.rand(*((T,) if T > 1 else ()), n, 1, device=DEV) < 0.25).float()
    how = {"basis": basis(T, K) if K else (None,)} if T > 1 else {}
    A = mr.Wave(torch.randn(S, C, n, n, **g), 2 * n, unit(S, n, 2 * n), mask=m, slice_phase=unit(S, n, 1), **how)
    shown(f"wave {S} slices {K} coeff {n}^2 c{C} t{T}", A)


def wave3(S, K, n, C, T):
    m = (torch.rand(*((T,) if T > 1 else ()), n, n, 1, device=DEV) < 0.2).float()
    how = {"basis": (None,)} if T > 1 else {}
    if S > 1:
        how["sets"] = True
    A = mr.Wave(torch.randn(*((S,) if S > 1 else ()), C, n, n, n, **g), 2 * n, unit(n, n, 2 * n), mask=m, **how)
    shown(f"wave {S} sets {n}^3 c{C} echoes {T}", A)


q = 1 if card else 8
c = 1 if card else 4
todo = [(lines, S, 0, 256, 16, 64) for S in (2, 3, 4)] + [(lines, 2, 0, 192, 8, 200)]
todo += [(lines, 2, 3, 256, 16, 48, False, 8), (lines, 3, 2, 192, 32, 48, False, 8), (lines, 2, 2, 256, 16, 48, False, 16)]
todo += [(moved, S, K, 256, 16, 32, on, False) for S, K in ((3, 0), (4, 2)) for on in (True, False)]
todo += [(wave, 2, 0, 256, 16, 1), (wave, 3, 0, 256, 16, 8), (wave, 2, 3, 256, 16, 48), (wave3, 1, 0, 128, 8, 3), (wave3, 2, 0, 128, 8, 1)]
if not card:
    todo = [(f, 0) if 0 else (f, *a[:2], a[2] // q, a[3] // c, *a[4:]) for f, *a in todo]
for f, *a in todo:
    try:
        f(*a)
    except Exception as e:
        print(f"{mode:7} {f.__name__} {a} FAILED {e!r}"[:300], flush=True)
        if "-v" in sys.argv:
            raise
    if card:
        torch.cuda.empty_cache()
