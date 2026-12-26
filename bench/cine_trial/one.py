"""A volume undersampled along one phase encode only.  With MRLANG_LINES_LIBRARY: the new
way (S.so); without: today's.  python bench/cine_trial/one.py"""
import os, time
import torch, mrlang as mr
from mrlang import _layout as L, _places as P, _runtime

DEV = os.environ.get("TRIAL_DEV", "cuda")
card = DEV == "cuda"
new = bool(os.environ.get("TRIAL_NEW"))
if not new:
    L.one_axis = lambda *a: None
    L.places = lambda n, d: None
    _runtime.series_fits = lambda length, rank, volume=False: volume  # older library
took = []
first = P.Places.__init__


def init(self, flat, *a, **k):
    first(self, flat, *a, **k)
    took.append((flat.order, getattr(flat, "straight", None), self.size))


P.Places.__init__ = init


def wait():
    if card:
        torch.cuda.synchronize()


def timed(run, turns=4):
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


def case(Z, Y, X, C, which, R=0, how="maps"):
    torch.manual_seed(0)
    g = dict(dtype=torch.complex64, device=DEV)
    sh = (1, Y, 1) if which == "y" else (Z, 1, 1)
    shape, more = (Z, Y, X), {}
    if R:
        more["basis"] = torch.linalg.qr(torch.randn(32, R, device=DEV))[0].T.contiguous()
        m, shape = (torch.rand(32, *sh, device=DEV) < 0.4).float(), (R, Z, Y, X)
    else:
        m = (torch.rand(sh, device=DEV) < 0.4).float()
    if how == "kernels":
        maps = torch.randn(C, 12, 12, 12, **g); more.update(kernels=True, image_shape=shape)
    else:
        maps = torch.randn(C, Z, Y, X, **g)
        if how == "bf16":
            more["storage"] = torch.bfloat16
    N = mr.Sense(maps, mask=m, **more).N
    x = torch.randn(shape, **g)
    print(f"{Z}x{Y}x{X} c{C} r{R} {how} along {which}, {'new' if new else 'today'}", flush=True)
    b = N(x)
    if not R and how == "maps":
        want, order = torch.zeros_like(x), torch.fft.ifftshift(m)
        for c in maps:
            want += c.conj() * torch.fft.ifftn(torch.fft.fftn(c * x) * order)
        print(f"   off {float((b - want).norm() / want.norm()):.1e}", end="")
        del want, order
    print(f"   N {timed(lambda: N(x)):.2f} ms {peak(lambda: N(x)):.0f} MiB", flush=True)
    for places in ("", "0", "8", "32"):
        os.environ["MRLANG_PLACES"] = places
        took.clear()
        solve = lambda: mr.cg(N, b, iters=10, lam=0.1)
        try:
            y = solve(); r = b - N(y) - 0.1 * y
            res = float(r.norm() / b.norm()); del y, r
            t = timed(solve, 3); took_ = took[-1:] ; mem = peak(solve)
            print(f"   cg places={places or 'rule':4} {t:8.2f} ms {mem:6.0f} MiB residual {res:.2e} {took_}", flush=True)
        except Exception as e:
            print("   cg places=", places, "FAILED", repr(e)[:150], flush=True)
    os.environ["MRLANG_PLACES"] = ""


todo = [(192, 240, 256, 32, "y"), (256, 256, 256, 8, "y"), (192, 192, 192, 8, "y", 4), (192, 192, 192, 8, "z", 4),
        (192, 192, 192, 8, "y", 4, "bf16"), (192, 192, 192, 8, "y", 4, "kernels"), (192, 192, 192, 8, "z", 2),
        (192, 192, 192, 8, "y", 6), (256, 256, 256, 12, "y", 4)]
if not card:
    os.environ["MRLANG_COLUMNS"] = "1"
    todo = [(a // 8, b // 8, c // 8, d // 4, *e) for a, b, c, d, *e in todo]
for one in todo:
    try:
        case(*one)
    except Exception as e:
        print("   FAILED", repr(e)[:200], flush=True)
    if card:
        torch.cuda.empty_cache()
