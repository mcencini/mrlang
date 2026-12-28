"""The rule for places on a card against both ways by hand, on sizes it was not made from.
python rule.py [--small]   (one card, a few minutes; prints ms an iteration and MiB)"""
import gc, os, sys, time
import mrlang as mr, torch
print(mr.__file__)
P = mr.priors
CASES = [((160, 224, 224), 4), ((240, 256, 320), 12), ((64, 256, 256), 24), ((320, 320, 320), 6), ((128, 128, 128), 8), ((192, 192, 192), 8), ((256, 256, 256), 8)]
if "--small" in sys.argv: CASES = [((24, 32, 32), 4)]
dev = "cuda" if torch.cuda.is_available() else "cpu"
def sync():
    if dev == "cuda": torch.cuda.synchronize()
for shape, coils in CASES:
    for line in ("readout first", "readout last"):
        g = torch.Generator().manual_seed(7)
        m = torch.rand((1, *shape[1:]) if line == "readout first" else (*shape[:2], 1), generator=g) < 0.4
        maps = torch.randn(coils, *shape, dtype=torch.complex64, device=dev)
        maps /= maps.abs().square().sum(0, keepdim=True).sqrt()
        A = mr.Sense(maps, mask=m.float().to(dev)); y = A(torch.randn(*shape, dtype=torch.complex64, device=dev)); b = A.H(y)
        loss = mr.Misfit(A, y); N, x0 = A.N, torch.zeros_like(b)
        plane = (-2, -1) if line == "readout first" else (-3, -2)
        W = P.Wavelet(plane, 0.01, randshift=False)
        solve = {"cg": lambda n: mr.cg(N, b, lam=0.1, iters=n), "fista": lambda n: mr.fista(N, b, W, step=0.9, iters=n),
                 "lbfgs": lambda n: mr.lbfgs(loss, x0, iters=n, ftol=-1.0, gtol=0.0)}
        for name, f in solve.items():
            said, ref = [], None
            for way in (None, "0", "1"):
                os.environ.pop("MRLANG_PLACES", None)
                if way: os.environ["MRLANG_PLACES"] = way
                n = 20; f(n); sync(); ts = []
                for _ in range(3):
                    gc.collect()
                    if dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
                    t = time.perf_counter(); x = f(n); sync(); ts.append(time.perf_counter() - t)
                x = x[0] if isinstance(x, tuple) else x
                ref = x if ref is None else ref
                mib = (torch.cuda.max_memory_allocated() - before) / 2**20 if dev == "cuda" else 0
                said.append("%s %.2f ms %.0f MiB (%.0e)" % ({None: "rule", "0": "whole", "1": "places"}[way], sorted(ts)[1] / n * 1e3, mib, float((x - ref).norm() / ref.norm())))
            print(shape, coils, line, name, "|", " | ".join(said), flush=True)
        del maps, A, y, b, loss, N, solve, f, x, ref; gc.collect()
