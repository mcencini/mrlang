"""Where whole solves on a card spend their time beside the products they need.
python gap.py [--small]    (one card, about five minutes; made inputs only)

For each case: ms and MiB of the product alone, then for each solver and prior ms an
iteration, the same in products, how many products it needs, MiB of peak above what was
there before in images, and the same of the gradient of a whole solve by the right-hand side."""
import gc, sys, time
import mrlang as mr, torch

print(mr.__file__)
P = mr.priors
small, dev = "--small" in sys.argv, "cuda" if torch.cuda.is_available() else "cpu"
c = torch.complex64

def sync():
    if dev == "cuda": torch.cuda.synchronize()

def timed(f, times=3):
    """ms and MiB of the peak above what was there"""
    f(); said, most = [], 0
    for _ in range(times):
        gc.collect(); sync(); before = 0
        if dev == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
        t = time.perf_counter(); x = f(); sync(); said.append((time.perf_counter() - t) * 1e3); del x
        if dev == "cuda": most = max(most, (torch.cuda.max_memory_allocated() - before) / 2**20)
    return sorted(said)[times // 2], most

def rand(*s): return torch.randn(*s, dtype=c, device=dev)

q = 8 if small else 1
CASES = {"volume, pattern across the readout, 256^3, 8 coils": (1, 1, (256 // q,) * 3, "readout"),
         "volume, pattern along all axes, 192^3, 8 coils": (1, 1, (192 // q,) * 3, "all"),
         "four coefficients of 100 times, 192^3, 8 coils": (4, 100, (192 // q,) * 3, "readout"),
         "32 frames of 256^2, 8 coils": (1, 32, (1, 256 // q, 256 // q), "frames")}
for name, (K, T, s, kind) in CASES.items():
    torch.manual_seed(0)
    maps = rand(8, *s); maps /= maps.abs().square().sum(0, keepdim=True).sqrt()
    times = (T,) if T > 1 else ()
    m = {"readout": (*times, 1, *s[1:]), "all": (*times, *s), "frames": (*times, 1, s[1], 1)}[kind]
    mask = (torch.rand(*m, device=dev) < 0.3).float()
    if K > 1:
        basis = torch.linalg.qr(torch.randn(T, K, dtype=c))[0].mH.to(dev)
        A = mr.Sense(maps, mask=mask, basis=basis)
    else:
        A = mr.Sense(maps, mask=mask, **({"image_shape": (T, *s)} if T > 1 else {}))
    N = A.N; b = N(rand(*N.ishape)); im = b.numel() * 8 / 2**20
    ms, mib = timed(lambda: N(b), 7)
    print("\n%s: image %.0f MiB, product %.2f ms, %.1f images" % (name, im, ms, mib / im), flush=True)
    sp = (-3, -2, -1) if s[0] > 1 else (-2, -1)
    TV, W, G = P.TotalVariation(sp, 0.01), P.Wavelet(sp, 0.01), P.TotalGeneralizedVariation(sp, 0.01)
    solve = {
        "cg": (1, lambda b, n: mr.cg(N, b, lam=0.1, iters=n)),
        "fista, l1": (1, lambda b, n: mr.fista(N, b, P.L1(0.01), step=0.9, iters=n)),
        "fista, wavelets": (1, lambda b, n: mr.fista(N, b, W, step=0.9, iters=n)),
        "admm, wavelets, 4 cg": (4, lambda b, n: mr.admm(N, b, W, rho=0.2, iters=n, cg_iters=4)),
        "admm, tv, 4 cg": (4, lambda b, n: mr.admm(N, b, TV, rho=0.2, iters=n, cg_iters=4)),
        "primal-dual, tv": (1, lambda b, n: mr.pridu(N, b, TV, iters=n)),
        "primal-dual, tgv": (1, lambda b, n: mr.pridu(N, b, G, iters=n))}
    if K > 1 or T > 1:
        L = P.LocallyLowRank(sp, 0.01, block=8 if not small else 4)
        solve["fista, low rank"] = (1, lambda b, n: mr.fista(N, b, L, step=0.9, iters=n))
    for what, (need, f) in solve.items():
        n = 4 if need > 1 else 10
        try:
            t1, _ = timed(lambda: f(b, n)); t3, most = timed(lambda: f(b, 3 * n))
            each = (t3 - t1) / (2 * n)
            line = "  %-22s %7.2f ms an iteration = %5.2f products, needs %d; start %6.1f ms; %5.1f images" % (what, each, each / ms, need, t1 - n * each, most / im)
            g = b.clone().requires_grad_()
            def both():
                x = f(g, n); return torch.autograd.grad(x.abs().square().sum(), g)
            tg, most = timed(both)
            line += " | with its gradient %5.2f times the solve, %5.1f images" % (tg / t1, most / im)
        except Exception as e:
            line = "  %-22s %s: %s" % (what, type(e).__name__, str(e)[:150])
        print(line, flush=True)
    del N, A, maps, b, solve, f; gc.collect()
