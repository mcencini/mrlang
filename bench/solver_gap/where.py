"""Which kernels whole solves on a card launch, how long they take, and how long the card
waits between them.   python where.py [--small]     (one card, two to three minutes)

First ADMM's iteration by the number of its inner steps, with and without a tolerance and
by places or whole; then for each solve the kernels by time (PyTorch's profiler sees those
of mrlang too) and the share of the time in which none runs. Made inputs only."""
import collections, gc, json, os, sys, tempfile, time
import mrlang as mr, torch

print(mr.__file__)
P = mr.priors
small, dev = "--small" in sys.argv, "cuda" if torch.cuda.is_available() else "cpu"
c, q = torch.complex64, 8 if small else 1

def sync():
    if dev == "cuda": torch.cuda.synchronize()

def timed(f, times=5):
    f(); said = []
    for _ in range(times):
        sync(); t = time.perf_counter(); x = f(); sync(); said.append((time.perf_counter() - t) * 1e3); del x
    return sorted(said)[times // 2]

def rand(*s): return torch.randn(*s, dtype=c, device=dev)

def listed(what, f, top=14):
    from torch.profiler import ProfilerActivity as K, profile
    f(); f(); sync()
    with profile(activities=[K.CPU] + ([K.CUDA] if dev == "cuda" else [])) as p:
        f(); sync()
    with tempfile.TemporaryDirectory() as d:
        p.export_chrome_trace(d + "/t.json"); events = json.load(open(d + "/t.json"))["traceEvents"]
    on = sorted((e["ts"], e["dur"], e["name"]) for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
    if not on:
        print("  %-26s nothing seen on a card" % what); return
    waits, end, long = 0.0, on[0][0], 0
    for t, d, _ in on:
        if t > end: waits += t - end; long += t - end > 20
        end = max(end, t + d)
    said = collections.Counter(e["name"] for e in events if e.get("cat") == "cuda_runtime" and "ync" in e["name"])
    by = collections.defaultdict(lambda: [0, 0.0])
    for _, d, name in on: by[name][0] += 1; by[name][1] += d
    print("  %-26s %7.2f ms from the first kernel to the last, %5.2f ms with none running (%d pauses above 20 us), %d launches; %s" % (
        what, (end - on[0][0]) / 1e3, waits / 1e3, long, len(on), dict(said)))
    for name, (k, d) in sorted(by.items(), key=lambda v: -v[1][1])[:top]:
        print("      %7.3f ms %5d x %s" % (d / 1e3, k, name[:150]))
    sys.stdout.flush()

for name, (T, s) in {"256^3": (1, (256 // q,) * 3), "32 frames of 256^2": (32, (1, 256 // q, 256 // q))}.items():
    torch.manual_seed(0)
    maps = rand(8, *s); maps /= maps.abs().square().sum(0, keepdim=True).sqrt()
    mask = (torch.rand(*((T, 1, s[1], 1) if T > 1 else (1, *s[1:])), device=dev) < 0.3).float()
    def made(): return mr.Sense(maps, mask=mask, **({"image_shape": (T, *s)} if T > 1 else {})).N
    N = made(); b = N(rand(*N.ishape)); sp = (-3, -2, -1) if T == 1 else (-2, -1)
    W, TV, G = P.Wavelet(sp, 0.01), P.TotalVariation(sp, 0.01), P.TotalGeneralizedVariation(sp, 0.01)
    print("\n%s: product %.2f ms" % (name, timed(lambda: N(b), 9)), flush=True)
    print("  conjugate gradients, 4 and 8 steps, lam 0.2: %.2f %.2f ms" % tuple(
        timed(lambda: mr.cg(N, b, lam=0.2, iters=k, tol=0)) for k in (4, 8)))
    for places in ("", "0"):
        os.environ.pop("MRLANG_PLACES", 0)
        if places: os.environ["MRLANG_PLACES"] = places
        M = made()
        for what, prior in dict(wavelets=W, l1=P.L1(0.01), tv=TV).items():
            line = "  admm, %-8s, places %s: ms an iteration with 1, 2, 4 inner steps" % (what, "off " if places else "auto")
            for tol in (0, None):
                f = lambda n, k: mr.admm(M, b, prior, rho=0.2, iters=n, cg_iters=k, **({"cg_tol": 0} if tol == 0 else {}))
                line += "  %s:" % ("tolerance 0" if tol == 0 else "the default's")
                for k in (1, 2, 4):
                    line += " %6.2f" % ((timed(lambda: f(12, k)) - timed(lambda: f(4, k))) / 8)
            print(line, flush=True)
        del M
    os.environ.pop("MRLANG_PLACES", 0)
    g = b.clone().requires_grad_()
    def back(f):
        def run():
            return torch.autograd.grad(f(g).abs().square().sum(), g)
        return run
    fista = lambda b: mr.fista(N, b, W, step=0.9, iters=10)
    listed("fista, wavelets, 10", lambda: fista(b))
    listed("the same with its gradient", back(fista), 20)
    listed("admm, wavelets, 6 x 4", lambda: mr.admm(N, b, W, rho=0.2, iters=6, cg_iters=4))
    listed("admm, tv, 6 x 4", lambda: mr.admm(N, b, TV, rho=0.2, iters=6, cg_iters=4))
    listed("primal-dual, tgv, 10", lambda: mr.pridu(N, b, G, iters=10))
    if T > 1:
        L = P.LocallyLowRank(sp, 0.01, block=4 if small else 8)
        listed("fista, low rank, 10", lambda: mr.fista(N, b, L, step=0.9, iters=10))
    del N, maps, b, g; gc.collect()
