"""Which kernels the gradients of primal-dual and FISTA solves launch on a card, and how long
the card waits between them.   python where_back.py [--small]     (one card, about a minute)
For each prior: the solve, then the solve with its gradient. Made inputs only."""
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
    N = mr.Sense(maps, mask=mask, **({"image_shape": (T, *s)} if T > 1 else {})).N
    b = N(rand(*N.ishape)); sp = (-3, -2, -1) if T == 1 else (-2, -1); g = b.clone().requires_grad_()
    print("\n%s: product %.2f ms" % (name, timed(lambda: N(b), 9)), flush=True)
    def back(f):
        return lambda: torch.autograd.grad(f(g).abs().square().sum(), g)
    for what, prior in dict(tv=P.TotalVariation(sp, 0.01), tgv=P.TotalGeneralizedVariation(sp, 0.01)).items():
        f = lambda b, n=10: mr.pridu(N, b, prior, iters=n)
        t = [timed(lambda: f(b, n), 3) for n in (10, 30)] + [timed(back(lambda b: f(b, n)), 3) for n in (10, 30)]
        print("  primal-dual, %s: %.2f ms an iteration, %.2f with its gradient; 10 iterations %.2f and %.2f ms" % (
            what, (t[1] - t[0]) / 20, (t[3] - t[2]) / 20, t[0], t[2]), flush=True)
        listed("primal-dual, %s, 10" % what, lambda: f(b))
        listed("the same with its gradient", back(f), 24)
    f = lambda b: mr.fista(N, b, P.L1(0.01), step=0.9, iters=10)
    listed("fista, l1, 10", lambda: f(b))
    listed("the same with its gradient", back(f), 24)
    del N, maps, b, g; gc.collect()
