"""ADMM with total variation, ms an iteration and MiB of peak.  python whole.py OUT.pt [OTHER.pt]
With OTHER.pt, the largest difference of the images from those.  One card, made inputs."""
import sys, time, torch, mrlang as mr
print(mr.__file__); c = torch.complex64; dev = "cuda"; out = {}
other = torch.load(sys.argv[2]) if len(sys.argv) > 2 else {}
for s, axes in (((256,)*3, 3), ((192,)*3, 3), ((96,)*3, 3), ((160, 130, 100), 3), ((32, 256, 256), 2), ((1, 256, 256), 2)):
    torch.manual_seed(0); r = lambda *q: torch.randn(*q, dtype=c, device=dev)
    maps = r(8, *s); maps /= maps.abs().square().sum(0, keepdim=True).sqrt()
    N = mr.Sense(maps, mask=(torch.rand(1, *s[1:], device=dev) < .3).float()).N; b = N(r(*s))
    prior = mr.priors.TotalVariation((-3, -2, -1)[3 - axes:], .01)
    for inner in (1, 2, 4):
        f = lambda n: mr.admm(N, b, prior, rho=.2, iters=n, cg_iters=inner, cg_tol=0)
        f(2); f(12); ms = {2: [], 22: []}
        for _ in range(5):
            for n in ms:
                torch.cuda.synchronize(); t = time.perf_counter(); f(n); torch.cuda.synchronize(); ms[n].append((time.perf_counter() - t) * 1e3)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
        x = f(8); peak = (torch.cuda.max_memory_allocated() - before) / 2**20
        out[s, inner] = x.cpu(); each = (sorted(ms[22])[2] - sorted(ms[2])[2]) / 20
        off = "" if (s, inner) not in other else "  off %.1e" % float((out[s, inner] - other[s, inner]).norm() / other[s, inner].norm())
        print(s, "inner steps", inner, "%.3f ms an iteration, %.0f MiB%s" % (each, peak, off), flush=True)
torch.save(out, sys.argv[1])
