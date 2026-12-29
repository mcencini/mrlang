"""Time, peak memory and what stays between forward and backward, of an ADMM solve with
its implicit gradient on a card: python admm_gradient.py N OUT.pt.  Compare the .pt files
of two trees: python admm_gradient.py A.pt B.pt"""
import sys, time, torch
if sys.argv[1].endswith(".pt"):
    a, b = map(torch.load, sys.argv[1:3])
    for k in a: print(k, "gradients differ by %.1e" % float((a[k] - b[k]).norm() / b[k].norm()))
    sys.exit()
import mrlang as mr
P, n, D = mr.priors, int(sys.argv[1]), "cuda"
im = n**3 * 8; g = torch.Generator(D).manual_seed(0); c = torch.cuda
maps = torch.randn(8, n, n, n, dtype=torch.complex64, generator=g, device=D) / 2.8
mask = (torch.rand(n, n, 1, generator=g, device=D) < .4).float()
x = torch.randn(n, n, n, dtype=torch.complex64, generator=g, device=D).cumsum(0).cumsum(1).cumsum(2) / n**1.5
A = mr.Sense(maps, mask=mask); b = A.N(x).requires_grad_(); kept = {}
del x
print(mr.__file__)
for name, prior in (("tv", P.TotalVariation((-3, -2, -1), .02)), ("tgv", P.TotalGeneralizedVariation((-3, -2, -1), .02))):
    best = [9e9, 9e9]
    for i in range(6):
        b.grad = None; c.synchronize(); c.reset_peak_memory_stats(); base = c.memory_allocated(); t = time.time()
        y = mr.admm(A.N, b, prior, rho=.5, iters=10, cg_iters=4); c.synchronize()
        f, pf, held = time.time() - t, c.max_memory_allocated() - base, c.memory_allocated() - base
        loss = y.abs().square().sum(); c.synchronize(); c.reset_peak_memory_stats(); t = time.time()
        loss.backward(); c.synchronize(); best = [min(best[0], f), min(best[1], time.time() - t)]
        pb = c.max_memory_allocated() - base; del y, loss
    print(f"{name} {n}: forward {best[0]*1e3:.0f} ms, peak {pf/im:.1f} images; held {held/im:.1f}; backward {best[1]*1e3:.0f} ms, peak {pb/im:.1f} images", flush=True)
    kept[name] = b.grad.cpu()
torch.save(kept, sys.argv[2])
