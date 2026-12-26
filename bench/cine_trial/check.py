"""Slices with maps of their own, maps in half precision, and CG on a cine: times, the
peak, and how far from torch.fft and from a processor."""
import runpy, sys, time
real = runpy.run_path; runpy.run_path = lambda *a, **k: None
real("bench/cine_trial/run.py"); runpy.run_path = real
import torch, mrlang as mr
from mrlang import _lattice
G = "cuda"

def timed(run):
    run(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); held = torch.cuda.memory_allocated(); best = 9.0
    for _ in range(8):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(5): run()
        torch.cuda.synchronize(); best = min(best, (time.perf_counter() - t) / 5)
    return 1e3 * best, (torch.cuda.max_memory_allocated() - held) / 2**20

for F, P, C, own, storage in ((96, 384, 8, 1, None), (256, 256, 8, 1, None), (192, 192, 8, 1, None), (20, 384, 8, 0, torch.bfloat16), (64, 320, 8, 1, torch.bfloat16)):
    torch.manual_seed(0)
    maps = torch.randn(C, F if own else 1, P, P, dtype=torch.complex64, device=G)
    mask = (torch.rand(F, P, 1, device=G) < 0.3).float()
    M = mr.Coils(maps, (F, P, P), storage=storage)
    A = mr.Sampling(mask, M.oshape) @ mr.FFT(M.oshape, axes=(2, 3)) @ M
    N, x = A.N, torch.randn(F, P, P, dtype=torch.complex64, device=G)
    y = N(x)
    if storage is not None: maps = torch.view_as_complex(torch.view_as_real(maps).to(storage).float())
    w = torch.fft.ifftshift(mask, 1); z = torch.zeros_like(x)
    for m in maps: z += m.conj() * torch.fft.ifft2(torch.fft.fft2(m * x) * w)
    names = [type(f).__name__ for f in _lattice.stand_in(N, x.device)._factors()]
    ms, mib = timed(lambda: N(x))
    print(f"{F} x {P}^2, {C} coils, own maps {own}, {storage}: {ms:.2f} ms, {mib:.0f} MiB with the answer's {x.numel()*8/2**20:.0f}, off {float((y-z).norm()/z.norm()):.1e}, rule {'_Lines' in names}", flush=True)
    del A, N, M, maps, x, y, z; torch.cuda.empty_cache()

torch.manual_seed(0)
maps = torch.randn(8, 256, 256, dtype=torch.complex64); maps = maps / maps.abs().square().sum(0).sqrt()
mask = (torch.rand(20, 256, 1) < 0.4).float(); x = torch.randn(20, 256, 256, dtype=torch.complex64)
got = {}
for d in ("cpu", G):
    A = mr.Sense(maps.to(d), mask=mask.to(d), basis=(None,)); b = A.H(A(x.to(d))); N = A.N
    solve = lambda N=N, b=b: mr.cg(N, b, lam=0.05, iters=10, tol=0)
    got[d] = solve().cpu()
    if d == G: print("CG, 10 steps, 20 x 256^2: %.2f ms, %.0f MiB" % timed(solve))
print("off the processor's by %.1e" % float((got[G] - got["cpu"]).norm() / got["cpu"].norm()))
