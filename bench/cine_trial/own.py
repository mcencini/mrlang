"""The final kernel: slices with maps of their own,
then 20 frames that share theirs; ms, ps a point and coil, and how far from torch.fft."""
import os, runpy, sys, time
real = runpy.run_path; runpy.run_path = lambda *a, **k: None
real("bench/cine_trial/run.py"); runpy.run_path = real
import torch, mrlang as mr
C = 8

for P in map(int, sys.argv[1:]):
    for F, own in (({96: 256, 160: 256, 640: 16, 1024: 8}.get(P, 2**24 // (P * P * 2)), True), (20, False)):
        torch.manual_seed(0)
        maps = torch.randn(C, F if own else 1, P, P, dtype=torch.complex64, device="cuda")
        mask = (torch.rand(F, P, 1, device="cuda") < 0.3).float()
        x = torch.randn(F, P, P, dtype=torch.complex64, device="cuda")
        w = torch.fft.ifftshift(mask, 1); z = torch.zeros_like(x)
        for m in maps: z += m.conj() * torch.fft.ifft2(torch.fft.fft2(m * x) * w)
        M = mr.Coils(maps, (F, P, P))
        N = (mr.Sampling(mask, M.oshape) @ mr.FFT(M.oshape, axes=(2, 3)) @ M).N
        for _ in (0,):
            what = f"{'own' if own else 'shared'} maps {F} x {P}^2:"
            try:
                y = N(x)
            except RuntimeError as e:
                print(what, str(e)[:60], flush=True); continue
            off, best = float((y - z).norm() / z.norm()), 9.0
            for _ in range(8):
                torch.cuda.synchronize(); s = time.perf_counter()
                for _ in range(4): N(x)
                torch.cuda.synchronize(); best = min(best, (time.perf_counter() - s) / 4)
            print(what, f"{1e3 * best:.2f} ms, {1e12 * best / (F * P * P * C):.0f} ps, off {off:.1e}", flush=True)
        del M, N, maps, x, y, z; torch.cuda.empty_cache()
