"""All settings of the trial kernel in one process a size: slices with maps of their own,
then 20 frames that share theirs; ms, ps a point and coil, and how far from torch.fft."""
import os, runpy, sys, time
real = runpy.run_path; runpy.run_path = lambda *a, **k: None
real("bench/cine_trial/run.py"); runpy.run_path = real
import torch, mrlang as mr
SIZES = {128: 256, 192: 192, 256: 256, 320: 64, 384: 96, 512: 32}
C = 8

def ways(P):
    yield from ((t, 0, 0) for t in (4, 8, 16))
    held = {128: ((8, 4), (16, 8)), 192: ((8, 6), (16, 12)), 256: ((8, 8), (16, 16)), 320: ((8, 10), (4, 10), (16, 16)),
            384: ((8, 12), (16, 16), (4, 6)), 512: ((8, 16), (4, 8))}[P]
    yield from ((t, n, level) for t, n in held for level in (1, 3))

for P in map(int, sys.argv[1:]):
    for F, own in ((SIZES[P], True), (20, False)):
        torch.manual_seed(0)
        maps = torch.randn(C, F if own else 1, P, P, dtype=torch.complex64, device="cuda")
        mask = (torch.rand(F, P, 1, device="cuda") < 0.3).float()
        x = torch.randn(F, P, P, dtype=torch.complex64, device="cuda")
        w = torch.fft.ifftshift(mask, 1); z = torch.zeros_like(x)
        for m in maps: z += m.conj() * torch.fft.ifft2(torch.fft.fft2(m * x) * w)
        M = mr.Coils(maps, (F, P, P))
        N = (mr.Sampling(mask, M.oshape) @ mr.FFT(M.oshape, axes=(2, 3)) @ M).N
        for t, n, level in ways(P):
            os.environ.update(SERIES_T=str(t), SERIES_ARRAYS="1", SERIES_LEVEL=str(level))
            os.environ.pop("SERIES_HELD", None)
            if n: os.environ["SERIES_HELD"] = str(n)
            what = f"{'own' if own else 'shared'} maps {F} x {P}^2, {t} places, {n} a thread, level {level}:"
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
