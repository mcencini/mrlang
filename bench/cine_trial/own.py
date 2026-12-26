"""Slices with maps of their own (slices, side; 8 coils): ms, and how far from torch.fft."""
import runpy, sys, time
real = runpy.run_path; runpy.run_path = lambda *a, **k: None
real("bench/cine_trial/run.py"); runpy.run_path = real
import torch, mrlang as mr
F, P, C = int(sys.argv[-2]), int(sys.argv[-1]), 8
sys.argv = sys.argv[:1]
torch.manual_seed(0)
maps = torch.randn(C, F, P, P, dtype=torch.complex64, device="cuda")
mask = (torch.rand(F, P, 1, device="cuda") < 0.3).float()
M = mr.Coils(maps, (F, P, P))
N = (mr.Sampling(mask, M.oshape) @ mr.FFT(M.oshape, axes=(2, 3)) @ M).N
x = torch.randn(F, P, P, dtype=torch.complex64, device="cuda")
y = N(x); w = torch.fft.ifftshift(mask, 1); z = torch.zeros_like(x)
for m in maps: z += m.conj() * torch.fft.ifft2(torch.fft.fft2(m * x) * w)
off = float((y - z).norm() / z.norm()); del y, z; best = 9.0
for _ in range(8):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5): N(x)
    torch.cuda.synchronize(); best = min(best, (time.perf_counter() - t) / 5)
print(f"own maps {F} x {P}^2: {1e3 * best:.2f} ms, {1e12 * best / (F * P * P * C):.0f} ps, off {off:.1e}")
