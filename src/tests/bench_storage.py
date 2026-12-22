"""Coil maps and mask stored as bfloat16 against single precision: time,
weight memory and image difference.  python tests/bench_storage.py [cpu|cuda]"""
import sys, time, torch, mrlang as mr
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(0)
def t(f, reps=20):
    f(); s = time.perf_counter()
    for _ in range(reps): f()
    if dev == 'cuda': torch.cuda.synchronize()
    return (time.perf_counter() - s) / reps * 1e3
for nc, n in ((8, 256), (32, 320)):
    # smooth maps like real coil sensitivities
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
    ang = torch.arange(nc) * 2 * torch.pi / nc
    maps = torch.stack([torch.exp(-((xx - torch.cos(a))**2 + (yy - torch.sin(a))**2)) * torch.exp(1j * (xx * torch.cos(a) + yy * torch.sin(a))) for a in ang]).to(torch.complex64)
    maps = (maps / maps.abs().pow(2).sum(0).sqrt()).to(dev)
    mask = (torch.rand(n, n) < 0.3).float().to(dev)
    x = torch.randn(n, n, dtype=torch.complex64, device=dev)
    def model(storage):
        C = mr.Multiply(maps, ishape=(n, n), storage=storage)
        F = mr.FFT(maps.shape, axes=(1, 2), centered=True)
        M = mr.Multiply(mask.to(storage) if storage else mask, ishape=maps.shape)
        return (M @ F @ C)
    A, B = model(None), model(torch.bfloat16)
    print(B.N.plan(dev).splitlines()[0])
    a, b = A.N(x), B.N(x)
    wa = sum(w.numel() * w.element_size() for w in (A.factors[2].weights, A.factors[0].weights)) / 2**20
    wb = sum(w.numel() * w.element_size() for w in (B.factors[2].weights, B.factors[0].weights)) / 2**20
    print(f"{nc}x{n}x{n}: single {t(lambda: A.N(x)):.2f} ms, weights {wa:.1f} MiB | bfloat16 {t(lambda: B.N(x)):.2f} ms, weights {wb:.1f} MiB | relative difference of A^H A x {float((a-b).norm()/a.norm()):.2e}")
    y = A(x)
    ra = mr.cg(A.N, A.H(y), lam=1e-3, iters=30); rb = mr.cg(B.N, B.H(y), lam=1e-3, iters=30)
    print(f"   reconstruction (30 CG iterations) difference {float((ra-rb).norm()/ra.norm()):.2e}")
