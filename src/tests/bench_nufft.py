import time, torch, mrlang as mr
torch.manual_seed(0)
nc, n = 8, 256
m = 400 * 512
traj = (torch.rand(m, 2) - 0.5) * n
maps = torch.randn(nc, n, n, dtype=torch.complex64)
x = torch.randn(n, n, dtype=torch.complex64)
A = mr.NUFFT(traj, (nc, n, n)); C = mr.Multiply(maps, ishape=(n, n)); E = A @ C
def t(f, reps=5):
    f(); s = time.perf_counter()
    for _ in range(reps): f()
    return (time.perf_counter() - s) / reps * 1e3
y = E(x)
s = time.perf_counter(); N = E.H @ E; N(x); setup = (time.perf_counter() - s) * 1e3
G = A.H @ A  # toeplitz, no maps
E2 = mr.NUFFT(traj, (nc, n, n), toeplitz=False) @ C; N2 = E2.H @ E2
print(f"{mr.cpu_level()}, {torch.get_num_threads()} threads, 8 coils 256x256, {m} samples")
print(f"forward {t(lambda: E(x)):.1f} ms  adjoint {t(lambda: E.H(y)):.1f} ms  normal by gridding {t(lambda: N2(x)):.1f} ms  normal Toeplitz {t(lambda: N(x)):.1f} ms (setup once {setup:.0f} ms)")
a, b = N(x), N2(x); print("Toeplitz against gridding, relative difference", float((a - b).norm() / b.norm()))
