# ruff: noqa: B023, E402, E501, F821, UP038
"""The examples of the language tour, runnable as they stand (CPU)."""

import math

import mrlang as mr
import torch

torch.manual_seed(0)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def phantom(n):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij"
    )
    img = (x**2 + (y / 1.3) ** 2 < 0.6).float() + 0.6 * (
        (x - 0.2) ** 2 + y**2 < 0.05
    ).float()
    return img.to(torch.complex64)


def coil_maps(nc, n):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij"
    )
    ang = torch.arange(nc) * 2 * math.pi / nc
    m = torch.stack(
        [
            torch.exp(-((x - torch.cos(a)) ** 2 + (y - torch.sin(a)) ** 2))
            * torch.exp(1j * a)
            for a in ang
        ]
    )
    return (m / m.abs().pow(2).sum(0).sqrt()).to(torch.complex64)


n, nc = 128, 8
truth, maps = phantom(n), coil_maps(nc, n)

print("=== 1. Cartesian SENSE ===")
mask = (torch.rand(n, n) < 0.3).float()
mask[n // 2 - 8 : n // 2 + 8] = 1.0
C = mr.Multiply(maps, ishape=(n, n))  # image -> coil images
F = mr.FFT((nc, n, n), axes=(-2, -1), centered=True)
P = mr.Multiply(mask, ishape=(nc, n, n))  # sampling mask
A = P @ F @ C
y = A(truth)
x = mr.cg(A.N, A.H(y), lam=1e-3, iters=30)
print(A)
print(A.N.plan())
print(f"error after 30 CG iterations: {rel(x, truth):.3f}")

print("=== 2. Radial NUFFT with a wavelet prior ===")
spokes, readout = 48, 2 * n
angles = torch.arange(spokes) * math.pi * (math.sqrt(5) - 1) / 2
r = torch.linspace(-n / 2, n / 2, readout)
traj = torch.stack(
    [r[None] * torch.cos(angles[:, None]), r[None] * torch.sin(angles[:, None])], -1
)
N = mr.NUFFT(traj, (nc, n, n))  # FINUFFT here, cuFINUFFT on an NVIDIA card
E = N @ C
y = E(truth)
W = mr.Wavelet((n, n), levels=3, wavelet="db4")
print(E.plan())
print(E.N.plan())
lam = 2e-3
x_ls = mr.cg(E.N, E.H(y), iters=30)
# Synthesis form: the unknowns are wavelet coefficients c, with x = W.H(c).
B = E @ W.H
normal = W @ E.N @ W.H
print(normal.plan())
c = mr.fista(normal, B.H(y), lambda v, step: mr.soft_threshold(v, lam * step), iters=60)
x_l1 = W.H(c)
print(
    f"{spokes} spokes: error with CG {rel(x_ls, truth):.3f}, with the wavelet prior {rel(x_l1, truth):.3f}"
)
G = mr.Grad((n, n), axes=(0, 1))
x_tv = mr.admm(
    E.N,
    E.H(y),
    G,
    lambda v, step: mr.soft_threshold(v, 2e-3 * step),
    rho=0.05,
    iters=40,
)
print(f"total variation by ADMM: error {rel(x_tv, truth):.3f}")

print("=== 3. Temporal basis ===")
T, K, m = 60, 4, 64
maps_s = coil_maps(nc, m)
t = torch.linspace(0, 1, T)
curves = torch.stack(
    [torch.exp(-t / tau) for tau in torch.linspace(0.05, 1.0, 40)], 1
)  # (T, 40)
basis = torch.linalg.svd(curves, full_matrices=False)[0][:, :K].to(
    torch.complex64
)  # (T, K)
coeffs = torch.randn(K, m, m, dtype=torch.complex64) * phantom(m).abs()
Cs = mr.Multiply(maps_s[:, None], ishape=(K, m, m))  # (coils, K, y, x)
Fs = mr.FFT(Cs.oshape, axes=(2, 3), centered=True)
Bt = mr.Mix(basis, Cs.oshape, axis=1)  # coefficients -> frames
Ms = mr.Multiply((torch.rand(T, m, m) < 0.15).float(), ishape=Bt.oshape)
S = Ms @ Bt @ Fs @ Cs
ys = S(coeffs)
print(S)
print(S.N.plan())
xs = mr.cg(S.N, S.H(ys), iters=40)
print(f"{T} frames at 15% sampling, {K} coefficients: error {rel(xs, coeffs):.3f}")

print("=== 4. Signal model fit ===")
from blochsim import ModelOperator
from blochsim.models import MultiEchoModel

te = torch.tensor([10.0, 30.0, 50.0, 80.0, 120.0])
shape = (32, 32)
op = ModelOperator(
    MultiEchoModel(TE=te), "T2", bounds={"T2": (10.0, 300.0)}, execution="cpu"
)
x_true = op.initial(shape, T2=80.0)
x_true[..., 0] += 0.3 * torch.randn(shape).to(
    x_true.dtype
)  # in the model's own bounded units
M = mr.SignalModel(op)  # parameter maps -> echo images
maps_m = coil_maps(4, 32)
full = (4, len(te), *shape)
Em = (
    mr.Multiply((torch.rand(len(te), *shape) < 0.7).float(), ishape=full)
    @ mr.FFT(full, axes=(2, 3), centered=True)
    @ mr.Multiply(maps_m[:, None], ishape=(len(te), *shape))
)
ym = Em(M(x_true))
fit = mr.gauss_newton(M, Em, ym, op.initial(shape, T2=80.0), iters=12, cg_iters=15)
print(
    f"BlochSim multi-echo model, {x_true.shape[-1]} parameters per voxel: start {rel(M(op.initial(shape, T2=80.0)), M(x_true)):.3f}, after the fit {rel(M(fit), M(x_true)):.1e} (relative error of the echo images)"
)


def decay(p):  # the same model written in PyTorch: (..., [T2, re, im]) -> (..., echoes)
    amp = torch.complex(p[..., 1], p[..., 2])
    return amp[..., None] * torch.exp(-te / p[..., :1])


p_true = torch.stack(
    [80 + 20 * torch.randn(shape), torch.ones(shape), torch.zeros(shape)], -1
)
Mt = mr.SignalModel(decay)
p0 = torch.stack([torch.full(shape, 80.0), torch.ones(shape), torch.zeros(shape)], -1)
fit_t = mr.gauss_newton(Mt, Em, Em(Mt(p_true)), p0, iters=12, cg_iters=15)
print(
    f"the same fit with a model written in PyTorch: T2 error {float((fit_t[..., 0] - p_true[..., 0]).abs().mean()):.2f} ms"
)

print("=== 5. A user operator written in PyTorch ===")
phase = torch.exp(1j * 2 * math.pi * torch.rand(n, n))


def my_forward(v):  # any PyTorch code
    return torch.roll(v * phase, shifts=3, dims=-1)


U = mr.TorchOp(my_forward, (n, n), (n, n), name="MyPhaseRoll")  # adjoint by autograd
Au = P @ F @ C @ U
print(Au.plan())
u, v = torch.randn(n, n, dtype=torch.complex64), torch.randn(
    nc, n, n, dtype=torch.complex64
)
print(
    f"adjoint test: {abs(torch.vdot(Au(u).flatten(), v.flatten()) - torch.vdot(u.flatten(), Au.H(v).flatten())) / (u.norm() * v.norm()):.1e}"
)
xin = torch.randn(n, n, dtype=torch.complex64, requires_grad=True)
Au(xin).abs().sum().backward()
print(
    f"gradient through the whole chain: {tuple(xin.grad.shape)}, finite {bool(torch.isfinite(xin.grad).all())}"
)

print("=== plan of a composition that is not in the catalog ===")
odd = (
    mr.Multiply(mask)
    @ mr.FFT((n, n), axes=(0, 1), centered=True)
    @ mr.Multiply(phase)
    @ mr.FFT((n, n), axes=(0, 1), centered=True).H
    @ mr.Multiply(mask)
)
print(odd.plan())
