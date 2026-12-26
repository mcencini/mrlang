# ruff: noqa: B023, E402, E501, F821, UP038
"""The examples of the language tour, runnable as they stand (CPU)."""

import math

import mrlang as mr
import torch

torch.manual_seed(0)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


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
A = mr.Sense(maps, mask=mask)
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
E = mr.Sense(maps, traj=traj)  # FINUFFT here, cuFINUFFT on an NVIDIA card
y = E(truth)
print(E.plan())
print(E.N.plan())
b = E.H(y)
wavelet = mr.priors.Wavelet((-2, -1), 2e-3, family="db4")
tv = mr.priors.TotalVariation((-2, -1), 2e-3)
x_ls = mr.cg(E.N, b, iters=30)
x_l1 = mr.fista(E.N, b, wavelet, iters=60)
x_tv = mr.admm(E.N, b, tv, rho=0.05, iters=40)
x_both = mr.admm(E.N, b, [tv, wavelet], rho=0.05, iters=40)
for name, x in dict(CG=x_ls, wavelet=x_l1, TV=x_tv, both=x_both).items():
    print(f"{spokes} spokes, {name}: error {rel(x, truth):.3f}")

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
frames_mask = torch.rand(T, m, m) < 0.15
S = mr.Sense(maps_s, mask=frames_mask, basis=basis.T)  # (coefficients, frames)
ys = S(coeffs)
print(S)
print(S.N.plan())
xs = mr.cg(S.N, S.H(ys), iters=40)
print(f"{T} frames at 15% sampling, {K} coefficients: error {rel(xs, coeffs):.3f}")
frame_angle = torch.arange(T * 4) * math.pi * (math.sqrt(5) - 1) / 2
r = torch.linspace(-m / 2, m / 2, 2 * m)
kx, ky = (r * f(frame_angle)[:, None] for f in (torch.cos, torch.sin))
traj_t = torch.stack([kx, ky], -1).reshape(T, 4, 2 * m, 2)  # four spokes a frame
R = mr.Sense(maps_s, traj=traj_t, basis=basis.T)
print(R.N.plan())
# Spokes do not reach the corners of k-space, so this one is a smooth object.
object_t = torch.tensor([1.0, 0.5, -0.3, 0.2])[:, None, None] * phantom(m)
xr = mr.cg(R.N, R.H(R(object_t)), iters=40)
print(f"{T} frames of 4 spokes each: error {rel(xr, object_t):.3f}")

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
echo_mask = torch.rand(len(te), *shape) < 0.7
Em = mr.Sense(maps_m, (len(te), *shape), mask=echo_mask)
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
Au = A @ U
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

print("=== 6. Sums and stacks ===")
G = mr.Gradient((n, n), axes=(0, 1))
H = A.N + 0.05 * G.N + 1e-3 * mr.Identity((n, n))
print(H.plan())
x = mr.cg(H, A.H(A(truth)), iters=30)
print(f"smooth SENSE: error {rel(x, truth):.3f}")
other = mr.Sense(maps, mask=torch.rand(n, n) < 0.3)  # a second acquisition
both = mr.stack([A, 0.5 * other])
print(both)
print(both.N.plan())
print("fully sampled:", mr.Sense(maps).N)

print("=== 7. Gradients through a solver, and unrolled steps ===")
b = A.H(A(truth) + 0.05 * torch.randn(nc, n, n, dtype=torch.complex64))


def loss_of(lam):
    tv = mr.priors.TotalVariation((-2, -1), lam)
    x = mr.admm(A.N, b, tv, rho=0.2, iters=100)
    return (x - truth).abs().pow(2).sum()


lam = torch.tensor(1e-2, requires_grad=True)
loss_of(lam).backward()  # one more solve, not a tape of 100 iterations
print(f"d loss / d TV weight: {lam.grad.item():.0f}")
print(f"by finite differences: {(loss_of(1.05e-2) - loss_of(0.95e-2)) / 1e-3:.0f}")

weight = torch.nn.Parameter(torch.tensor(1e-3))
step = mr.FISTABlock(mr.priors.Wavelet((-2, -1), weight, family="db4"), step=0.9)
step.step.requires_grad_()  # learn the step size too
opt = torch.optim.Adam(step.parameters(), lr=5e-3)
for epoch in range(20):
    state = step.start(A.N, b)
    for _ in range(8):  # eight unrolled iterations
        state = step(state, A.N)
    x = step.output(state)
    loss = (x - truth).abs().pow(2).mean()
    if epoch == 0:
        print(f"before training: error {rel(x, truth):.3f}")
    opt.zero_grad()
    loss.backward()
    opt.step()
print(
    f"after 20 updates: error {rel(x, truth):.3f}, "
    f"weight {weight.item():.3f}, step {step.step.item():.2f}"
)

print("=== 8. Any PyTorch network as a denoiser, and an unrolled network ===")
net = mr.nets.UNet(2, widths=(16, 32), spatial=2)  # real and imaginary part
D = mr.Denoiser(net, patch=64, spatial=2)
print(D.plan(truth))
x = mr.admm(A.N, b, mr.priors.ImplicitPrior(D), rho=0.2, iters=3)
print(
    f"plug and play with an untrained network: finite {bool(torch.isfinite(x).all())}"
)

model = mr.Unrolled(mr.ISTBlock(mr.priors.ImplicitPrior(D), step=0.9), iterations=4)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
print(f"before training: error {rel(model(A.N, b).detach(), truth):.3f}")
for _ in range(30):
    loss = (model(A.N, b) - truth).abs().pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"after 30 updates: error {rel(model(A.N, b).detach(), truth):.3f}")

print("=== 9. A preconditioner ===")
spiral = torch.linspace(0, 1, 2048)
turn = 2 * math.pi * (8 * spiral + torch.arange(8)[:, None] / 8)
spiral = n / 2 * spiral * torch.stack([turn.cos(), turn.sin()])
E = mr.Sense(maps, traj=spiral.permute(1, 2, 0))
b = E.H(E(truth))
lam = 1e-3 * float(mr.max_eig(E.N, b))
M = mr.Circulant(E)  # a real number per frequency, made in milliseconds
print(M)
exact = mr.cg(E.N, b, lam=lam, iters=1000, tol=1e-7)
for name, precond in (("plain", None), ("circulant", M)):
    x = mr.cg(E.N, b, lam=lam, iters=15, precond=precond)
    print(f"15 CG iterations, {name}: {rel(x, exact):.4f} from the solution")

print("=== 9. Acquisitions ===")
# The same constructor describes the scan; what changes is the sampling,
# the extra axes, the evolution along the readout and the coils.
small, few = 64, 4
img, sens = phantom(small), coil_maps(few, small)

# Wave encoding: an oversampled readout and the point-spread function of
# the wave gradients, here with the acquired phase encodes as positions.
psf = torch.exp(
    1j * torch.outer(torch.linspace(-1, 1, small), torch.sin(torch.linspace(0, 12, 96)))
)
lines = torch.randperm(small)[:24].sort().values[:, None]
W = mr.Wave(sens, 96, psf, positions=lines)
print(W)
print(W.N.plan().splitlines()[0])

# Off-resonance along the readout: segments, each a weight per sample and
# a weight per voxel around the same encoding.
t = torch.linspace(0, 5e-3, small)  # readout time, s
field = 40 * torch.linspace(-1, 1, small)[:, None].expand(small, small)  # Hz
times = torch.linspace(0, 5e-3, 3)
b = torch.stack([(1 - (t - tk).abs() / 2.5e-3).clamp(min=0) for tk in times]).to(
    torch.complex64
)
c = torch.stack([torch.exp(2j * math.pi * field * tk) for tk in times])
S = mr.Segmented(mr.Sense(sens, mask=torch.ones(small, small)), b, c)
print(S.N.plan().splitlines()[0])

# Two slices excited together, each with its coil maps and its phase from
# shot to shot (CAIPI), on a radial trajectory.
shots, points = 32, 96
angle = torch.arange(shots) * math.pi / shots
radius = torch.linspace(-small / 2, small / 2, points)
radial = torch.stack(
    [radius[None] * angle.cos()[:, None], radius[None] * angle.sin()[:, None]], -1
)
two = torch.stack([sens, sens.flip(-1)])
caipi = torch.stack([torch.ones(shots), (-1.0) ** torch.arange(shots)]).to(
    torch.complex64
)
M = mr.Sense(two, traj=radial, slice_phase=caipi)
print(M)
print(M.N.plan().splitlines()[0])

# Two sets of maps (ESPIRiT's soft SENSE) with a temporal basis.
basis = torch.linalg.qr(torch.randn(6, 3)).Q.T.contiguous()  # (coefficients, frames)
pattern = (torch.rand(6, small, small) < 0.4).float()
E = mr.Sense(two, mask=pattern, sets=True, basis=basis)
print(E)
print(E.N.plan().splitlines()[0])

print("\n=== 10. Simulating a sequence ===")

# A sequence is written pulse by pulse; the simulation (extended phase
# graphs) is compiled, and PyTorch differentiates by angles, times and tissue.
T1 = torch.tensor([800.0, 1300.0])  # ms
T2 = torch.tensor([70.0, 100.0])
train = mr.Train()
for _ in range(8):
    train.pulse(math.radians(15)).wait(2e-3).sample().wait(8e-3).spoil()
signal = mr.EPGSequence(train)(T1, T2)  # (echoes, tissues)
print("8 echoes of 2 tissues:", tuple(signal.shape), "last:", signal.abs()[-1])


# The same simulation as the score of a design: the flip angle with the most
# signal when the block repeats forever.
def gre(p):
    return mr.Train().pulse(p["flip"]).wait(2e-3).sample().wait(8e-3).spoil()


score = mr.design.signal_score(gre, T1=1000.0, T2=80.0)
best = mr.design.tune(score, {"flip": 0.5}, {"flip": (0.0, 1.5)})
flip = math.degrees(float(best.values["flip"]))
ernst = math.degrees(math.acos(math.exp(-10 / 1000)))
print(f"tuned flip {flip:.1f} degrees, Ernst angle {ernst:.1f}")

print("\n=== 11. Designing gradients and pulses ===")

# The fastest gradient along a spiral within the scanner's limits.
t = torch.linspace(0, 1, 4000)
turns = 2 * math.pi * 16 * t
k = 500.0 * t[:, None] * torch.stack([turns.cos(), turns.sin()], -1)  # 1/m
g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=150.0, dt=10e-6)
peak = 1e3 * g.norm(dim=-1).max()
fastest = mr.design.slew(g, 10e-6).norm(dim=-1).max()
print(
    f"spiral: {g.shape[0] * 10e-3:.2f} ms, peak {peak:.1f} mT/m, slew {fastest:.0f} T/m/s"
)

# A 90 degree slice-selective pulse and what it costs.
b1 = mr.design.slr(math.pi / 2, duration=2e-3, dt=4e-6, time_bandwidth=4.0)
power = mr.design.rf_power(b1, 4e-6, duration=10e-3)
print(
    f"pulse: {b1.numel()} samples, peak B1 {1e6 * b1.abs().max():.1f} uT, "
    f"rms {1e6 * power.rms:.2f} uT over a 10 ms TR"
)
