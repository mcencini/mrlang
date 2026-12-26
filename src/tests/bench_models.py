# ruff: noqa: B008, E402, E501, E741, F821, UP038
"""Compiled signal models: simulation, derivatives and a Gauss-Newton
iteration, against BlochSim where it is installed.

    python tests/bench_models.py [cpu|cuda] [voxels per side] [threads]
"""

import sys
import time

import mrlang as mr
import torch

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
side = (
    int(sys.argv[2]) if len(sys.argv) > 2 else (256 if device.type == "cuda" else 128)
)
if len(sys.argv) > 3:
    torch.set_num_threads(int(sys.argv[3]))
cuda = device.type == "cuda"


def sync():
    if cuda:
        torch.cuda.synchronize()


def ms(f, repeats=7):
    """Median and range after a warm-up, and the peak of PyTorch's memory."""
    sync()
    t = time.perf_counter()
    f()
    sync()
    first = 1e3 * (time.perf_counter() - t)
    f()
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        sync()
        times.append(1e3 * (time.perf_counter() - t))
    times.sort()
    peak = (
        f", peak {(torch.cuda.max_memory_allocated() - base) / 2**20:.1f} MiB more"
        if cuda
        else ""
    )
    return f"{times[len(times) // 2]:.2f} ms ({times[0]:.2f}-{times[-1]:.2f}), first {first:.0f} ms{peak}"


g = torch.Generator().manual_seed(0)
shape = (side, side)
T1 = (300 + 2700 * torch.rand(shape, generator=g)).to(device)
T2 = (20 + 280 * torch.rand(shape, generator=g)).to(device)
B1 = (0.7 + 0.5 * torch.rand(shape, generator=g)).to(device)
bounds = {"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
fse_flips = 120 + 60 * torch.rand(16, generator=g)
mrf_flips = 60 * torch.rand(500, generator=g)
spoil = (torch.arange(500.0) ** 2 * 58.5) % 360
cases = {
    "FSE, 16 echoes": (
        mr.FSE(fse_flips, 8.0, TR=2000.0),
        "FSEModel",
        dict(flip=fse_flips, ESP=8.0, TR=2000.0),
    ),
    "MRF, 500 pulses": (
        mr.MRF(mrf_flips, 12.0, TI=20.0),
        "MRFModel",
        dict(flip=mrf_flips, TR=12.0, TI=20.0),
    ),
    "MRF, RF spoiled": (
        mr.MRF(mrf_flips, 12.0, TI=20.0, phases=spoil),
        "MRFModel",
        dict(flip=mrf_flips, TR=12.0, TI=20.0, phases=spoil),
    ),
    "MRF, RF spoiled, 24 orders": (
        mr.MRF(mrf_flips, 12.0, TI=20.0, phases=spoil, states=24),
        "MRFModel",
        dict(flip=mrf_flips, TR=12.0, TI=20.0, phases=spoil, states=24),
    ),
}
name = (
    torch.cuda.get_device_name()
    if cuda
    else f"{mr.cpu_level()}, {torch.get_num_threads()} threads"
)
print(f"{device.type} ({name}), {side} x {side} voxels, 10 orders")
try:
    import blochsim
    import blochsim.models as reference
    from blochsim import ModelOperator
except Exception as error:
    reference = None
    print(f"no comparison: {type(error).__name__}: {error}")

for title, (sequence, theirs, arguments) in cases.items():
    # On five coefficients, so that the large MRF outputs do not decide.
    grid = torch.meshgrid(
        torch.linspace(200, 3000, 20), torch.linspace(20, 300, 20), indexing="ij"
    )
    basis = torch.linalg.svd(
        sequence(*[v.flatten() for v in grid]), full_matrices=False
    )[0][:, :5].mT
    M = sequence.operator(shape, "T1", "T2", bounds=bounds, basis=basis.to(device))
    x = M.initial(1.0, T1=T1, T2=T2)
    B = sequence.operator(
        shape, "T1", "T2", known={"B1": B1}, bounds=bounds, basis=basis.to(device)
    )
    print(f"\n{title}, on 5 temporal coefficients")
    print("  signal                          ", ms(lambda M=M, x=x: M(x)))
    print("  signal and T1, T2 derivatives   ", ms(lambda M=M, x=x: M.linearize(x)))
    print("  the same with a B1 map          ", ms(lambda B=B, x=x: B.linearize(x)))
    if reference is None:
        continue
    try:
        S = blochsim.Subspace(basis=basis.mT.to(device))
        O = ModelOperator(
            getattr(reference, theirs)(**arguments),
            "T1",
            "T2",
            bounds=bounds,
            subspace=S,
        )
        xo = O.initial(shape, T1=T1, T2=T2)
        with torch.no_grad():
            print("  BlochSim: signal                ", ms(lambda O=O, xo=xo: O(xo), 3))
            print(
                "  BlochSim: jacobian              ",
                ms(lambda O=O, xo=xo: O.jacobian(xo), 3),
            )
    except Exception as error:
        print(f"  BlochSim: {type(error).__name__}: {error}")

print(
    f"\nOne conjugate-gradient iteration of a Gauss-Newton step: MRF, 8 coils, {side} x {side}, 5 coefficients"
)
maps = torch.randn(8, *shape, dtype=torch.complex64, generator=g).to(device)
C = mr.Coils(maps, (5, *shape))
F = mr.FFT(C.oshape, axes=(2, 3))
W = torch.randn(5, 5, *shape, dtype=torch.complex64, generator=g).to(device)
sequence = cases["MRF, 500 pulses"][0]
grid = torch.meshgrid(
    torch.linspace(200, 3000, 20), torch.linspace(20, 300, 20), indexing="ij"
)
basis = torch.linalg.svd(sequence(*[v.flatten() for v in grid]), full_matrices=False)[
    0
][:, :5].mT
M = sequence.operator(shape, "T1", "T2", bounds=bounds, basis=basis.to(device))
x = M.initial(1.0, T1=T1, T2=T2)
J = M.linearize(x)
EN = C.H @ F.H @ mr.Mix(W, C.oshape, axis=1) @ F @ C
N = J.H @ EN @ J
d = torch.randn(x.shape, dtype=torch.complex64, generator=g).to(device)
with mr.memory(slab=8):
    print(N.plan(device.type))
    print("  J^H E^H E J, fused              ", ms(lambda: N(d)))
    print("  the encoding E^H E alone        ", ms(lambda y=J(d): EN(y)))
w = J.factors[0].weights


def pytorch():
    p = torch.cat([d[:2].real.to(d.dtype), d[2:]])
    s = torch.einsum("rkyx,kyx->ryx", w, p)
    k = torch.fft.fft2(
        torch.fft.ifftshift(maps[:, None] * s, dim=(-2, -1)), norm="ortho"
    )
    k = torch.einsum("rkyx,ckyx->cryx", W, torch.fft.fftshift(k, dim=(-2, -1)))
    i = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )
    out = torch.einsum("rkyx,ryx->kyx", w.conj(), (maps[:, None].conj() * i).sum(0))
    return torch.cat([out[:2].real.to(d.dtype), out[2:]])


print("  the same written in PyTorch     ", ms(pytorch))
print(f"  difference {float((N(d) - pytorch()).norm() / pytorch().norm()):.1e}")
