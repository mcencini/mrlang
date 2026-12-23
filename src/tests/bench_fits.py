# ruff: noqa: B008, E402, E501
"""Time and peak memory of model fits: a fingerprinting train of 500 pulses,
T1 and T2, by the bytes that are used at once.

    python tests/bench_fits.py [cpu|cuda] [voxels per side]
"""

import sys

import mrlang as mr
import torch
from mrlang import _adjoint, _native, _sequences
from timing import ms

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
cuda = device.type == "cuda"
side = int(sys.argv[2]) if len(sys.argv) > 2 else (256 if cuda else 64)

g = torch.Generator().manual_seed(0)
shape = (side, side)
T1 = (300 + 2700 * torch.rand(shape, generator=g)).to(device)
T2 = (20 + 280 * torch.rand(shape, generator=g)).to(device)
flips = 60 * torch.rand(500, generator=g)
M = mr.MRF(flips, 12.0, TI=20.0).operator(
    shape, "T1", "T2", bounds={"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
)
truth = M.initial(1.0, T1=T1, T2=T2)
y = M(truth)
x0 = M.initial(1.0, T1=torch.full_like(T1, 1000), T2=torch.full_like(T2, 80))
MiB = 1 << 20


def report(title, f):
    print(f"{title:44s} {ms(f, device, 3)}", flush=True)


def off(x):
    return f"{float((x[:2] - truth[:2]).norm() / truth[:2].norm()):.1e}"


print(f"{torch.cuda.get_device_name() if cuda else mr.cpu_level()}, {side} x {side}")
print(
    f"images {y.numel() * 8 / MiB:.0f} MiB, one derivative {3 * y.numel() * 8 / MiB:.0f}"
)

d = torch.randn(y.shape, dtype=y.dtype, generator=g).to(device)
report("signal", lambda: M(truth))
report("derivative, kept whole", lambda: M.linearize(truth))
report("J^H d, derivative made in slabs", lambda: M._per_application(truth).H(d))
report("J^H J x the same way", lambda: M._per_application(truth).N(truth))

print("\nWithout an encoding, 10 steps: products summed in the kernel, then slabs")
usual = dict(_sequences.SLAB)
start, amplitude = mr.varpro(M, y, x0, iters=10)
report("  varpro", lambda: mr.varpro(M, y, x0, iters=10))
report("  gauss_newton", lambda: mr.gauss_newton(M, y, x0, iters=10, cg_iters=10))
fit = mr.gauss_newton(M, y, x0, iters=10, cg_iters=10)
M._sums = lambda: False  # as a slice profile or several pools have it
for slab in (16, 64):
    _sequences.SLAB = {device.type: slab * MiB}
    report(f"  varpro, {slab} MiB", lambda: mr.varpro(M, y, x0, iters=10))
    report(
        f"  gauss_newton, {slab} MiB",
        lambda: mr.gauss_newton(M, y, x0, iters=10, cg_iters=10),
    )
_sequences.SLAB = usual
whole = mr.gauss_newton(M, y, x0, iters=10, cg_iters=10)

print("\nWith an encoding (one that does nothing), 10 steps, by what is kept")
E = mr.Identity(M.oshape) @ M
for title, limit in (("one derivative", 0), ("two derivatives", 1 << 60)):
    _native.SINGLE = limit
    try:
        report(
            f"  gauss_newton, {title}",
            lambda: mr.gauss_newton(E, y, x0, iters=10, cg_iters=10),
        )
    except torch.OutOfMemoryError:
        print(f"  gauss_newton, {title}: out of memory")

print("\nGradient of 500 angles through the signal, by the states kept at once")
weights = torch.randn(500, side * side, generator=g).to(device)
for kept in (16, 64, 256):
    _adjoint.AT_ONCE = kept * MiB

    def gradient():
        angles = flips.clone().requires_grad_()
        signal = mr.MRF(angles, 12.0, TI=20.0)(T1.flatten(), T2.flatten())
        (signal.real * weights).sum().backward()

    report(f"  {kept} MiB", gradient)

print(f"\nerror of the unknowns: gauss_newton {off(fit)}, varpro {off(start)};")
print(f"gauss_newton in slabs {off(whole)}")
