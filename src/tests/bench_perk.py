"""Time, memory and accuracy of maps by regression (PERK), beside a dictionary's.

    python src/tests/bench_perk.py cpu|cuda [side] [case]

Fingerprinting coefficients of ``side``^3 voxels (256), T1 and T2 anywhere in the
range that the training and the dictionary cover, with a phase and noise.  Memory is
what a run takes at its peak beyond the volume, results included.  PyTorch has a slab
of a sixteenth, and its time is that for the volume, marked with *.
"""

import ctypes
import math
import sys
import time

import mrlang as mr
import torch
from mrlang import tools

kind = sys.argv[1] if len(sys.argv) > 1 else "cpu"
side = int(sys.argv[2]) if len(sys.argv) > 2 else 256
only = sys.argv[3] if len(sys.argv) > 3 else ""
cuda = kind == "cuda"
#: K, whether signals are complex, features.
CASES = {
    "5": (5, False, 1000),
    "5, complex": (5, True, 1000),
    "10, complex": (10, True, 1000),
    "5, 300 features": (5, False, 300),
}
NOISE = 0.01  # of a signal's length


def tissue(count, seed):
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(2, 2 * count, generator=g)
    T1, T2 = 100 * 40 ** u[0], 10 * 50 ** u[1]
    keep = T2 < T1
    return T1[keep][:count], T2[keep][:count]


def signals(T1, T2, turning):
    """Of 500 pulses, ``(n, 500)``."""
    t = torch.linspace(0, 1, 500)
    lobes = (1 - torch.cos(8 * math.pi * t)) * (1 + 0.5 * torch.sin(5 * math.pi * t))
    TR = torch.full((500,), 12.5)
    TR[-1] += 1200
    train, out = mr.MRF(10 + 32 * lobes, TR=TR, TI=15.0, states=20), []
    for a, b in zip(T1.split(8192), T2.split(8192), strict=True):
        s = train(T1=a, T2=b)
        if turning:
            s = s * torch.exp(2j * t[:, None] * torch.log(a / b))
        elif s.is_complex():
            s = s.real if s.real.abs().max() > s.imag.abs().max() else s.imag
        out.append(s.mT)
    return torch.cat(out)


def memory(start=False) -> float:
    """MiB at the peak since the last ``start``, or now."""
    if cuda:
        torch.cuda.synchronize()
        if start:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            return torch.cuda.memory_allocated() / 2**20
        return torch.cuda.max_memory_allocated() / 2**20
    if start:
        ctypes.CDLL(None).malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    with open("/proc/self/status") as f:
        row = next(line for line in f if line.startswith("VmHWM"))
    return int(row.split()[1]) / 1024


def timed(name, run, share=1):
    each, peak = [], 0.0
    for _ in range(4):
        out = None
        before = memory(start=True)
        began = time.perf_counter()
        out = run()
        if cuda:
            torch.cuda.synchronize()
        each.append((time.perf_counter() - began) * share)
        peak = max(peak, memory() - before)
        if each[-1] > 15:
            break
    best = sorted(each[1:] or each)[len(each[1:]) // 2]
    mark = "*" if share > 1 else " "
    print(f"  {name:28s} {best:8.3f} s{mark} {peak:8.1f} MiB", flush=True)
    return out


def in_pytorch(train, x, chunk=2**14):
    """The sums as products of matrices, some voxels at a time."""
    made = {
        n: t.to(x.device, torch.complex64 if t.is_complex() else torch.float32)
        for n, t in train._made.items()
    }
    main = made["main"].to(x.dtype)
    values = torch.empty(train.values, x[0].numel(), device=x.device)
    scale = torch.empty(x[0].numel(), dtype=x.dtype, device=x.device)
    for a in range(0, x[0].numel(), chunk):
        s = x.flatten(1)[:, a : a + chunk]
        n = torch.linalg.vector_norm(s, dim=0)
        p = torch.sgn(main.conj() @ s)
        s = s * p.conj() / n
        z = torch.cat([s.real, s.imag]) if train.complex else s.real
        f = torch.cos(
            2 * math.pi * torch.addmm(made["shift"][:, None], made["turns"], z)
        )
        y = torch.addmm(made["centre"][:, None], made["weight"].mT, f)
        values[:, a : a + chunk] = y[:-1]
        scale[a : a + chunk] = n * p * y[-1]
    return values, scale


for name, (K, turning, features) in CASES.items():
    if only and only != name:
        continue
    T1, T2 = tissue(40000, 1)
    s = signals(T1, T2, turning)
    basis = torch.linalg.svd(s[::8], full_matrices=False)[2][:K]
    s = s @ basis.mH
    s = s / s.norm(dim=1).mean()
    values = torch.stack([T1, T2], 1).log()
    began = time.perf_counter()
    train = tools.PERK(s, values, noise=NOISE, features=features)
    learned = time.perf_counter() - began
    d = mr.Dictionary(s, values)

    right = [t.log() for t in tissue(2**16, 2)]
    few = signals(*tissue(2**16, 2), turning) @ basis.mH
    few = few / few.norm(dim=1).mean()
    g = torch.Generator().manual_seed(0)
    x = torch.empty(K, side**3, dtype=torch.complex64)
    for a in range(0, side**3, 2**16):
        part = x[:, a : a + 2**16]
        turn = torch.exp(2j * math.pi * torch.rand(part.shape[1], generator=g))
        part[:] = few[: part.shape[1]].mT * turn
        part += NOISE * torch.randn(part.shape, dtype=x.dtype, generator=g) * 2**0.5
    x = x.view(K, side, side, side).to(kind)
    where = torch.cuda.get_device_name() if cuda else mr.cpu_level()
    print(
        f"{side}^3, K = {name}; {features} features, {where}, "
        f"{torch.get_num_threads()} threads; volume {x.nbytes / 2**20:.0f} MiB; "
        f"training {len(s)} signals {learned:.2f} s",
        flush=True,
    )
    found = timed("maps", lambda x=x, t=train: t(x))
    match = timed("a dictionary's match", lambda x=x, d=d: d.match(x))
    for what, maps in (("regression", found.values), ("dictionary", match.values)):
        flat = maps.flatten(1)[:, : 2**16].cpu()
        wrong = [
            100 * float((a - b[: flat.shape[1]]).abs().median())
            for a, b in zip(flat, right, strict=True)
        ]
        print(f"  {what}: median error T1 {wrong[0]:.2f} %, T2 {wrong[1]:.2f} %")
    pull = torch.ones_like(found.values), torch.ones_like(found.scale)
    y = x.clone().requires_grad_()
    out = train(y)

    def back(out=out, y=y, pull=pull):
        return torch.autograd.grad(out, y, pull, retain_graph=True)

    timed("their gradient", back)
    del out, y, pull, match
    slab = x[:, : max(1, side // 16)].contiguous()
    plain = timed(
        "PyTorch", lambda t=train, s=slab: in_pytorch(t, s), side / slab.shape[1]
    )
    same = found.values[:, : slab.shape[1]].flatten(1)
    print(
        f"  largest difference from PyTorch {float((same - plain[0]).abs().max()):.1e}"
    )
