"""Time and memory of matching with a fingerprinting dictionary.

    python src/tests/bench_dictionary.py cpu|cuda [side] [case]

A volume of ``side``^3 voxels (256) is compared with atoms for a grid of T1 and T2, in
``K`` coefficients.  Two voxels of five are air, which has noise only and takes the
longest; the others are atoms of the dictionary with a phase and noise of 5 %.  Memory
is what a run takes at its peak beyond the volume and the dictionary, results included.

What scores every atom is timed on a slab where it would take minutes, and its time is
that for the volume, marked with *: it is the same for every voxel.
"""

# ruff: noqa: B023
import ctypes
import math
import sys
import time

import mrlang as mr
import torch
from mrlang import _equation

kind = sys.argv[1] if len(sys.argv) > 1 else "cpu"
side = int(sys.argv[2]) if len(sys.argv) > 2 else 256
only = sys.argv[3] if len(sys.argv) > 3 else ""
cuda = kind == "cuda"
#: Atoms, K, whether they are complex, and the grid's step in the logarithm.
CASES = {
    "5 of 5k": (5, False, 0.062),
    "5 of 37k": (5, False, 0.0228),
    "10 of 37k": (10, False, 0.0228),
    "5 of 37k, complex": (5, True, 0.0228),
    "5 of 300k": (5, False, 0.008),
}


def atoms_of(K, turning, step):
    """Atoms ``(n, K)`` of 500 pulses in the basis of their largest singular vectors,
    and their T1 and T2; ``turning``: with an off-resonance, so that they are complex.
    """

    def axis(a, b):
        return torch.exp(torch.arange(math.log(a), math.log(b), step))

    T1, T2 = torch.meshgrid(axis(20, 5000), axis(10, 4000), indexing="ij")
    keep = T2 <= T1
    T1, T2 = T1[keep], T2[keep]
    t = torch.linspace(0, 1, 500)
    lobes = (1 - torch.cos(2 * math.pi * t)) * (
        0.75 + 0.25 * torch.sin(5 * math.pi * t)
    )
    TR = torch.full((500,), 12.5)
    TR[-1] += 1200
    train = mr.MRF(10 + 32 * lobes, TR=TR, TI=15.0, states=20)
    gram, series = 0, []
    for some in zip(T1.split(8192), T2.split(8192), strict=True):
        s = train(T1=some[0], T2=some[1])
        if turning:
            s = s * torch.exp(2j * t[:, None] * torch.log(some[0] / some[1]))
        s = s if turning else s.real if s.real.abs().max() > 0 else s.imag
        gram = gram + (s @ s.mH).to(torch.complex128 if turning else torch.float64)
        series.append(s)
    basis = torch.linalg.eigh(gram)[1][:, -K:].flip(1).to(series[0].dtype)
    return torch.cat([(basis.mH @ s).mT for s in series]), torch.stack((T1, T2), 1)


def volume(atoms):
    g = torch.Generator().manual_seed(0)
    n, K = side**3, atoms.shape[1]
    unit = atoms / atoms.norm(dim=1, keepdim=True)
    x = torch.randn(K, n, dtype=torch.complex64, generator=g).mul_(0.05 / K**0.5)
    for a in range(0, n, 2**20):  # a slab at a time: the volume is the largest thing
        part = x[:, a : a + 2**20]
        m = part.shape[1]
        which = torch.randint(0, len(atoms), (m,), generator=g)
        phase = torch.exp(2j * math.pi * torch.rand(m, generator=g))
        tissue = torch.rand(m, generator=g) > 0.4
        part += unit[which].mT * (phase * tissue)
    return x.view(K, side, side, side)


def memory(start=False) -> float:
    """MiB at the peak since the last ``start``, or now."""
    if cuda:
        torch.cuda.synchronize()
        if start:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            return torch.cuda.memory_allocated() / 2**20
        return torch.cuda.max_memory_allocated() / 2**20
    if start:  # the high-water mark is what is there now, without what malloc keeps
        ctypes.CDLL(None).malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    with open("/proc/self/status") as f:
        row = next(line for line in f if line.startswith("VmHWM"))
    return int(row.split()[1]) / 1024


def timed(name, run, x, share=1, times=3):
    """``share``: of the volume, the part that is run."""
    x = x[:, : max(1, side // share)].contiguous()
    share = side / x.shape[1]
    each, peak = [], 0.0
    for _ in range(times + 1):
        out = None
        before = memory(start=True)
        began = time.perf_counter()
        out = run(x)
        if cuda:
            torch.cuda.synchronize()
        each.append(time.perf_counter() - began)
        peak = max(peak, memory() - before)
        if each[-1] > 20:
            break
    best = sorted(each[1:] or each)[len(each[1:]) // 2] * share
    mark = "*" if share > 1 else ""
    print(f"  {name:34s} {best:9.3f} s{mark:1s} {peak:9.1f} MiB", flush=True)
    return out


def in_pytorch(atoms, chunk=2**22):
    """Every atom by products of matrices, a few voxels at a time."""
    unit = (atoms / atoms.norm(dim=1, keepdim=True)).conj()

    def run(x):
        s = x.flatten(1)
        index = torch.empty(s.shape[1], dtype=torch.int32, device=x.device)
        few = max(1, chunk // len(atoms) * (16 if cuda else 1))
        for a in range(0, s.shape[1], few):
            part = s[:, a : a + few]
            if unit.is_complex():
                score = (unit @ part).abs()
            else:
                score = torch.hypot(unit @ part.real, unit @ part.imag)
            index[a : a + few] = score.argmax(0)
        return index

    return run


for name, (K, turning, step) in CASES.items():
    if only and only != name:
        continue
    atoms, values = atoms_of(K, turning, step)
    d = mr.Dictionary(atoms, values)
    x = volume(atoms).to(kind)
    began = time.perf_counter()
    d.match(x[:, :1, :1, :1])  # which puts the atoms into groups
    grouped = time.perf_counter() - began
    where = torch.cuda.get_device_name() if cuda else mr.cpu_level()
    numbers = "complex" if turning else "real"
    print(
        f"{side}^3, K = {K}, {len(d)} {numbers} atoms, {where}, "
        f"{torch.get_num_threads()} threads; volume {x.nbytes / 2**20:.0f} MiB, "
        f"groups made in {grouped:.2f} s",
        flush=True,
    )
    prior = mr.priors.InDictionary(d)
    share = 1 if cuda else max(1, side * len(d) // 2**21)

    def looking(whole):
        def run(x):
            _equation.Nearest.whole = whole
            index = d.match(x).index
            _equation.Nearest.whole = 0
            return index

        return run

    found = timed("match", lambda x: d.match(x).index, x)
    if cuda:  # which of the two `match` takes is the kernel's choice
        timed("search", looking(-1), x)
    every = timed("every atom", looking(1), x, share, 3 if cuda else 1)
    same = found[: every.shape[0]] == every
    print(f"  the same atom in {100 * float(same.float().mean()):.4f} % of voxels")
    timed("PyTorch", in_pytorch(atoms.to(kind)), x, 8 * share, 1)
    try:
        from blochsim.estimators import DictionaryMatcher
    except ImportError:
        pass
    else:
        for groups in (None, 100):
            theirs = DictionaryMatcher(
                dictionary=atoms.to(kind), groups=groups, query_chunk_size=2**15
            )

            def match(x):  # as it is called: the numbers of a voxel together
                return theirs.match(x.flatten(1).mT.contiguous()).indices

            how = f"BlochSim, {groups} groups" if groups else "BlochSim"
            timed(how, match, x, 8 * share, 1)
    # Once, as it overwrites x and is faster on what it made.
    timed("the prior's step", lambda x: prior.prox(x, 1.0), x, times=0)
