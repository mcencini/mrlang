# ruff: noqa: E501
"""Products around a Cartesian normal operator: what is installed, a kernel compiled for
the product, and one kernel that reads its factors from a list (listed.h).

    python bench/any_product/compare.py --emit DIR             # the kernels to compile
    python bench/any_product/compare.py LIBRARY.so [cpu|cuda] [flat|volume] [repeats]

Milliseconds are the smallest and the median of interleaved runs; errors are against the
installed way.  ``memory`` on a card is PyTorch's peak over what the operands take, and
the volumes the kernels keep.
"""

import ctypes
import gc
import pathlib
import statistics
import subprocess
import sys
import time

import mrlang as mr
import torch
from mrlang import _linop, _runtime
from mrlang._compile import symbol
from mrlang._linop import form

MUL, MUL_CONJ, SCALE, SCALE_BF16, PAIR, PAIR_CONJ, REAL_PART = range(7)
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Factor(ctypes.Structure):
    _fields_ = [
        ("w", ctypes.c_void_p),
        ("coil", ctypes.c_size_t),
        ("s", ctypes.c_uint * 3),
        ("kind", ctypes.c_ushort),
        ("full", ctypes.c_ushort),
    ]


class List(ctypes.Structure):
    _fields_ = [("f", Factor * 4), ("n", ctypes.c_uint)]


class Lists(ctypes.Structure):
    _fields_ = [("into", List), ("mid", List), ("coil", ctypes.c_uint)]
    _fields_ += [("real", ctypes.c_uint)]


def factor(w, conj=False, coils=False):
    """What a weight is to a pass.  ``w``: (coils,) and the image's axes, any of them 1."""
    if w is None:
        return Factor(None, 0, (0, 0, 0), REAL_PART, 1)
    pairs = w.dtype == torch.bfloat16 and coils
    if pairs:  # (re, im) are the last axis
        kind, shape = PAIR_CONJ if conj else PAIR, w.shape[1:-1]
    elif w.is_complex():
        kind, shape = MUL_CONJ if conj else MUL, w.shape[1:] if coils else w.shape
    else:
        kind, shape = SCALE_BF16 if w.dtype == torch.bfloat16 else SCALE, w.shape
    steps, n = [], 1
    for v in reversed(shape):
        steps.insert(0, 0 if v == 1 else n)
        n *= v
    if len(shape) == 2:
        steps.insert(1, 0)
    full = int(all(v > 1 for v in shape))
    size = {SCALE: 4, PAIR: 4, PAIR_CONJ: 4, SCALE_BF16: 2}.get(kind, 8)
    return Factor(w.data_ptr(), n * size if coils else 0, tuple(steps), kind, full)


def listed(factors):
    out = List()
    for i, f in enumerate(factors):
        out.f[i] = f
    out.n = len(factors)
    return out


def words(tensors):
    """The arguments of a kernel: a memref is two pointers, an offset, sizes, strides."""
    out = []
    for t in tensors:
        out += [ctypes.c_void_p(t.data_ptr())] * 2 + [ctypes.c_int64(0)]
        out += [ctypes.c_int64(v) for v in (*t.shape, *t.stride())]
    return out


def cases(n, coils, device):
    """name: (the operator, its factors at the image from the outside in, those at the samples)"""
    g = torch.Generator().manual_seed(1)
    cplx = lambda *s: torch.randn(*s, dtype=torch.complex64, generator=g)  # noqa: E731
    maps = cplx(coils, *n).to(device)
    mask = (torch.rand(n, generator=g) < 0.4).float().to(device)
    lines = (torch.rand(*n[:-1], 1, generator=g) < 0.4).float().to(device)
    phase = torch.polar(torch.ones(n), 6 * torch.rand(n, generator=g)).to(device)
    other = cplx(*n).to(device)
    P, Q = (mr.Diagonal(w, n) for w in (phase, other))
    R = _linop.RealPart(n, len(phase))  # every voxel
    A = mr.Sense(maps, mask=mask)
    half = mr.Sense(maps, mask=mask, storage=torch.bfloat16)
    pairs = next(f for f in half._factors() if getattr(f, "pairs", False)).weights
    yield "N", A.N, [maps], [mask, mask]
    yield "phase", P.H @ A.N @ P, [phase, maps], [mask, mask]
    yield "two weights", Q.H @ P.H @ A.N @ P @ Q, [other, phase, maps], [mask, mask]
    yield "real part, phase", R.H @ P.H @ A.N @ P @ R, [None, phase, maps], [mask, mask]
    yield "phase, maps bf16", P.H @ half.N @ P, [phase, pairs], [mask, mask]
    B = mr.Sense(maps, mask=lines)
    yield "phase, lines", P.H @ B.N @ P, [phase, maps], [lines, lines]
    W = mr.Diagonal(other, (coils, *n))
    yield "weight at samples", A.H @ W @ A, [maps], [mask, other, mask]
    yield "phase, weight there", P.H @ A.H @ W @ A @ P, [phase, maps], [
        mask,
        other,
        mask,
    ]


def generic(lib, name, maps, mask, around):
    into = listed([factor(w, coils=w is around[-1]) for w in around])
    all_ = Lists(into, listed([factor(w) for w in mask]), 0, int(around[0] is None))
    base = [maps, torch.ones(maps.shape[1:], device=maps.device)]
    give, fn = getattr(lib, f"{name}_lists"), getattr(lib, name)

    def run(x, y, keep=(around, mask, all_)):
        give(ctypes.byref(all_))
        code = fn(*words([x, *base, y]))
        assert code == 0, code

    return run


def exact(lib, op, device):
    text, weights = form(op, even=True, device=device)
    fn = getattr(lib, symbol(text, True), None)

    def run(x, y):
        code = fn(*words([x, *weights, y]))
        assert code == 0, code

    return run if fn is not None else None


def emit(folder):
    sys.path.insert(0, str(HERE))
    from make_generic import generic as rewritten

    folder.mkdir(parents=True, exist_ok=True)
    opt = ROOT / "build" / "compiler" / "mrlang-opt"
    for n, short in (((8, 8), "any2"), ((8, 8, 8), "any3")):
        for case, op, _, _ in cases(n, 2, torch.device("cpu")):
            text = form(op, even=True)[0]
            name = symbol(text, True)
            src, unit = folder / f"{name}.mlir", folder / f"{name}.cu"
            src.write_text(text.replace("@mrlang_kernel(", f"@{name}(", 1))
            line = f"builtin.module(func.func(mri-emit-lines{{output={unit}}}))"
            run = [opt, src, f"--pass-pipeline={line}", "-o", "/dev/null"]
            subprocess.run(run, check=True)
            print(short, case, name, "written" if unit.exists() else "no rule")
            if case == "N":
                (folder / f"{short}.cu").write_text(rewritten(unit.read_text(), short))


def main():
    if sys.argv[1] == "--emit":
        return emit(pathlib.Path(sys.argv[2]))
    device = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cpu")
    shape = sys.argv[3] if len(sys.argv) > 3 else "flat"
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    card = device.type == "cuda"
    if card:
        device = torch.device("cuda", 0)
    _runtime.runtime(device.type)
    lib = ctypes.CDLL(sys.argv[1])
    wait = torch.cuda.synchronize if card else lambda: None
    sizes = {
        "flat": [((256, 256), 12), ((320, 320), 32)],
        "volume": [((128, 128, 128), 8), ((192, 192, 192), 8)],
    }[shape]
    for n, coils in sizes:
        print(f"{n}, {coils} coils, {device.type}")
        for name, op, around, mask in cases(n, coils, device):
            x = torch.randn(n, dtype=torch.complex64, device=device)
            ys = {}
            ways = {
                "installed": lambda x, y, op=op, ys=ys: ys.__setitem__(
                    "installed", op(x)
                )
            }
            e = exact(lib, op, device)
            if e:
                ways["compiled"] = e
            maps = torch.zeros(1, device=device, dtype=torch.complex64)
            maps = maps.expand(coils, *n)
            short = "any2" if len(n) == 2 else "any3"
            ways["listed"] = generic(lib, short, maps, mask, around)
            for w in ways:
                ys[w] = torch.empty_like(x)
            times = {w: [] for w in ways}
            for i in range(reps + 2):
                for w, run in ways.items():
                    wait()
                    t = time.perf_counter()
                    run(x, ys[w])
                    wait()
                    if i > 1:
                        times[w].append(1e3 * (time.perf_counter() - t))
            line = f"  {name:18}"
            for w in ways:
                v = times[w]
                line += f" {w} {min(v):7.2f} ({statistics.median(v):7.2f})"
                if w != "installed":
                    d = (ys[w] - ys["installed"]).abs().max() / ys[
                        "installed"
                    ].abs().max()
                    line += f" err {d:.0e}"
            if card:
                from mrlang._apply import kernels

                line += f" installed kernels {kernels(op, device)}"
                del ys
                gc.collect()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                op(x)
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                line += f" installed peak {peak:.0f} MiB of PyTorch"
            print(line, flush=True)


if __name__ == "__main__":
    main()
