# ruff: noqa: B023, E402, E501, F821, UP038
"""The generated line kernels compiled for the CPU as they stand (the card's
blocks, one thread) against the plain CPU kernels.

    cd src && PYTHONPATH=. python tests/bench_lines_cpu.py

Needs build/compiler/mrlang-opt and c++.  Result of 2026-12-23 (4-core
cloud machine): docs/design/compiler-roadmap.md, the CPU schedule.
"""

import ctypes
import pathlib
import subprocess
import tempfile
import time

import mrlang as mr
import torch
from mrlang._apply import _memref, form
from mrlang._linop import Pad, resolved

root = pathlib.Path(__file__).resolve().parents[2]


def host(op, work, flags):
    work.mkdir(parents=True, exist_ok=True)
    text, weights = form(op, device=torch.device("cuda"), dtype=torch.complex64)
    (work / "k.mlir").write_text(text.replace("@mrlang_kernel(", "@k("))
    unit = work / "k.cu"
    subprocess.run(
        [
            str(root / "build/compiler/mrlang-opt"),
            str(work / "k.mlir"),
            f"--pass-pipeline=builtin.module(func.func(mri-emit-lines{{output={unit}}}))",
            "-o",
            "/dev/null",
        ],
        check=True,
    )
    assert unit.exists()
    lines = root / "runtime/cuda/lines"
    subprocess.run(
        [
            "c++",
            *flags,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{lines}",
            "-x",
            "c++",
            str(unit),
            str(lines / "support.cu"),
            "-o",
            str(work / "k.so"),
        ],
        check=True,
    )
    return ctypes.CDLL(str(work / "k.so")).k, weights


def best(f, n=5):
    f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


g = torch.Generator().manual_seed(0)
cases = {}
for coils, shape in [(4, (96, 96, 96)), (8, (256, 256)), (4, (64, 64, 64))]:
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(shape, generator=g) < 0.5).float()
    cases[f"cartesian normal {coils}x{shape}"] = mr.Sense(maps, mask=mask).N
    big = tuple(2 * n for n in shape)
    lead = (coils,)
    Z = Pad((*lead, *shape), (*lead, *big), corner=True)
    F = mr.FFT((*lead, *big), axes=tuple(range(1, 1 + len(shape))), centred=False)
    K = mr.Diagonal(torch.rand(big, generator=g), (*lead, *big))
    C = mr.Coils(maps, shape)
    cases[f"zero-filled convolution {coils}x{shape}"] = C.H @ Z.H @ F.H @ K @ F @ Z @ C
for threads in (1, 4):
    torch.set_num_threads(threads)
    for name, op in cases.items():
        x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
        plain = best(lambda: op(x))
        row = f"{threads} thr  {name:44s} plain {plain:8.2f} ms"
        if threads == 1:
            for tag, flags in (("O3 native", ["-O3", "-march=native", "-ffast-math"]),):
                fn, weights = host(
                    op,
                    pathlib.Path(tempfile.mkdtemp())
                    / name.replace(" ", "_")
                    / tag.replace(" ", "_"),
                    flags,
                )
                y = torch.empty(op.oshape, dtype=torch.complex64)
                args = []
                for w in map(resolved, weights):
                    args += (
                        _memref(w)
                        if isinstance(w, torch.Tensor)
                        else [ctypes.c_int64(w)]
                    )

                def call(fn=fn, args=args, y=y):
                    return fn(*_memref(x), *args, *_memref(y))

                assert call() == 0
                want = op(x)
                err = float((y - want).norm() / want.norm())
                row += f" | lines ({tag}) {best(call,3):8.2f} ms err {err:.1e}"
        print(row, flush=True)
