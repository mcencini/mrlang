"""Cross-check compiled C++ stencil reach and the Lean loop specification.

From verification after lake build:
lake env python3 diagnostics/check_stencil_clamp.py
"""

import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPILER = HERE.parents[1] / "compiler"
MAX = 2**63 - 1


def queries():
    for n in [*range(1, 17), 2**31, MAX - 1, MAX]:
        points = range(n) if n <= 16 else sorted({0, 1, n // 2, n - 2, n - 1})
        for i in points:
            shifts = {-MAX - 1, -n, -n + 1, -1, 0, 1, n - 1, n, MAX}
            if n <= 16:
                shifts.update(range(-n - 1, n + 2))
            for delta in sorted(shifts):
                yield n, i, delta


def run(cmd, rows):
    return subprocess.run(
        cmd, input="".join(rows), text=True, stdout=subprocess.PIPE, check=True
    ).stdout.splitlines()


def check():
    cases = list(queries())
    model = run(
        ["lean", "--run", HERE / "StencilProbe.lean"],
        (f"{n} {i} {d}\n" for n, i, d in cases),
    )
    # One axis in each boundary mode, one term, all channels and slots numbered zero.
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "probe"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O1",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
                "-I",
                COMPILER / "include",
                COMPILER / "test/local_stencil.cpp",
                "-o",
                binary,
            ],
            check=True,
        )
        actual = run(
            [binary],
            (
                f"1 1 1 1 1 {n} {mode} 0 0 0 {d} {adj} 0 {i} {i}\n"
                for n, i, d in cases
                for mode in range(3)
                for adj in (0, 1)
            ),
        )
    for case, row, *reads in zip(
        cases, model, *(actual[k::6] for k in range(6)), strict=True
    ):
        z, zt, p, pt, j, lo, hi = map(int, row.split())
        # A missing read suppresses the entire term. Native endpoints
        # are inclusive, while the lowering uses a half-open loop.
        expected = [[0, 0, 1, i, i] if i != -1 else [] for i in (z, zt, p, pt, j)]
        expected.append([0, 0, 1, lo, hi - 1] if lo < hi else [])
        for k, (got, want) in enumerate(zip(reads, expected, strict=True)):
            if list(map(int, got.split())) != want:
                raise ValueError(
                    f"{case} mode={k // 2} adjoint={k % 2}: Lean {want}, native {got!r}"
                )
    print(f"{len(cases)} queries agree in all three modes and both directions")


if __name__ == "__main__":
    check()
