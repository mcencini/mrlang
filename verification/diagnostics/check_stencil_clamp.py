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
    # One clamped axis, one term, all channels and slots numbered zero.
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
                f"1 1 1 1 1 {n} 2 0 0 0 {d} {adj} 0 {i} {i}\n"
                for n, i, d in cases
                for adj in (0, 1)
            ),
        )
    for case, row, direct, inverse in zip(
        cases, model, actual[::2], actual[1::2], strict=True
    ):
        j, lo, hi = map(int, row.split())
        # The C++ reach representation has closed endpoints. An empty axis
        # suppresses the whole read, including the term and channel.
        expected = [0, 0, 1, lo, hi - 1] if lo < hi else []
        if (
            list(map(int, direct.split())) != [0, 0, 1, j, j]
            or list(map(int, inverse.split())) != expected
        ):
            raise ValueError(f"{case}: Lean {row}, native {direct!r}, {inverse!r}")
    print(f"{len(cases)} clamp queries agree in both directions")


if __name__ == "__main__":
    check()
