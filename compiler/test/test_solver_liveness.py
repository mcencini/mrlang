"""Independent last-use and aliasing checks of the native solver-list planner.

This test is CPU-only, without PyTorch, LLVM or a reconstructed image. It
compiles the actual list header under ASan/UBSan and checks the emitted slots.
Run directly for development or with pytest in compiler CI.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = pathlib.Path(__file__).with_name("solver_liveness.cpp")


def run(tmp_path):
    binary = tmp_path / "solver_liveness"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
            "-no-pie",
            "-I",
            str(ROOT),
            str(SOURCE),
            "-o",
            str(binary),
        ],
        check=True,
    )
    seed = os.environ.get("MRLANG_LIVENESS_SEED", "173")
    count = os.environ.get("MRLANG_LIVENESS_CASES", "5000")
    result = subprocess.run(
        [str(binary), seed, count], text=True, capture_output=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_solver_liveness(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs g++ and ASan/UBSan")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(run(pathlib.Path(work)))
