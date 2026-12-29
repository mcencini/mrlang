"""The passes of finite differences that write into the sums behind them, on small grids
without PyTorch or a card: see ``sums_in_passes.cpp``."""

import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not shutil.which("g++"), reason="needs g++ and its sanitizers")
def test_sums_in_passes(tmp_path):
    binary = tmp_path / "sums_in_passes"
    flags = "-std=c++20 -O1 -fsanitize=address,undefined -fno-sanitize-recover=all"
    source = pathlib.Path(__file__).with_name("sums_in_passes.cpp")
    subprocess.run(
        ["g++", *flags.split(), "-I", ROOT, source, "-o", binary], check=True
    )
    done = subprocess.run([binary], text=True, capture_output=True, check=False)
    assert done.returncode == 0, done.stderr
