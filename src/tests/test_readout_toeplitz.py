"""Exercise the native readout Toeplitz admission and transfer on the host."""

import pathlib
import shutil
import subprocess

import pytest


def test_readout_toeplitz(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs C++")
    here = pathlib.Path(__file__).resolve().parent
    executable = tmp_path / "readout_toeplitz"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-I{here.parents[1] / 'runtime'}",
            str(here / "readout_toeplitz.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
