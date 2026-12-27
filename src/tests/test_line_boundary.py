"""The shared C++ arithmetic and memory guards of a dense pass boundary."""

import pathlib
import shutil
import subprocess

import pytest


def test_dense_line_boundary(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs C++")
    here = pathlib.Path(__file__).resolve().parent
    executable = tmp_path / "line_boundary"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            f"-I{here.parents[1] / 'runtime'}",
            str(here / "line_boundary.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
