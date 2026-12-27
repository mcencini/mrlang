"""Compile the native Step slab planner and randomized independent references."""

import pathlib
import shutil
import subprocess

import pytest


def test_native_step_slabs(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs C++")
    here = pathlib.Path(__file__).resolve().parent
    executable = tmp_path / "step_slabs"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            f"-I{here.parents[1] / 'runtime'}",
            str(here / "step_slabs.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
