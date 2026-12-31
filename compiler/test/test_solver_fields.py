"""Cross-check logical node touch extraction independently of solver execution."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_all_node_fields(compiler, tmp_path):
    if not shutil.which(compiler):
        pytest.skip(f"needs {compiler}")
    header = (ROOT / "runtime/common/ops.h").read_text()
    kinds = header.split("enum OpKind : int32_t {")[1].split("};")[0]
    assert list(map(int, re.findall(r"^  [A-Z]+ = (\d+),", kinds, re.M))) == list(
        range(20)
    )
    exe = tmp_path / "fields"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-I.",
            "-Iruntime",
            "compiler/test/solver_fields.cpp",
            "-o",
            exe,
        ],
        cwd=ROOT,
        check=True,
    )
    assert int(subprocess.check_output([exe])) == 20 * 25 * 2048
