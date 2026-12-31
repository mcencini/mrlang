"""Check the Lean share and ticket formulas against the CPU runtime."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
CXX = shutil.which("c++") or shutil.which("clang++")
RUNTIME = HERE.parents[1] / "runtime"


@pytest.mark.skipif(not CXX, reason="needs a C++17 compiler")
def test_profile_shares(tmp_path):
    probe = tmp_path / "shares"
    subprocess.run(
        [
            CXX,
            "-std=c++17",
            "-pthread",
            "-I",
            RUNTIME,
            HERE / "profile-shares.cpp",
            "-o",
            probe,
        ],
        check=True,
    )
    subprocess.run([probe], check=True, timeout=30)


def test_ticket_source():
    # A sequential probe alone cannot distinguish atomic fetch-add from
    # a load followed by a store. Pin the counter and reservation site.
    source = (RUNTIME / "cpu/threads.cpp").read_text()
    shares = source.split("class Shares {", 1)[1].split("\n};", 1)[0]
    code = " ".join(line.partition("//")[0].strip() for line in shares.splitlines())
    assert "std::atomic<uint64_t> item{0};" in code
    assert "static constexpr uint64_t PIECES = 8;" in code
    assert "const uint64_t step = (size + PIECES - 1) / PIECES;" in code
    assert code.count("next[k].item") == 2
    assert "if (next[k].item.load(std::memory_order_relaxed) >= size)" in code
    assert (
        "const uint64_t at = next[k].item.fetch_add(step, std::memory_order_relaxed);"
        in code
    )
