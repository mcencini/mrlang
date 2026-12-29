"""Checked memory budget estimates, independent of PyTorch and allocations.

The native budget header is compiled with float-to-integer overflow checking.
Exact rational arithmetic is the oracle for small dyadic share cases.
"""

import os
import pathlib
import random
import shutil
import subprocess
import tempfile
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX = (1 << 63) - 1

CHECK = r"""
#include "runtime/common/budget.h"
#include <cstdint>
#include <iostream>
#include <string>

int main() {
  using mrlang::budget::allowed;
  int kind, count = 0;
  int64_t free, own, asked, expected;
  std::string share;
  while (std::cin >> free >> own >> share >> asked >> kind >> expected) {
    double headroom = std::stod(share);
    bool rejected = false;
    try {
      int64_t got = allowed(free, own, headroom, asked);
      if (got < 0 || got > free || (asked >= 0 && got > asked) ||
          (kind == 0 && got != expected)) {
        std::cerr << "wrong budget at case " << count << '\n';
        return 1;
      }
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (rejected != (kind == 1)) {
      std::cerr << "wrong headroom/count validation at case " << count << '\n';
      return 1;
    }
    ++count;
  }
  std::cout << count << '\n';
}
"""


def exact(free, own, share, asked):
    left = Fraction(free)
    most = min(max(left - share * (left + own), left / 2), left * (1 - share))
    wanted = int(most)
    return wanted if asked < 0 else min(wanted, asked)


def cases(seed):
    # Existing schedule policy, including the half-of-free lower headroom
    # allowance, explicit cap, negative sentinel and zero budget.
    yield (1000, 7000, 0.2, -1, 0, 500)
    yield (1000, 7000, 0.2, 100, 0, 100)
    yield (1000, 0, 0.2, -2, 0, 800)
    for free in (0, 1, 2, 31, 2**53 - 1, 2**53 + 1, MAX - 1, MAX):
        for own in (0, MAX):
            for asked in (-1, -(1 << 63), 0, 123, MAX):
                wanted = free if asked < 0 else min(free, asked)
                yield (free, own, 0.0, asked, 0, wanted)
                yield (free, own, 1.0, asked, 0, 0)
    # Large finite inputs need not be rounded to an exact mathematical byte
    # by the double estimator, but they must remain representable and within
    # the explicit and physical budgets.
    for share in (2**-54, 0.125, 0.5, 0.75, 1 - 2**-52):
        for free in (2**53 + 1, MAX - 1, MAX):
            for asked in (-1, 17, MAX):
                yield (free, MAX, share, asked, 2, 0)
    for share in (-0.01, 1.01, float("nan"), float("inf"), -float("inf")):
        yield (1000, 7000, share, -1, 1, 0)
    yield (-1, 0, 0.2, -1, 1, 0)
    yield (1000, -1, 0.2, -1, 1, 0)

    rng = random.Random(seed)
    for _ in range(10000):
        free, own = (rng.randrange(1 << 30) for _ in range(2))
        denominator = 1 << rng.randrange(1, 16)
        share = Fraction(rng.randrange(denominator + 1), denominator)
        asked = rng.choice((-1, 0, rng.randrange(1 << 30)))
        yield (free, own, float(share), asked, 0, exact(free, own, share, asked))


def run(tmp_path):
    source = tmp_path / "budget_sizes.cpp"
    binary = tmp_path / "budget_sizes"
    source.write_text(CHECK)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined,float-cast-overflow",
            "-fno-sanitize-recover=all",
            "-I",
            str(ROOT),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    seed = int(os.environ.get("MRLANG_BUDGET_SEED", "173"))
    rows = [" ".join(map(str, row)) for row in cases(seed)]
    result = subprocess.run(
        [str(binary)],
        input="\n".join(rows),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == len(rows)
    return len(rows)


def test_budget_sizes(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs g++ and UBSan")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(f"{run(pathlib.Path(work))} native budget checks passed under UBSan")
