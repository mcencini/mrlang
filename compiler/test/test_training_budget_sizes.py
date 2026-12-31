"""Exact integer reference for the native training checkpoint budget."""

import pathlib
import random
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX = (1 << 63) - 1
CHECK = r"""
#include "runtime/common/budget.h"
#include <iostream>

int main() {
  int64_t memory, calls, later, patches, cost, inside, image, weights, want;
  int count = 0;
  while (std::cin >> memory >> calls >> later >> patches >> cost >> inside >> image >>
         weights >> want) {
    int64_t got = -1;
    try {
      got = mrlang::budget::kept(memory, calls, later, patches, cost, inside, image,
                                 weights);
    } catch (const std::invalid_argument &) {
    }
    if (got != want) {
      std::cerr << "wrong training budget at case " << count << '\n';
      return 1;
    }
    ++count;
  }
  std::cout << count << '\n';
}
"""


def cases(seed, extreme):
    rng = random.Random(seed)
    if extreme:
        yield (MAX, MAX, 0, MAX, 1, 0, 0, 0)
        yield (MAX, 1, 0, MAX, MAX, 0, 0, 0)
        yield (MAX, 1, 0, MAX, 1, MAX, 1, MAX)
        yield (MAX, MAX - 16, 0, MAX, 0, 0, 1, 0)
        yield (MAX, 0, MAX, MAX, 0, 0, 0, 0)
        yield (MAX, 0, 0, MAX, 0, 0, 0, 0)
        yield (MAX, 0, 0, MAX, MAX, 0, 0, 0)
        yield (-1, 0, 0, MAX, 0, 0, 0, 0)
        yield (-(1 << 63), 1, 0, 1, 0, 1, 1, 1)
        for k in range(1, 8):
            row = [100] + [1] * 7
            row[k] = -1
            yield tuple(row)
        for _ in range(5000):
            yield tuple(
                rng.choice((0, 1, MAX, rng.randrange(MAX + 1), rng.randrange(1 << 32)))
                for _ in range(8)
            )
    else:
        for _ in range(5000):
            yield tuple(rng.randrange(1 << 24) for _ in range(8))
        for _ in range(5000):
            yield (rng.randrange(1 << 40), *(rng.randrange(1 << 12) for _ in range(7)))


def expected(row):
    memory, calls, later, patches, cost, inside, image, weights = row
    if any(v < 0 for v in row[1:]):
        return -1
    fixed = (calls + 16) * image + weights + inside
    most = max(0, memory - fixed) // max(1, cost + cost // 64)
    return min(patches, max(0, most - later))


def run(tmp_path):
    source = tmp_path / "training_budget.cpp"
    binary = tmp_path / "training_budget"
    source.write_text(CHECK)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            str(ROOT),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    rows = [
        row
        for seed in (173, 283, 20261230)
        for extreme in (False, True)
        for row in cases(seed, extreme)
    ]
    result = subprocess.run(
        [str(binary)],
        input="\n".join(" ".join(map(str, (*row, expected(row)))) for row in rows),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == len(rows)
    return len(rows)


def test_training_budget_sizes(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs g++ and UBSan")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(f"{run(pathlib.Path(work))} checks of the training budget passed")
