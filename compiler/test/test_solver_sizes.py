"""Shape cardinalities in the native solver list, without allocating tensors.

The Python integer product is the reference. The actual C++ planner header is
run under UBSan: no wrapped signed products, including in the half-precision
storage size. Run directly as a standalone developer check or with pytest.
"""

import math
import os
import pathlib
import random
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX = (1 << 63) - 1

CHECK = r"""
#include "runtime/common/list.h"
#include <iostream>

using namespace mrlang::list;

int main() {
  int count = 0, rank, kind;
  int64_t expected, half;
  while (std::cin >> rank >> kind >> expected >> half) {
    Shape shape(rank);
    for (auto &extent : shape)
      std::cin >> extent;
    int got = 0;
    try {
      if (entries(shape) != expected || half_entries(shape) != half) {
        std::cerr << "wrong cardinality at case " << count << '\n';
        return 1;
      }
    } catch (const std::invalid_argument &) {
      got = 1;
    } catch (const std::overflow_error &) {
      got = 2;
    }
    if (got != kind) {
      std::cerr << "wrong validation at case " << count << '\n';
      return 1;
    }
    Step step;
    got = 0;
    try {
      step.array(shape);
    } catch (const std::invalid_argument &) {
      got = 1;
    } catch (const std::overflow_error &) {
      got = 2;
    }
    const bool registered = kind ? step.shapes.empty()
                                 : step.shapes == std::vector<Shape>{shape};
    if (got != kind || !registered || step.array({1}) != (kind ? 0 : 1)) {
      std::cerr << "wrong list registration at case " << count << '\n';
      return 1;
    }
    ++count;
  }
  std::cout << count << '\n';
}
"""


def cases(seed):
    rng = random.Random(seed)
    yield from [
        (),
        (1,),
        (0,),
        (MAX,),
        (MAX - 1,),
        (MAX, 1),
        (MAX // 2, 2),
        (MAX // 2 + 1, 2),
        (MAX, 2),
        (MAX, MAX, 0),
        (0, MAX, MAX),
        (MAX, 0, MAX),
        (0, -1),
        (MAX, 2, -1),
        (-1, 0),
        (-(1 << 63),),
        (8, 32, 256, 256, 256),
    ]
    for _ in range(5000):
        dims = [rng.randrange(1 << rng.randrange(64)) for _ in range(rng.randrange(9))]
        if dims and rng.randrange(4) == 0:
            dims[rng.randrange(len(dims))] *= -1
        yield tuple(dims)
        n = rng.randrange(1, MAX + 1)
        quotient = MAX // n
        yield n, quotient
        if quotient < MAX:
            yield n, quotient + 1


def run(tmp_path):
    source = tmp_path / "solver_sizes.cpp"
    binary = tmp_path / "solver_sizes"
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
    seed = int(os.environ.get("MRLANG_SIZE_SEED", "173"))
    rows = []
    for shape in cases(seed):
        product = math.prod(shape)
        kind = 1 if any(s < 0 for s in shape) else 2 if product > MAX else 0
        expected = (-1, -1) if kind else (product, (product + 1) // 2)
        rows.append(" ".join(map(str, (len(shape), kind, *expected, *shape))))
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


def test_solver_sizes(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs g++ and UBSan")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(f"{run(pathlib.Path(work))} native cardinality cases passed under UBSan")
