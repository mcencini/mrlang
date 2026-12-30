"""CPU probe of the uniform-cost premise of budget::kept (#173/#283).

Not an installed-package or actual peak-memory test. The byte counts are model
inputs; a counterexample demonstrates that even their sum is not bounded for
heterogeneous calls. This diagnostic is not an acceptance test of the old policy.
"""

import pathlib
import random
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = r"""
#include "runtime/common/budget.h"
#include <iostream>
int main() {
  int64_t memory, calls, later, patches, cost, inside, image, weights;
  while (std::cin >> memory >> calls >> later >> patches >> cost >> inside >> image >> weights)
    std::cout << mrlang::budget::kept(memory, calls, later, patches, cost, inside, image, weights) << '\n';
}
"""


def inputs():
    # Two calls, exact count, identical patch count and fixed-cost estimates.
    yield (1100, 4, [100, 200], 50, 10, 20)
    rng = random.Random(926)
    for _ in range(10_000):
        n, p, c = rng.randint(2, 8), rng.randint(1, 12), rng.randint(1, 1000)
        inside, image, weights = (rng.randint(1, 100) for _ in range(3))
        fixed = weights + inside + (n + 16) * image
        memory = fixed + rng.randint(0, n * p * c * 2)
        yield memory, p, [c] * n, inside, image, weights
        yield memory, p, [rng.randint(1, 1000) for _ in range(n)], inside, image, weights


def run():
    cases = list(inputs())
    rows = []
    for memory, p, costs, inside, image, weights in cases:
        # Same later-count arguments as Keeping.grant, for a correct call count.
        rows.extend(
            (memory, len(costs), (len(costs) - done) * p, p, cost, inside, image, weights)
            for done, cost in enumerate(costs, 1)
        )
    with tempfile.TemporaryDirectory() as work:
        source = pathlib.Path(work) / "probe.cpp"
        binary = pathlib.Path(work) / "probe"
        source.write_text(SOURCE)
        subprocess.run(
            ["g++", "-std=c++17", "-O1", "-fsanitize=undefined",
             "-fno-sanitize-recover=all", "-I", str(ROOT), str(source), "-o", str(binary)],
            check=True,
        )
        result = subprocess.run(
            [str(binary)], input="\n".join(" ".join(map(str, row)) for row in rows),
            text=True, capture_output=True, check=True,
        )
    grants = list(map(int, result.stdout.split()))
    assert len(grants) == len(rows)
    at = 0
    counts = [[0, 0], [0, 0]]
    for i, (memory, p, costs, inside, image, weights) in enumerate(cases):
        kept = grants[at : at + len(costs)]
        at += len(costs)
        assert all(0 <= k <= p for k in kept)
        raw = sum(k * c for k, c in zip(kept, costs, strict=True))
        fixed = weights + inside + (len(costs) + 16) * image
        if i == 0:
            print(f"two-call example: {kept=}, {raw=}, {fixed=}, {memory=}")
        else:
            bucket = counts[(i - 1) % 2]
            bucket[0] += raw > memory
            bucket[1] += raw + fixed > memory
    print(f"constant-cost controls: retained-only / retained+fixed violations: {counts[0]}/10000")
    print(f"variable-cost draws: retained-only / retained+fixed violations: {counts[1]}/10000")


if __name__ == "__main__":
    run()
