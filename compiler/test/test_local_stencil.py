"""Check compiler stencil reach against the independent #287 contract."""

import itertools
import pathlib
import random
import subprocess
import tempfile
import unittest

from test_local_operator_contract import (
    COMPILER,
    ROOT,
    SEED,
    adjoint_edges,
    apply_edges,
    bound,
    dense_adjoint,
    direct,
    points,
    small_complex,
)

MODES = ("zero", "periodic", "clamp")


def expand(line, rank):
    fields = iter(map(int, line.split()))
    for term in fields:
        channel = next(fields)
        axes = []
        for _ in range(rank):
            axis = []
            for _ in range(next(fields)):
                axis.extend(range(next(fields), next(fields) + 1))
            axes.append(axis)
        for point in itertools.product(*axes):
            yield term, channel, point


@unittest.skipUnless(COMPILER, "requires g++")
class TestStencil(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.binary = pathlib.Path(work.name) / "stencil"
        subprocess.run(
            [
                COMPILER,
                "-std=c++17",
                "-O1",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
                "-I",
                ROOT / "compiler/include",
                pathlib.Path(__file__).with_name("local_stencil.cpp"),
                "-o",
                cls.binary,
            ],
            check=True,
        )

    def test_reach(self):
        rng = random.Random(SEED)
        for shape in [(1,), (2,), (5,), (3, 4), (2, 1, 3)]:
            for modes in itertools.product(MODES, repeat=len(shape)):
                with self.subTest(shape=shape, modes=modes, seed=SEED):
                    self.check_case(shape, modes, rng)

    def check_case(self, shape, modes, rng):
        grid = points(shape)
        index = {p: i for i, p in enumerate(grid)}
        n = len(grid)
        # Repeated offsets, shared slots, two inputs and three outputs.
        terms = [(0, 0, 0, (1,) * len(shape))] * 2
        for o, i in itertools.product(range(3), range(2)):
            for radius in (1, 13):
                terms.append(
                    (
                        o,
                        i,
                        rng.randrange(3),
                        tuple(rng.randint(-radius, radius) for _ in shape),
                    )
                )
        weights = [[small_complex(rng) for _ in grid] for _ in range(3)]
        header = [
            len(shape),
            2,
            3,
            3,
            len(terms),
            *shape,
            *(MODES.index(m) for m in modes),
        ]
        for o, i, slot, delta in terms:
            header.extend([o, i, slot, *delta])
        queries = []
        for adj, channels in enumerate((3, 2)):
            for c in range(channels):
                for p in grid:
                    queries.append((adj, c, p, p))
                for _ in range(4):
                    low = rng.choice(grid)
                    high = tuple(
                        rng.randrange(a, b) for a, b in zip(low, shape, strict=True)
                    )
                    if low != high:
                        queries.append((adj, c, low, high))
        data = []
        for adj, c, low, high in queries:
            limits = list(itertools.chain.from_iterable(zip(low, high, strict=True)))
            data.append(" ".join(map(str, [*header, adj, c, *limits])))
        result = subprocess.run(
            [self.binary],
            input="\n".join(data) + "\n",
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        tables = [[], []]
        allowed = {p for p in grid if rng.randrange(4)}
        for (adj, c, low, high), line in zip(
            queries, result.stdout.splitlines(), strict=True
        ):
            actual = list(expand(line, len(shape)))
            expected = set()
            for t, (o, i, _slot, delta) in enumerate(terms):
                if (i if adj else o) != c:
                    continue
                for p in grid:
                    q = bound(
                        tuple(a + b for a, b in zip(p, delta, strict=True)),
                        shape,
                        modes,
                    )
                    if q is None:
                        continue
                    target = q if adj else p
                    if all(
                        a <= v <= b for a, v, b in zip(low, target, high, strict=True)
                    ):
                        expected.add((t, o, p) if adj else (t, i, q))
            self.assertCountEqual(actual, expected)
            # Only singleton queries describe multiplicity.
            if low == high:
                for t, _channel, source in actual:
                    o, i, slot, _ = terms[t]
                    p, q = (source, low) if adj else (low, source)
                    if q in allowed:
                        tables[adj].append(
                            (
                                o * n + index[p],
                                i * n + index[q],
                                weights[slot][index[p]],
                            )
                        )
        x = [small_complex(rng) for _ in range(2 * n)]
        y = [small_complex(rng) for _ in range(3 * n)]
        forward = [0j] * (3 * n)
        adjoint = [0j] * (2 * n)
        for o, i in itertools.product(range(3), range(2)):
            rows = [
                (
                    p,
                    [(d, weights[s][r]) for a, b, s, d in terms if (a, b) == (o, i)],
                    True,
                )
                for r, p in enumerate(grid)
            ]
            for k, v in enumerate(
                direct(shape, modes, rows, allowed, x[i * n : (i + 1) * n])
            ):
                forward[o * n + k] += v
            for k, v in enumerate(
                dense_adjoint(shape, modes, rows, allowed, y[o * n : (o + 1) * n])
            ):
                adjoint[i * n + k] += v
        self.assertEqual(apply_edges(tables[0], x, 3 * n), forward)
        self.assertEqual(adjoint_edges(tables[1], y, 2 * n), adjoint)


if __name__ == "__main__":
    unittest.main()
