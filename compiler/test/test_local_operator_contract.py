"""Small independent local/sparse operator oracle and current native comparison.

Exact complex-integer examples avoid rounding ambiguity. The generic cases
are a future #287/#288 semantic reference, not an implementation of new GPU
passes. The periodic gradient/normal subset runs the actual existing C++
Near/Laplacian helpers from runtime/common/differences.h.
"""

import itertools
import math
import os
import pathlib
import random
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = int(os.environ.get("MRLANG_LOCAL_SEED", "287"))
COMPILER = shutil.which("g++")


def points(shape):
    return list(itertools.product(*(range(n) for n in shape)))


def bound(coord, shape, modes):
    """Three explicitly specified exterior extensions; no implied PDE BC."""
    folded = []
    for i, n, mode in zip(coord, shape, modes, strict=True):
        if mode == "periodic":
            folded.append(i % n)
        elif mode == "clamp":
            folded.append(max(0, min(n - 1, i)))
        elif mode == "zero":
            if not 0 <= i < n:
                return None
            folded.append(i)
        else:
            raise ValueError(f"unknown boundary {mode}")
    return tuple(folded)


def edges(shape, modes, rows, allowed):
    """Denote output rows as edges (row, column, value), keeping duplicates."""
    numbering = {p: i for i, p in enumerate(points(shape))}
    result = []
    for i, (p, terms, enabled) in enumerate(rows):
        if not enabled:
            continue
        for offset, weight in terms:
            q = bound(
                tuple(a + b for a, b in zip(p, offset, strict=True)), shape, modes
            )
            if q is not None and q in allowed:
                result.append((i, numbering[q], weight))
    return result


def direct(shape, modes, rows, allowed, x):
    """Independent written-out gather, not using the edge table."""
    field = dict(zip(points(shape), x, strict=True))
    out = []
    for p, terms, enabled in rows:
        total = 0j
        if enabled:
            for delta, coef in terms:
                q = [i + step for i, step in zip(p, delta, strict=True)]
                valid = True
                for a, (n, mode) in enumerate(zip(shape, modes, strict=True)):
                    if mode == "zero":
                        valid &= q[a] in range(n)
                    elif mode == "periodic":
                        q[a] = q[a] % n
                    elif mode == "clamp":
                        q[a] = 0 if q[a] < 0 else min(q[a], n - 1)
                    else:
                        raise ValueError(mode)
                q = tuple(q)
                if valid and q in allowed:
                    total += coef * field[q]
        out.append(total)
    return out


def apply_edges(entries, x, nrows):
    y = [0j] * nrows
    for i, j, w in entries:
        y[i] += w * x[j]
    return y


def adjoint_edges(entries, y, ncols):
    x = [0j] * ncols
    for i, j, w in entries:
        x[j] += w.conjugate() * y[i]
    return x


def inner(a, b):
    return sum(x.conjugate() * y for x, y in zip(a, b, strict=True))


def dense_adjoint(shape, modes, rows, allowed, y):
    """Columns from direct evaluation of unit inputs; independent scatter."""
    n = math.prod(shape)
    result = []
    for j in range(n):
        basis = [0j] * n
        basis[j] = 1 + 0j
        result.append(inner(direct(shape, modes, rows, allowed, basis), y))
    return result


def small_complex(rng):
    return complex(rng.randrange(-3, 4), rng.randrange(-3, 4))


def random_local(rng):
    shape = tuple(rng.randrange(1, 5) for _ in range(rng.randrange(1, 4)))
    places = points(shape)
    modes = tuple(rng.choice(("periodic", "zero", "clamp")) for _ in shape)
    allowed = {p for p in places if rng.randrange(4)}
    rows = []
    for p in places:
        # Two output channels: independently enabled/masked, with duplicate
        # offsets, arbitrary local coefficients, and exact stored zeros.
        for _ in range(2):
            terms = [
                (tuple(rng.randrange(-2, 3) for _ in shape), small_complex(rng))
                for _ in range(4)
            ]
            terms.append(terms[0])
            rows.append((p, terms, bool(rng.randrange(4))))
    x = [small_complex(rng) for _ in places]
    y = [small_complex(rng) for _ in rows]
    return shape, modes, rows, allowed, x, y


def gradient_rows(shape, axes, scales):
    zero = (0,) * len(shape)
    return [
        (
            p,
            [(tuple(int(k == a) for k in range(len(shape))), s), (zero, -s)],
            True,
        )
        for a, s in zip(axes, scales, strict=True)
        for p in points(shape)
    ]


NATIVE = r"""
#include "runtime/common/differences.h"
#include <iostream>
#include <vector>

using namespace mrlang_solvers;

template <int D> void examine(const Grid &grid, const std::vector<cx> &x) {
  Laplacian<D> lap{};
  lap.x = x.data();
  for (int k = 0; k < D; ++k)
    lap.times[k] = real(grid.times[k]);
  for (int k = 0; k < D; ++k) {
    for (int64_t i = 0; i < int64_t(x.size()); ++i) {
      Near<D> near;
      near.set(k, i / grid.stride[k] % grid.size[k], grid);
      cx found = near.step(x.data(), i, k);
      std::cout << found.x << ' ' << found.y << ' ';
    }
  }
  for (int64_t i = 0; i < int64_t(x.size()); ++i) {
    Near<D> near;
    for (int k = 0; k < D; ++k)
      near.set(k, i / grid.stride[k] % grid.size[k], grid);
    cx found = lap(i, near);
    std::cout << found.x << ' ' << found.y << ' ';
  }
  std::cout << '\n';
}

int main() {
  int n, rank;
  while (std::cin >> n >> rank) {
    Grid grid{};
    grid.rank = rank;
    for (int k = 0; k < rank; ++k) {
      std::cin >> grid.size[k] >> grid.stride[k] >> grid.scale[k];
      grid.times[k] = grid.scale[k] * grid.scale[k];
    }
    std::vector<cx> x(n);
    for (auto &v : x)
      std::cin >> v.x >> v.y;
    switch (rank) {
      case 1: examine<1>(grid, x); break;
      case 2: examine<2>(grid, x); break;
      case 3: examine<3>(grid, x); break;
      case 4: examine<4>(grid, x); break;
      default: return 1;
    }
  }
}
"""


class LocalOperatorContract(unittest.TestCase):
    def test_duplicates_boundaries_masks_and_adjoint(self):
        rng = random.Random(SEED)
        for _ in range(128):
            shape, modes, rows, allowed, x, y = random_local(rng)
            entries = edges(shape, modes, rows, allowed)
            forward = direct(shape, modes, rows, allowed, x)
            self.assertEqual(apply_edges(entries, x, len(rows)), forward)
            back = adjoint_edges(entries, y, len(x))
            self.assertEqual(back, dense_adjoint(shape, modes, rows, allowed, y))
            self.assertEqual(inner(forward, y), inner(x, back))

            # A tile owns its rows, not their source columns. Merge adjoints
            # by adding contributions, never overwriting halo/shared columns.
            tile0 = [e for e in entries if e[0] % 2 == 0]
            tile1 = [e for e in entries if e[0] % 2 == 1]
            split = [
                a + b
                for a, b in zip(
                    adjoint_edges(tile0, y, len(x)),
                    adjoint_edges(tile1, y, len(x)),
                    strict=True,
                )
            ]
            self.assertEqual(split, back)

            # Positive weights define a positive semidefinite normal, not
            # necessarily positive definite (mask, cancellation, nullspace).
            weights = [rng.randrange(4) for _ in rows]
            weighted = [w * f for w, f in zip(weights, forward, strict=True)]
            normal = adjoint_edges(entries, weighted, len(x))
            energy = sum(
                w * (f.real**2 + f.imag**2)
                for w, f in zip(weights, forward, strict=True)
            )
            self.assertEqual(inner(x, normal), energy)

    def test_degenerate_periodic_and_clamp_aliases(self):
        # Distinct offset records may refer to exactly the same column.
        shape = (1, 2)
        allowed = set(points(shape))
        p = (0, 0)
        rows = [(p, [((1, -1), 2), ((-1, 1), -2)], True)]
        same = edges(shape, ("periodic", "periodic"), rows, allowed)
        self.assertEqual(same, [(0, 1, 2), (0, 1, -2)])
        self.assertEqual(apply_edges(same, [3j, 1j], 1), [0j])
        different = edges(shape, ("clamp", "clamp"), rows, allowed)
        self.assertEqual(different, [(0, 0, 2), (0, 1, -2)])
        self.assertEqual(apply_edges(different, [3j, 1j], 1), [4j])

    @unittest.skipUnless(COMPILER and os.name == "posix", "requires POSIX g++")
    def test_existing_periodic_native_gradient_and_normal(self):
        rng = random.Random(SEED)
        inputs = []
        expected = []
        # Every rank, size-one and size-two axis; not only full axis sets.
        for _ in range(128):
            shape = tuple(rng.randrange(1, 5) for _ in range(rng.randrange(1, 5)))
            axes = sorted(
                rng.sample(range(len(shape)), rng.randrange(1, len(shape) + 1))
            )
            scales = [rng.choice((-3, -1, 0, 1, 2)) for _ in axes]
            x = [small_complex(rng) for _ in points(shape)]
            rows = gradient_rows(shape, axes, scales)
            modes = ("periodic",) * len(shape)
            allowed = set(points(shape))
            grad = direct(shape, modes, rows, allowed, x)
            normal = dense_adjoint(shape, modes, rows, allowed, grad)
            expected.append(grad + normal)
            grid = []
            for axis, scale in zip(axes, scales, strict=True):
                grid.extend((shape[axis], math.prod(shape[axis + 1 :]), scale))
            values = [part for z in x for part in (z.real, z.imag)]
            inputs.append(" ".join(map(str, (len(x), len(axes), *grid, *values))))

        with tempfile.TemporaryDirectory() as work:
            folder = pathlib.Path(work)
            source, binary = folder / "local.cpp", folder / "local"
            source.write_text(NATIVE)
            subprocess.run(
                [
                    COMPILER,
                    "-std=c++17",
                    "-O2",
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
            output = subprocess.run(
                [str(binary)],
                input="\n".join(inputs) + "\n",
                text=True,
                capture_output=True,
                check=True,
            ).stdout
        for line, want in zip(output.splitlines(), expected, strict=True):
            numbers = list(map(float, line.split()))
            got = [
                complex(a, b)
                for a, b in zip(numbers[::2], numbers[1::2], strict=True)
            ]
            self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
