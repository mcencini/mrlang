"""Small independent local/sparse operator oracle and current native comparison.

Exact dyadic complex examples avoid rounding ambiguity. The generic cases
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


def face_gradient(shape, periodic, active, scales):
    """One row per positive face. Omit flux if either endpoint is absent."""
    modes = tuple(
        "periodic" if axis in periodic else "zero" for axis in range(len(shape))
    )
    rows = []
    for p, terms, _ in gradient_rows(shape, range(len(shape)), scales):
        delta, _ = terms[0]
        q = bound(tuple(i + d for i, d in zip(p, delta, strict=True)), shape, modes)
        rows.append((p, terms, p in active and q in active))
    return edges(shape, modes, rows, active)


def flux_at(shape, periodic, active, scales, field, weights, cubic, owned):
    """Independent two-sided gather with weight indexed by the positive face owner."""
    result = {}
    for p in owned:
        total = 0j
        if p in active:
            for a, scale in enumerate(scales):
                for sign in (-1, 1):
                    coord = list(p)
                    coord[a] += sign
                    if a in periodic:
                        coord[a] %= shape[a]
                    q = tuple(coord)
                    if q not in active:
                        continue
                    w = weights[a, p if sign > 0 else q]
                    d = scale * (field[p] - field[q])
                    if cubic:
                        w += d.real**2 + d.imag**2
                    total += scale * w * d
        result[p] = total
    return result


def flux_jvp(entries, x, dx, weights, dw, cubic):
    """Real directional derivative of D.H ((w + |Dx|^2) Dx) or D.H w Dx."""
    d = apply_edges(entries, x, len(weights))
    tangent = apply_edges(entries, dx, len(weights))
    flux = []
    for g, dg, w, step in zip(d, tangent, weights, dw, strict=True):
        if cubic:
            w += (g.conjugate() * g).real
            step += 2 * (g.conjugate() * dg).real
        flux.append(w * dg + step * g)
    return adjoint_edges(entries, flux, len(x))


def reach(entries, owned):
    """One D.H D step, from requested output columns back to input columns."""
    rows = {i for i, j, _ in entries if j in owned}
    return {j for i, j, _ in entries if i in rows}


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

    def test_masked_flux_and_joint_linearization(self):
        rng = random.Random(SEED)
        for rank, cubic in itertools.product((2, 3), (False, True)):
            for _ in range(32):
                self.check_flux(rng, rank, cubic)

    def check_flux(self, rng, rank, cubic):
        shape = tuple(rng.randrange(1, 6) for _ in range(rank))
        grid = points(shape)
        periodic = {a for a in range(rank) if rng.randrange(2)}
        scales = [rng.choice((0.5, 1, 2)) for _ in shape]
        active = {p for p in grid if rng.randrange(4)}
        entries = face_gradient(shape, periodic, active, scales)
        faces = list(itertools.product(range(rank), grid))
        w = [rng.randrange(4) for _ in faces]
        dw = [rng.randrange(-2, 3) for _ in faces]
        x, dx, y = ([small_complex(rng) for _ in grid] for _ in range(3))

        def direct_flux(t):
            field = {p: v + t * dv for p, v, dv in zip(grid, x, dx, strict=True)}
            weights = {f: v + t * dv for f, v, dv in zip(faces, w, dw, strict=True)}
            return list(
                flux_at(
                    shape, periodic, active, scales, field, weights, cubic, grid
                ).values()
            )

        d = apply_edges(entries, x, len(w))
        flux = [
            (v + ((g.conjugate() * g).real if cubic else 0)) * g
            for v, g in zip(w, d, strict=True)
        ]
        result = adjoint_edges(entries, flux, len(x))
        self.assertEqual(result, direct_flux(0))
        self.assertEqual(sum(result), 0)
        self.assertGreaterEqual(inner(x, result).real, 0)
        # The joint perturbation is at most cubic. The centered
        # five-point derivative therefore has no truncation error.
        tangent = flux_jvp(entries, x, dx, w, dw, cubic)
        samples = [direct_flux(t) for t in (-2, -1, 1, 2)]
        self.assertEqual(
            tangent,
            [
                (a - 8 * b + 8 * c - d2) / 12
                for a, b, c, d2 in zip(*samples, strict=True)
            ],
        )
        # State derivative is self-adjoint over the reals. The
        # coefficient cotangent must be real even for complex fields.
        back = flux_jvp(entries, x, y, w, [0] * len(w), cubic)
        dy = apply_edges(entries, y, len(w))
        grad = [(g.conjugate() * h).real for g, h in zip(d, dy, strict=True)]
        self.assertEqual(inner(y, tangent).real, inner(back, dx).real + inner(grad, dw))

    def test_face_weights_are_not_a_pointwise_multiplier(self):
        grid = points((1, 3))
        active = set(grid)
        entries = face_gradient((1, 3), set(), active, [1, 1])
        x = [0, 1, 2]
        d = apply_edges(entries, x, 6)
        weights = [0, 0, 0, 1, 3, 7]
        weighted = [a * b for a, b in zip(weights, d, strict=True)]
        self.assertEqual(adjoint_edges(entries, weighted, 3), [-1, -2, 3])
        # Every pointwise multiple of the unweighted normal is zero here.
        self.assertEqual(adjoint_edges(entries, d, 3)[1], 0)
        # Removing the middle voxel closes both faces. Zero-filling it
        # while leaving those faces open would still penalize its neighbours.
        masked = face_gradient((1, 3), set(), active - {grid[1]}, [1, 1])
        self.assertEqual(masked, [])
        # Two distinct periodic faces connect the same pair on a short axis.
        tiny = face_gradient((2,), {0}, {(0,), (1,)}, [1])
        self.assertEqual(apply_edges(tiny, [0, 1], 2), [1, -1])
        self.assertEqual(adjoint_edges(tiny, [1, -3], 2), [-4, 4])
        # A trainable zero still has a coefficient derivative.
        self.assertEqual(
            flux_jvp(tiny, [0, 1j], [0, 0], [0, 0], [1, 0], False), [-1j, 1j]
        )

    def test_two_step_halo_and_owner_accumulation(self):
        shape = (5, 3)
        grid = points(shape)
        active = set(grid) - {(1, 1)}
        periodic, scales = {0}, [2, 1]
        entries = face_gradient(shape, periodic, active, scales)
        weights = {(a, p): 1 + sum(p) + a for a in range(2) for p in grid}
        field = {p: complex(i, i % 3) for i, p in enumerate(grid)}

        def step(values, owned):
            return flux_at(
                shape, periodic, active, scales, values, weights, False, owned
            )

        one = step(field, grid)
        two = step(one, grid)
        tiled = {}
        merged = [0j] * len(grid)
        for axis_index in range(shape[0]):
            owned = {i for i, p in enumerate(grid) if p[0] == axis_index}
            middle = reach(entries, owned)
            sources = reach(entries, middle)
            if axis_index == 0:
                self.assertIn(grid.index((4, 0)), middle)
                self.assertIn(grid.index((3, 0)), sources - middle)
                self.assertNotIn(grid.index((1, 1)), sources)
                with self.assertRaises(KeyError):
                    step(
                        {grid[i]: field[grid[i]] for i in middle},
                        [grid[i] for i in middle],
                    )
            # Only the gathered two-step input halo is available to this tile.
            local = {grid[i]: field[grid[i]] for i in sources}
            inside = step(local, [grid[i] for i in middle])
            tiled.update(step(inside, [grid[i] for i in owned]))
            # Partition D by positive-face owner and add both endpoint
            # contributions, including remote columns of the transpose.
            part = [e for e in entries if e[0] % len(grid) in owned]
            diff = apply_edges(part, list(field.values()), len(weights))
            flux = [w * d for w, d in zip(weights.values(), diff, strict=True)]
            for j, v in enumerate(adjoint_edges(part, flux, len(grid))):
                merged[j] += v
        self.assertEqual(tiled, two)
        self.assertEqual(merged, list(one.values()))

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
                complex(a, b) for a, b in zip(numbers[::2], numbers[1::2], strict=True)
            ]
            self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
