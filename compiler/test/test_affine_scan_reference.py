"""Ordered affine recurrence reference for #256 (not a scan implementation).

Exact rational examples test composition and derivatives independently of the
compiler. A standalone C++ probe checks the existing repeated-period primitive
against an independent double-precision sequential physical reference.
"""

import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[2]


def plus(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def matvec(a, x):
    return tuple(sum(v * w for v, w in zip(row, x, strict=True)) for row in a)


def matmul(a, b):
    columns = tuple(zip(*b, strict=True))
    return tuple(matvec(columns, row) for row in a)


def matadd(a, b):
    return tuple(plus(x, y) for x, y in zip(a, b, strict=True))


def zero(n):
    return ((0,) * n,) * n, (0,) * n


def identity(n, directions):
    linear = tuple(tuple(int(i == j) for j in range(n)) for i in range(n))
    return ((linear, (0,) * n),) + (zero(n),) * directions


def combine(early, late):
    """Apply early, THEN late; each jet holds (A,b), then its derivatives."""
    a, b = early[0]
    c, d = late[0]
    product = [(matmul(c, a), plus(matvec(c, b), d))]
    for (da, db), (dc, dd) in zip(early[1:], late[1:], strict=True):
        product.append(
            (
                matadd(matmul(dc, a), matmul(c, da)),
                plus(plus(matvec(dc, b), matvec(c, db)), dd),
            )
        )
    return tuple(product)


def apply(jet, state):
    a, b = jet[0]
    return (plus(matvec(a, state[0]), b),) + tuple(
        plus(plus(matvec(a, dx), matvec(da, state[0])), db)
        for (da, db), dx in zip(jet[1:], state[1:], strict=True)
    )


@dataclass
class Tree:
    size: int
    product: tuple
    left: object = None
    right: object = None


def build(steps, unit):
    if not steps:
        return Tree(0, unit)
    if len(steps) == 1:
        return Tree(1, steps[0])
    mid = len(steps) // 2
    left, right = build(steps[:mid], unit), build(steps[mid:], unit)
    return Tree(len(steps), combine(left.product, right.product), left, right)


def prefix(tree, count, unit):
    if count == 0:
        return unit
    if count == tree.size:
        return tree.product
    if count <= tree.left.size:
        return prefix(tree.left, count, unit)
    return combine(tree.left.product, prefix(tree.right, count - tree.left.size, unit))


def all_prefixes(tree, before):
    """Ordered down-sweep, including the empty and final prefix."""
    if tree.size == 0:
        return (before,)
    if tree.size == 1:
        return before, combine(before, tree.product)
    left = all_prefixes(tree.left, before)
    right = all_prefixes(tree.right, combine(before, tree.left.product))
    return left[:-1] + right


def sequential(steps, state):
    """State-space oracle: never composes transitions or derivatives of maps."""
    x, *dx = state
    found = [state]
    for step in steps:
        a, b = step[0]
        next_x = tuple(
            sum(a[i][j] * x[j] for j in range(len(x))) + b[i] for i in range(len(x))
        )
        next_dx = []
        for (da, db), tangent in zip(step[1:], dx, strict=True):
            next_dx.append(
                tuple(
                    sum(a[i][j] * tangent[j] + da[i][j] * x[j] for j in range(len(x)))
                    + db[i]
                    for i in range(len(x))
                )
            )
        x, dx = next_x, next_dx
        found.append((x, *dx))
    return found


def perturbed(steps, state, direction, h):
    """Independent value-only evaluation at a displaced scalar parameter."""
    x = plus(state[0], tuple(h * v for v in state[direction + 1]))
    for jet in steps:
        a, b = jet[0]
        da, db = jet[direction + 1]
        x = tuple(
            sum((a[i][j] + h * da[i][j]) * x[j] for j in range(len(x)))
            + b[i]
            + h * db[i]
            for i in range(len(x))
        )
    return x


def random_case(rng, n, length):
    def number():
        return Fraction(rng.randrange(-4, 5), 4)

    def vector():
        return tuple(number() for _ in range(n))

    def matrix():
        return tuple(vector() for _ in range(n))

    def jet():
        return tuple((matrix(), vector()) for _ in range(3))

    return tuple(jet() for _ in range(length)), tuple(vector() for _ in range(3))


def test_exact_ordered_affine_scan():
    rng = random.Random(int(os.environ.get("MRLANG_SCAN_SEED", "256")))
    for trial in range(80):
        n = 2 + trial % 2
        steps, start = random_case(rng, n, (0, 1, 2, 3, 5, 9, 17)[trial % 7])
        unit = identity(n, 2)
        tree = build(steps, unit)
        direct = sequential(steps, start)
        assert tuple(apply(p, start) for p in all_prefixes(tree, unit)) == tuple(direct)
        position = rng.randrange(len(steps) + 1)
        wanted = (len(steps), position, 0, position)
        for count in wanted:
            assert apply(prefix(tree, count, unit), start) == direct[count]
        assert apply(tree.product, start) == direct[-1]
        assert combine(unit, tree.product) == tree.product
        assert combine(tree.product, unit) == tree.product

        # Chunk boundaries do not change the ordered map, including odd chunks.
        split = len(steps) // 3
        a, b = build(steps[:split], unit), build(steps[split:], unit)
        assert combine(a.product, b.product) == tree.product
        for segment in (steps[:split], steps[split:]):
            # Independent segment resets to its declared initial state.
            segment_start = random_case(rng, n, 0)[1]
            end = sequential(segment, segment_start)[-1]
            assert apply(build(segment, unit).product, segment_start) == end

        if len(steps) >= 3:
            a, b, c = steps[:3]
            assert combine(combine(a, b), c) == combine(a, combine(b, c))
            # Repeated period and binary reduction agree exactly with propagation.
            end = sequential(steps * 3, start)[-1]
            assert apply(build(steps * 3, unit).product, start) == end

        # A first derivative through independent value-only parameter shifts.
        # For affine input coefficients the central difference is exact up to
        # higher odd powers of h, not necessarily exactly the tangent.
        for direction in range(2):
            h = Fraction(1, 1 << 20)
            lo, hi = (perturbed(steps, start, direction, sign * h) for sign in (-1, 1))
            tangent = direct[-1][direction + 1]
            error = max(
                abs((y - x) / (2 * h) - d)
                for x, y, d in zip(lo, hi, tangent, strict=True)
            )
            scale = max(Fraction(1), *(abs(d) for d in tangent))
            assert error < scale * Fraction(1, 10**6)

    # A specific pair of noncommuting maps: translate x then shear y.
    a = ((((1, 0), (0, 1)), (1, 0)),)
    b = ((((1, 0), (1, 1)), (0, 0)),)
    assert apply(combine(a, b), ((0, 0),)) == ((1, 1),)
    assert apply(combine(b, a), ((0, 0),)) == ((1, 0),)


def test_exact_affine_period_fixed_point():
    """For an invertible I-A, initialization and its tangent solve the same map."""
    q = Fraction(1, 4)
    one = ((((q, q), (0, q)), (q, 2 * q)), (((q, 0), (0, 0)), (0, q)))
    two = ((((2 * q, 0), (q, q)), (0, q)), (((0, q), (0, 0)), (q, 0)))
    (a, b), (da, db) = combine(one, two)

    def solve(rhs):
        left = ((1 - a[0][0], -a[0][1]), (-a[1][0], 1 - a[1][1]))
        det = left[0][0] * left[1][1] - left[0][1] * left[1][0]
        return (
            (rhs[0] * left[1][1] - rhs[1] * left[0][1]) / det,
            (left[0][0] * rhs[1] - left[1][0] * rhs[0]) / det,
        )

    x = solve(b)
    dx = solve(plus(matvec(da, x), db))
    assert sequential((one, two), (x, dx))[-1] == (x, dx)


# Actual-source probe: only Voxel::run (the existing repeated-block path),
# using its normal CPU vector number type and unmapped rotations. It does not
# implement or exercise a compiler scan, nor mock the magnetization primitive.
PROBE = r"""
#include "runtime/repeats.h"
#include <iomanip>
#include <iostream>
#include <vector>

using namespace mrlang_repeats;
struct Unmapped {};
int main() {
  int trials;
  std::cin >> trials;
  std::cout << std::setprecision(9);
  for (int trial = 0; trial < trials; ++trial) {
    Problem p{};
    float t[TISSUES];
    std::cin >> p.rows >> p.start >> p.period >> p.repeats >> p.lapses
             >> p.wrt[0] >> p.wrt[1] >> p.wrt[2];
    for (float &v : t) std::cin >> v;
    p.row_width = 6; p.value_width = 9; p.time_width = 2;
    std::vector<int32_t> ints(6*p.rows);
    std::vector<float> vals(9*p.rows), rotations(9*p.rows), times;
    int64_t samples = 0;
    for (int64_t i = 0; i < p.rows; ++i) {
      auto *iv = ints.data() + 6*i;
      auto *fv = vals.data() + 9*i;
      int sample;
      float delay, lapse;
      std::cin >> iv[0] >> iv[1] >> fv[0] >> fv[2] >> fv[7]
               >> sample >> delay >> lapse;
      for (int k = 0; k < 9; ++k) std::cin >> rotations[9*i+k];
      iv[4] = int32_t(samples);
      if (sample) {
        times.push_back(delay); times.push_back(lapse); ++samples;
        if (i >= p.start && i < p.start + p.period) ++p.sampled;
      }
      iv[2] = int32_t(samples);
    }
    p.row_ints = ints.data(); p.row_values = vals.data();
    p.sample_times = times.data(); p.rotations = rotations.data();
    p.tissue[B0] = &t[B0];
    Lanes lanes[TISSUES]{};
    for (int k = 0; k < TISSUES; ++k)
      for (int l = 0; l < mrlang::LANES; ++l) lanes[k][l] = t[k];
    Voxel<Lanes, 3, false, Unmapped> voxel(p);
    voxel.set(lanes);
    std::cout << samples << '\n';
    voxel.template run<4>(rotations.data(), [&](int64_t j, const Lanes (&s)[4][2]) {
      std::cout << j;
      for (int d = 0; d < 4; ++d)
        for (int a = 0; a < 2; ++a) std::cout << ' ' << s[d][a][0];
      std::cout << '\n';
    });
  }
}
"""


def rounded(x):
    """Inputs consumed as binary32 by the native repeat path."""
    return struct.unpack("f", struct.pack("f", x))[0]


def rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        matrix = (1, 0, 0, 0, c, -s, 0, s, c)
    elif axis == 1:
        matrix = (c, 0, s, 0, 1, 0, -s, 0, c)
    else:
        matrix = (c, -s, 0, s, c, 0, 0, 0, 1)
    return tuple(rounded(v) for v in matrix)


def row(rng, sampled):
    flag = rng.choice((0, 0, 0, 4, 4 | 32, 16))
    shift = rng.choice((0, 0, 0, 1))
    return (
        flag,
        shift,
        rounded(rng.uniform(0.0, 0.02)),
        rounded(rng.uniform(-1, 1)),
        rounded(rng.uniform(-0.02, 0.02)),
        int(sampled),
        rounded(rng.uniform(0, 0.01)),
        rounded(rng.uniform(-0.01, 0.01)),
        rotation(rng.randrange(3), rng.uniform(-2, 2)),
    )


def physical(rows, tissue, lapses):
    """Independent FP64 direct spin traversal, including non-destructive samples.

    Uses no native constants, row transition composition, or derivative code.
    Row matrices are given (the probe does not test pulse-table construction).
    """
    t1, t2, _, b0, efficiency = tissue
    x, y, z = 0.0, 0.0, 1.0
    signal = []
    for flags, shift, wait, fixed, wound, sampled, delay, lapse, r in rows:
        if flags & 16 or shift:
            x = y = 0.0
        e1, e2 = math.exp(-1000 * wait / t1), math.exp(-1000 * wait / t2)
        x, y, z = e2 * x, e2 * y, 1 + e1 * (z - 1)
        if not lapses:
            ph = -2 * math.pi * b0 * wound
            c, s = math.cos(ph), math.sin(ph)
            x, y = c * x - s * y, s * x + c * y
        if flags & 4:
            z *= fixed * (efficiency if flags & 32 else 1)
        else:
            x, y, z = tuple(
                r[3 * i] * x + r[3 * i + 1] * y + r[3 * i + 2] * z for i in range(3)
            )
        if sampled:
            phase = -2 * math.pi * b0 * (lapse if lapses else delay)
            signal.append(
                complex(x, y)
                * math.exp(-1000 * delay / t2)
                * complex(math.cos(phase), math.sin(phase))
            )
    return signal


def native_cases(seed):
    rng = random.Random(seed)
    for trial in range(64):
        repeats = (1, 2, 5, 17, 47)[trial % 5]
        start, period, tail = trial % 3, 3 + trial % 2, trial % 4
        opening = [row(rng, k % 2 == 0) for k in range(start)]
        block = [row(rng, k != 1) for k in range(period)]
        ending = [row(rng, k % 2 == 0) for k in range(tail)]
        rows = opening + block * repeats + ending
        tissue = tuple(
            rounded(v)
            for v in (
                rng.uniform(300, 1800),
                rng.uniform(20, 200),
                1.0,
                rng.uniform(-90, 90),
                rng.uniform(0.5, 1.0),
            )
        )
        wrt = (0, 1, 3) if trial % 2 else (0, 4, 3)
        yield rows, start, period, repeats, trial % 2, wrt, tissue


def run_native(tmp_path):
    source, binary = tmp_path / "scan_probe.cpp", tmp_path / "scan_probe"
    source.write_text(PROBE)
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
    cases = list(native_cases(int(os.environ.get("MRLANG_SCAN_SEED", "256"))))
    inputs = [str(len(cases))]
    for rows, start, period, repeats, lapses, wrt, tissue in cases:
        header = (len(rows), start, period, repeats, lapses, *wrt, *tissue)
        inputs.append(" ".join(map(str, header)))
        for *values, r in rows:
            inputs.append(" ".join(map(str, (*values, *r))))
    result = subprocess.run(
        [str(binary)],
        input="\n".join(inputs),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = iter(result.stdout.splitlines())
    checks = 0
    worst = 0.0
    for rows, _, _, _, lapses, wrt, tissue in cases:
        signal = physical(rows, tissue, lapses)
        expected = [signal]
        for direction in wrt:
            # Relative scalar steps; reference is an independent FP64 traversal.
            h = max(abs(tissue[direction]), 1) * 1e-5
            displaced = []
            for sign in (-1, 1):
                t = list(tissue)
                t[direction] += sign * h
                displaced.append(physical(rows, t, lapses))
            lo, hi = displaced
            expected.append([(y - x) / (2 * h) for x, y in zip(lo, hi, strict=True)])
        assert int(next(lines)) == len(signal)
        for j in range(len(signal)):
            words = next(lines).split()
            assert int(words[0]) == j
            values = list(map(float, words[1:]))
            assert len(values) == 8
            for d, (re, im) in enumerate(zip(values[::2], values[1::2], strict=True)):
                # Normalize derivative components by their parameter scale, so
                # small T1 derivatives are not hidden by a signal-scale floor.
                scale = 1 if d == 0 else max(abs(tissue[wrt[d - 1]]), 1)
                error = abs(complex(re, im) - expected[d][j]) * scale
                worst = max(worst, error)
                assert error < 2e-5, (j, d, error, expected[d][j], re, im)
                checks += 1
    assert next(lines, None) is None
    return checks, worst


def test_native_repeated_period(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs g++ and UBSan")
    run_native(tmp_path)


if __name__ == "__main__":
    test_exact_ordered_affine_scan()
    test_exact_affine_period_fixed_point()
    print("80 exact ordered affine scan cases passed")
    with tempfile.TemporaryDirectory() as work:
        checks, worst = run_native(pathlib.Path(work))
        print(f"{checks} native sample/tangent checks; worst scaled error {worst:.3g}")
