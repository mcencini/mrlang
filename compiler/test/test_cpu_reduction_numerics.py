"""Numerical correspondence for the CPU solver's direct Inner/Norm reductions.

Compile the actual common pass definitions and the actual direct run loop
and entries helper from runtime/cpu/solvers.cpp. The wrapper only adapts
arrays for a standalone test, with no PyTorch or compiled mrlang needed.

The bound applies to arithmetic on the supplied arrays, not to the
entire solver or different preceding passes. No A40/GPU correspondence.
"""

import ctypes
import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
CPU = ROOT / "runtime/cpu/solvers.cpp"
COMPILER = shutil.which("g++")
SEED = int(os.environ.get("MRLANG_REDUCTION_SEED", "0"))


def direct_source():
    text = CPU.read_text()
    start = text.index("constexpr int64_t PART =")
    end = text.index("struct Cpu : Passes<Cpu>", start)
    helpers = text[start:end]
    start = text.index("    const int64_t parts = (n + PART - 1) / PART;")
    # Stop at the closing brace of run, independent of other Cpu methods.
    end = text.index("\n  }\n", start)
    return helpers, text[start:end]


def library(folder, kind):
    helpers, direct = direct_source()
    source = (
        r"""
#include "passes.h"
#include <omp.h>
#include <vector>
#include <cfenv>
using namespace mrlang_solvers;
"""
        + helpers
        + r"""
static_assert(PART == 8192 && EXACT == 256, "revise the numerical bound");
template<class P> double direct(P pass, int64_t n, int threads) {
    double slots[1] = {};
    std::array<int, P::Out> out = {};
    constexpr bool add = false;
"""
        + direct
        + r"""
    return slots[0];
}
std::vector<cx> received(const real *x, int64_t n) {
    std::vector<cx> v(n);
    for (int64_t i = 0; i < n; ++i) v[i] = { x[2*i], x[2*i+1] };
    return v;
}
extern "C" int nearest_mode() { return std::fegetround() == FE_TONEAREST; }
extern "C" int available_threads(int threads) {
    int answer = 1;
    const int was = omp_get_dynamic();
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        answer = omp_get_num_threads();
    }
    omp_set_dynamic(was);
    return answer;
}
extern "C" double inner(const real* x, const real* y, int64_t n, int threads) {
    const auto a = received(x, n), b = received(y, n);
    const int was = omp_get_dynamic();
    omp_set_dynamic(0);
    const double answer = direct(Inner{a.data(), b.data()}, n, threads);
    omp_set_dynamic(was);
    return answer;
}
extern "C" double norm(const real* x, int64_t n, int threads) {
    const auto a = received(x, n);
    const int was = omp_get_dynamic();
    omp_set_dynamic(0);
    const double answer = direct(Norm{a.data()}, n, threads);
    omp_set_dynamic(was);
    return answer;
}
"""
    )
    src, lib = folder / f"{kind}.cpp", folder / f"{kind}.so"
    src.write_text(source)
    subprocess.run(
        [
            COMPILER,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-fopenmp",
            "-ffp-contract=fast",
            "-fno-math-errno",
            f"-DMRLANG_REAL={kind}",
            f"-I{ROOT / 'runtime/common'}",
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    found = ctypes.CDLL(str(lib))
    scalar = ctypes.c_float if kind == "float" else ctypes.c_double
    ptr = ctypes.POINTER(scalar)
    found.inner.argtypes = [ptr, ptr, ctypes.c_int64, ctypes.c_int]
    found.inner.restype = ctypes.c_double
    found.norm.argtypes = [ptr, ctypes.c_int64, ctypes.c_int]
    found.norm.restype = ctypes.c_double
    found.available_threads.argtypes = [ctypes.c_int]
    found.available_threads.restype = ctypes.c_int
    found.nearest_mode.restype = ctypes.c_int
    assert found.nearest_mode(), "bound assumes round-to-nearest"

    def array(values):
        return (scalar * len(values))(*values)

    return found, array


def stored(x, kind):
    if kind == "float":
        return struct.unpack("<f", struct.pack("<f", x))[0]
    return float(x)


def exact(x, y):
    """Exact dyadic sum of stored real-quadrature products and its absolute mass."""
    value, mass = Fraction(0), Fraction(0)
    for a, b in zip(x, y, strict=True):
        p = Fraction(a) * Fraction(b)
        value += p
        mass += abs(p)
    return value, mass


def gamma(k, bits):
    u = Fraction(1, 1 << bits)
    assert k * u < 1
    return (k * u) / (1 - k * u)


def envelope(n, kind, mass):
    """Conservative forward error under the stated normal-arithmetic contract."""
    m, chunks = min(n, 256), (n + 255) // 256
    a = gamma(m + 2, 24 if kind == "float" else 53)
    b = gamma(chunks, 53)
    return (a + b * (1 + a)) * mass


def samples(rng, n, kind):
    # All potential sums/products have moderate magnitudes and dyadic
    # granularity. Nonzero intermediate values are normal (or exact zero).
    def value():
        raw = math.ldexp(rng.randrange(-256, 257), rng.randrange(-12, 13))
        return stored(raw, kind)

    return [value() for _ in range(2 * n)]


def cancellation(kind):
    n = 4 * 8192
    x, y = [0.0] * (2 * n), [0.0] * (2 * n)
    for part, value in ((0, 2.0**60), (2, -(2.0**60)), (3, 1.0)):
        i = 2 * part * 8192
        x[i], y[i] = stored(value, kind), 1.0
    return x, y


@unittest.skipUnless(
    COMPILER and sys.platform == "linux", "requires g++ and OpenMP on Linux"
)
class TestCpuReductionNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.libs = {
            k: library(pathlib.Path(cls.folder.name), k) for k in ("float", "double")
        }

    def check_bound(self, got, want, mass, n, kind):
        self.assertTrue(math.isfinite(got))
        error = abs(Fraction(got) - want)
        bound = envelope(n, kind, mass)
        self.assertLessEqual(error, bound, (got, float(want), float(bound), n, kind))

    def test_exact_dyadic_references_at_run_and_part_boundaries(self):
        for kind, (lib, array) in self.libs.items():
            rng = random.Random(SEED)
            threads = [t for t in (1, 2, 4) if lib.available_threads(t) == t]
            self.assertIn(1, threads)
            for n in (0, 1, 255, 256, 257, 8191, 8192, 8193, 16401):
                x, y = samples(rng, n, kind), samples(rng, n, kind)
                want, mass = exact(x, y)
                norm, norm_mass = exact(x, x)
                a, b = array(x), array(y)
                for t in threads:
                    with self.subTest(kind=kind, n=n, threads=t):
                        self.check_bound(lib.inner(a, b, n, t), want, mass, n, kind)
                        got = lib.norm(a, n, t)
                        self.assertGreaterEqual(got, 0)
                        self.check_bound(got, norm, norm_mass, n, kind)

    def test_observe_range_exclusions(self):
        for kind, (lib, array) in self.libs.items():
            for e in (-80, 64):
                got = lib.norm(array([2.0**e, 0.0]), 1, 1)
                # Record the current f32 range behavior, but do not require
                # an underflow or overflow to persist as a feature.
                if kind == "double":
                    self.assertEqual(got, 2.0 ** (2 * e))
                print(f"{kind}, squared norm of 2**{e}: {got}")

    def test_cancellation_and_different_openmp_groupings(self):
        for kind, (lib, array) in self.libs.items():
            x, y = cancellation(kind)
            want, mass = exact(x, y)
            self.assertEqual(want, 1)
            n = len(x) // 2
            a, b = array(x), array(y)
            results = {}
            for t in (1, 2, 4):
                if lib.available_threads(t) != t:
                    continue
                got = lib.inner(a, b, n, t)
                results[t] = got
                self.check_bound(got, want, mass, n, kind)
            # Do not freeze any thread-dependent result as a requirement:
            # the user may request a reproducible reduction later.
            print(f"{kind}, exact cancellation result 1, OpenMP results {results}")


if __name__ == "__main__":
    unittest.main()
