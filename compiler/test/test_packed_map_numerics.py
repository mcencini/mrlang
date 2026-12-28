"""Numerical correspondence check for the packed-maps primitive.

No compiler binary, CUDA installation or Python MRI runtime is needed:
extract and compile the two *actual* small device functions, with the same
host equivalents of their intrinsics as card_on_host/cuda_lines.h. The
rest of columns.cuh needs the CUDA line-kernel harness, and is intentionally
not tested here. A signature/body refactor makes extraction fail rather
than quietly testing a stale copy.

This tests the codec and its range boundary, not the assembled GPU normal
operator, the planner's admission, or a solver's relative error.
See docs/design/packed-map-numerics.md for the mathematical contract.
"""

import ctypes
import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
HEADER = ROOT / "runtime/cuda/lines/columns.cuh"
COMPILER = shutil.which("g++")
SEED = int(os.environ.get("MRLANG_PACKED_MAPS_SEED", "0"))


def from_bits(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def body(text, signature):
    """The whole definition, including the signature (not a copied formula)."""
    start = text.index(signature)
    begin = text.index("{", start)
    assert text[start:begin].strip() == signature
    depth = 1
    for end in range(begin + 1, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[start : end + 1]
    raise AssertionError(f"unclosed function {signature}")


def reference(x, y):
    """Independent dyadic interpretation of the documented finite codec.

    Returns the encoded bits and their decoded parts. Python round is
    nearest, ties-even. Binary64 multiplication by these powers of two is
    exact for the finite binary32 operands (including their subnormals).
    """
    assert math.isfinite(x) and math.isfinite(y)
    most = max(abs(x), abs(y))
    if most == 0:
        return 0, (0.0, 0.0)
    _, exp = math.frexp(most)
    e = exp + 126
    if not 24 <= e <= 250:
        return 0, (0.0, 0.0)
    step = math.ldexp(1.0, exp - 11)
    r, i = (min(2047, round(v / step)) for v in (x, y))
    assert -2048 <= r <= 2047 and -2048 <= i <= 2047
    return (e << 24) | ((r & 4095) << 12) | (i & 4095), (r * step, i * step)


def library(folder):
    text = HEADER.read_text()
    actual = "\n".join(
        body(text, signature)
        for signature in (
            "MRLANG_DEVICE uint32_t packed(cplx v)",
            "MRLANG_DEVICE cplx unpacked(uint32_t w)",
        )
    )
    # The bit reinterpretations and lrintf mirror cuda_lines.h. Disable
    # fast-math and contraction. No replacement codec is compiled.
    shim = r"""
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#define MRLANG_DEVICE inline
using std::min;
struct cplx { float x, y; };
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) {
    uint32_t u; std::memcpy(&u, &f, 4); return u;
}
inline int __float2int_rn(float f) { return int(std::lrintf(f)); }
"""
    wrapper = r"""
extern "C" int nearest_mode() { return std::fegetround() == FE_TONEAREST; }
extern "C" uint32_t pack_map(float x, float y, float *out) {
    uint32_t w = packed(cplx{x, y});
    cplx a = unpacked(w);
    out[0] = a.x;
    out[1] = a.y;
    return w;
}
"""
    src, lib = folder / "codec.cpp", folder / "codec.so"
    src.write_text(shim + actual + wrapper)
    subprocess.run(
        [
            COMPILER,
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            "-fno-fast-math",
            "-ffp-contract=off",
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    found = ctypes.CDLL(str(lib))
    found.nearest_mode.restype = ctypes.c_int
    assert found.nearest_mode(), "host simulation requires FE_TONEAREST"
    entry = found.pack_map
    entry.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_float)]
    entry.restype = ctypes.c_uint32

    def pack(x, y):
        out = (ctypes.c_float * 2)()
        word = entry(x, y, out)
        return word, tuple(out)

    # Keep found live in the closure via entry.
    return pack


@unittest.skipUnless(COMPILER and os.name == "posix", "requires g++ on a POSIX host")
class TestPackedMapNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.pack = staticmethod(library(pathlib.Path(cls.folder.name)))

    def check(self, x, y):
        x, y = f32(x), f32(y)
        word, decoded = self.pack(x, y)
        self.assertEqual((word, decoded), reference(x, y), (x, y))
        most = max(abs(x), abs(y))
        # The bound concerns each component relative to the larger input
        # component, not relative to itself, or to the reconstruction.
        if math.ldexp(1.0, -103) <= most < math.ldexp(1.0, 124):
            bound = most / 2048
            self.assertLessEqual(max(abs(x - decoded[0]), abs(y - decoded[1])), bound)

    def test_all_admitted_exponents_boundaries_and_signs(self):
        # Edges of each binade; exact tie points and both neighbours;
        # positive saturation to 2047 and negative rounding to -2048.
        mantissas = (
            0,
            1,
            0xFFF,
            0x1000,
            0x1001,
            0x2FFF,
            0x3000,
            0x3001,
            0x7FEFFF,
            0x7FF000,
            0x7FF001,
            0x7FFFFF,
        )
        for e in range(24, 251):
            for m in mantissas:
                most = from_bits((e << 23) | m)
                # Same exponent, very small component, and both axes as major.
                for minor in (0.0, most, f32(most / 2048), from_bits(1)):
                    for a, b in ((most, minor), (minor, most)):
                        for x, y in ((a, b), (-a, b), (a, -b), (-a, -b)):
                            self.check(x, y)

    def test_fresh_finite_binary32_pairs(self):
        rng = random.Random(SEED)
        for _ in range(20000):
            x = from_bits(rng.randrange(0, 255 << 23) | (rng.randrange(2) << 31))
            y = from_bits(rng.randrange(0, 255 << 23) | (rng.randrange(2) << 31))
            self.check(x, y)

    def test_outside_admission_range_is_zeroed(self):
        # This is the current observed behaviour, *not* an assertion that
        # silently zeroing finite maps is a desirable numerical policy.
        low = from_bits((24 << 23) - 1)
        high = from_bits(251 << 23)
        for most in (
            from_bits(1),
            from_bits(1 << 23),
            low,
            high,
            from_bits((255 << 23) - 1),
        ):
            for x, y in ((most, 0.0), (0.0, -most)):
                self.assertEqual(self.pack(x, y), (0, (0.0, 0.0)))
                self.assertGreater(most, most / 2048)
        self.assertEqual(self.pack(0.0, -0.0), (0, (0.0, 0.0)))
        self.check(from_bits(24 << 23), 0.0)
        self.check(from_bits((251 << 23) - 1), 0.0)


if __name__ == "__main__":
    unittest.main()
