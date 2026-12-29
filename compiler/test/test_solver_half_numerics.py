"""Numerics of the solver half-storage codec, without PyTorch or a GPU.

The native header and the actual CPU block entry points are compiled in
isolation.  The reference searches normal half values, rather than copying the
native bit trick.  Run directly to reproduce extreme-scale counterexamples.
"""

import bisect
import ctypes
import math
import pathlib
import random
import shutil
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN = 256
LEAST = 2.0**-14
MOST = 65504.0
# Conservative block maximum bound, including binary32 scale operations.
BOUND = 2.0**-11 + 8 * 2.0**-24
VALUES = [0.0] + [
    math.ldexp(1024 + m, e - 25) for e in range(1, 31) for m in range(1024)
]

WRAPPER = r"""
#include "runtime/common/halves.h"
using namespace mrlang_solvers;
using mrlang::Complex;
#define EXPORT extern "C"
extern "C" uint16_t probe_narrow(uint32_t bits) {
  float f;
  memcpy(&f, &bits, 4);
  return narrow(f);
}
extern "C" uint32_t probe_widen(uint16_t code) {
  float f = widen(code);
  uint32_t bits;
  memcpy(&bits, &f, 4);
  return bits;
}
extern "C" void probe_halved(float unit, const Complex<float> *in,
                            Complex<float> *out, uint16_t *codes) {
  Half h;
  const Halved store{&h, unit, 1.0f / unit};
  store.put(0, *in);
  *out = store[0];
  codes[0] = h.x;
  codes[1] = h.y;
}
"""


def fbits(value):
    return struct.unpack("=I", struct.pack("=f", value))[0]


def fvalue(bits):
    return struct.unpack("=f", struct.pack("=I", bits))[0]


def single(value):
    return fvalue(fbits(value))


def reference_code(value):
    sign = (fbits(value) >> 16) & 0x8000
    magnitude = abs(value)
    if magnitude < LEAST:
        return sign
    # Clamp at the largest normal; at an exact midpoint choose the larger
    # magnitude (not IEEE's default ties-to-even).
    j = bisect.bisect_left(VALUES, magnitude)
    if j >= len(VALUES):
        j = len(VALUES) - 1
    elif magnitude - VALUES[j - 1] < VALUES[j] - magnitude:
        j -= 1
    return sign | (j + 1023)


def reference_value(code):
    magnitude = code & 0x7FFF
    value = VALUES[magnitude - 1023] if magnitude else 0.0
    return -value if code & 0x8000 else value


def export(source, name):
    """Extract one existing, dependency-free native entry point."""
    start = source.index(f"EXPORT void {name}(")
    end = source.index("\n}", start) + len("\n}")
    return source[start:end]


def native(tmp_path):
    source = (ROOT / "runtime/cpu/solvers.cpp").read_text()
    wrapper = tmp_path / "codec.cpp"
    library = tmp_path / "codec.so"
    wrapper.write_text(
        WRAPPER
        + "\n".join(
            export(source, name) for name in ("mrlang_cpu_halve", "mrlang_cpu_unhalve")
        )
    )
    # Only numerical behavior is tested, not OpenMP scheduling.  The pragmas
    # in the actual loop bodies may be ignored on machines without OpenMP.
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fno-fast-math",
            "-fPIC",
            "-shared",
            "-I",
            str(ROOT),
            str(wrapper),
            "-o",
            str(library),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(library))
    lib.probe_narrow.argtypes = [ctypes.c_uint32]
    lib.probe_narrow.restype = ctypes.c_uint16
    lib.probe_widen.argtypes = [ctypes.c_uint16]
    lib.probe_widen.restype = ctypes.c_uint32
    lib.probe_halved.argtypes = [ctypes.c_float] + [ctypes.c_void_p] * 3
    lib.probe_halved.restype = None
    for func in (lib.mrlang_cpu_halve, lib.mrlang_cpu_unhalve):
        func.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        func.restype = None
    return lib


def primitive_cases(lib):
    # Every produced half code, including both zeros, widens exactly.
    codes = [0] + list(range(0x0400, 0x7C00))
    for sign in (0, 0x8000):
        for code in codes:
            code |= sign
            bits = fbits(reference_value(code))
            assert lib.probe_widen(code) == bits, hex(code)
            assert lib.probe_narrow(bits) == code, hex(code)

    # Float32 values just below, at and above each normal-to-normal midpoint.
    # Do not include zero -> least: this codec flushes, rather than rounds,
    # every scaled magnitude strictly below LEAST.
    midpoints = [
        fbits((left + right) / 2)
        for left, right in zip(VALUES[1:], VALUES[2:], strict=False)
    ]
    edges = [0, fbits(LEAST), fbits(MOST), 0x7F7FFFFF]
    cases = {
        x + offset
        for x in midpoints + edges
        for offset in (-1, 0, 1)
        if 0 <= x + offset <= 0x7F7FFFFF
    }
    rng = random.Random(173)
    cases.update(rng.randrange(0x7F800000) for _ in range(20000))
    for sign in (0, 0x80000000):
        for bits in cases:
            bits |= sign
            value = fvalue(bits)
            code = lib.probe_narrow(bits)
            assert code == reference_code(value), hex(bits)
            error = abs(reference_value(code) - value)
            if abs(value) < LEAST:
                assert error < LEAST
            elif abs(value) <= MOST:
                assert error <= abs(value) * 2.0**-11
            else:
                assert error == abs(value) - MOST
    return 2 * len(codes), 2 * len(cases)


def complex_buffer(n):
    # Use a buffer with the 8-byte alignment of Complex<float>.
    return (ctypes.c_float * (2 * n)).from_buffer((ctypes.c_double * n)())


def roundtrip(lib, values):
    n = len(values) // 2
    nruns = (n + RUN - 1) // RUN
    original = complex_buffer(n)
    original[:] = values
    decoded = complex_buffer(n)
    # Each entry and each unit occupy four bytes. Round the storage up
    # to a whole c_double for alignment.
    storage = (ctypes.c_double * ((n + nruns + 1) // 2))()
    lib.mrlang_cpu_halve(original, storage, n, 1)
    lib.mrlang_cpu_unhalve(storage, decoded, n, 1)
    codes = (ctypes.c_uint16 * (2 * n)).from_buffer(storage)
    units = (ctypes.c_float * nruns).from_buffer(storage, n * 4)
    return list(decoded), list(codes), list(units)


def block_cases(lib):
    rng = random.Random(741)
    count = 0
    # Distinct scales in adjacent complete and partial runs, plus an all-zero
    # run. Inputs are rounded to binary32 before any reference calculations.
    values = []
    for exponent in range(-110, 121):
        maximum = 2.0**exponent
        run = [maximum, -maximum, 0.0, -0.0]
        run += [single(maximum * (1 if i % 2 else -1) * 2.0**i) for i in range(-45, 0)]
        run += [single(maximum * rng.uniform(-1, 1)) for _ in range(2 * RUN - len(run))]
        values.extend(run)
    values.extend([0.0, -0.0] * RUN)
    values.extend([1.0, -1.0, 2.0**-30, -0.0])
    decoded, codes, units = roundtrip(lib, values)

    for k, unit in enumerate(units):
        start, stop = 2 * RUN * k, 2 * RUN * (k + 1)
        block = values[start:stop]
        maximum = max(map(abs, block))
        expected_unit = single(maximum / MOST) if maximum else 1.0
        assert fbits(unit) == fbits(expected_unit), k
        per = single(1.0 / expected_unit)
        for i, value in enumerate(block, start):
            code = reference_code(single(per * value))
            expect = single(expected_unit * reference_value(code))
            assert codes[i] == code, (k, i, value)
            assert fbits(decoded[i]) == fbits(expect), (k, i, value)
            assert abs(decoded[i] - value) <= maximum * BOUND, (k, i, value)
            count += 1

        # The same scaled primitive is used by fixed-unit solver passes.
        # Check both signs and the underflow policy without prescribing how
        # any caller should select that unit.
        for i in range(start, min(start + 50, stop, len(values)), 2):
            pair = complex_buffer(1)
            pair[:] = values[i : i + 2]
            out = complex_buffer(1)
            stored = (ctypes.c_uint16 * 2)()
            lib.probe_halved(unit, pair, out, stored)
            assert list(stored) == codes[i : i + 2], (k, i)
            assert list(map(fbits, out)) == list(map(fbits, decoded[i : i + 2]))
    return count


def extreme_scales(lib):
    # Diagnostic only: a future repair must not be required to reproduce
    # these counterexamples. Keep them out of the accepted-range assertions.
    for maximum in (2.0**-126, 2.0**-120, fvalue(0x7F7FFFFF)):
        decoded, codes, units = roundtrip(lib, [0.0, -0.0, maximum, -maximum])
        print(
            "max =",
            maximum.hex(),
            "unit =",
            units[0].hex(),
            "codes =",
            [hex(code) for code in codes],
            "decoded =",
            [value.hex() for value in decoded],
        )


def run(tmp_path):
    lib = native(tmp_path)
    widened, narrowed = primitive_cases(lib)
    components = block_cases(lib)
    return lib, (widened, narrowed, components)


def test_solver_half_numerics(tmp_path):
    if not shutil.which("g++"):
        import pytest

        pytest.skip("needs a C++17 compiler")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        lib, counts = run(pathlib.Path(work))
        print(
            "{} half-code round trips, {} scalar rounding cases, "
            "{} block components passed".format(*counts)
        )
        extreme_scales(lib)
