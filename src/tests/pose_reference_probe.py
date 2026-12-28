"""Diagnostic for existing card-on-host precision, without MLIR or Torch.

Run from a checkout on Linux with c++:
  python src/tests/pose_reference_probe.py --seed 190
  python src/tests/pose_reference_probe.py --sweep 1000  # requires NumPy

Seed 190 and the sweep hold input images fixed at seed 385 and vary the
pose. The default probe compares to the independent spatial-matrix oracle.
This diagnostic is not a test that accepts a widened tolerance.
"""

import argparse
import ctypes
import subprocess
import tempfile
from pathlib import Path

import test_pose_reference as ref

THRESHOLD = 1e-6


def build(root, destination):
    lines = root / "runtime" / "cuda" / "lines"
    driver = Path(__file__).with_name("pose_reference_driver.cpp")
    subprocess.run(
        [
            "c++",
            "-O1",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            str(lines),
            "-x",
            "c++",
            str(driver),
            str(lines / "support.cu"),
            "-o",
            str(destination),
        ],
        check=True,
    )
    library = ctypes.CDLL(str(destination))
    library.host_pose_gather.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 3
    library.host_pose_gather.restype = ctypes.c_int
    return library


def rounded(values):
    packed = (ctypes.c_float * (2 * len(values)))(
        *(v for z in values for v in (z.real, z.imag))
    )
    return packed, unpack(packed)


def unpack(packed):
    return [complex(packed[i], packed[i + 1]) for i in range(0, len(packed), 2)]


def native(library, parameters, inputs):
    a, moved = rounded(inputs[0])
    b, v = rounded(inputs[1])
    p = (ctypes.c_double * 15)(*ref.flat(parameters))
    g = (ctypes.c_double * 15)()
    assert library.host_pose_gather(a, b, p, g, *ref.GRID) == 0
    return moved, v, unpack(a), unpack(b), list(g)


def probe(library, seed):
    p, _, _ = ref.inputs(ref.GRID, seed)
    fixed = ref.inputs(ref.GRID, 385)[1:]
    moved, v, a, b, g = native(library, p, fixed)
    expected_a = ref.pose(moved, ref.GRID, p, adjoint=True)
    expected_b, expected_g = ref.from_moved(moved, v, ref.GRID, p)
    return (
        ref.relative(a, expected_a),
        ref.relative(b, expected_b),
        ref.relative(g, ref.flat(expected_g)),
    )


def fast_reference(moved, v, shape, p):
    import numpy as np

    moved = np.asarray(moved, dtype=np.complex128).reshape(shape)
    v = np.asarray(v, dtype=np.complex128).reshape(shape)
    sums = np.zeros((5, 3), np.float64)
    # This frequency-domain oracle only speeds up the seed sweep. Check
    # its worst gradient against the independent spatial-matrix oracle.
    for j in reversed(range(5)):
        axis = ref.AXES[j]
        coords = []
        for a, n in enumerate(shape):
            coord = np.fft.fftfreq(n) if a == axis else np.arange(n) - n // 2
            coords.append(coord.reshape(tuple(n if d == a else 1 for d in range(3))))
        lo, hi = (coords[a] for a in reversed(range(3)) if a != axis)
        f = coords[axis]
        phase = np.exp(2j * np.pi * f * (p[j][0] * lo + p[j][1] * hi + p[j][2]))
        a, b = (np.fft.fft(t, axis=axis) for t in (moved, v))
        part = (a.imag * b.real - a.real * b.imag) * 2 * np.pi * f / shape[axis]
        sums[j] = [(part * lo).sum(), (part * hi).sum(), part.sum()]
        moved, v = (np.fft.ifft(t * phase, axis=axis) for t in (a, b))
    return moved.flatten(), v.flatten(), sums.flatten()


def sweep(library, count):
    import numpy as np

    def relative(got, expected):
        return float(np.linalg.norm(got - expected) / np.linalg.norm(expected))

    fixed = ref.inputs(ref.GRID, 385)[1:]
    failures = 0
    worst = (-1.0, None)
    for seed in range(count):
        p, _, _ = ref.inputs(ref.GRID, seed)
        moved, v, a, b, g = native(library, p, fixed)
        expected = fast_reference(moved, v, ref.GRID, p)
        errors = tuple(
            relative(np.asarray(got), want)
            for got, want in zip((a, b, g), expected, strict=True)
        )
        if errors[-1] > worst[0]:
            worst = (errors[-1], seed)
        if max(errors) >= THRESHOLD:
            failures += 1
    print(f"{failures}/{count} seeds exceed the original {THRESHOLD:g} threshold")
    if worst[1] is not None:
        errors = probe(library, worst[1])
        print(f"Worst gradient seed: {worst[1]}, spatial oracle errors: {errors}")
        assert abs(errors[-1] - worst[0]) < 2e-12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--seed", type=int, default=190)
    parser.add_argument("--sweep", type=int, default=0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        library = build(args.root, Path(directory) / "probe.so")
        errors = probe(library, args.seed)
        print(f"Seed {args.seed}: source, cotangent, gradient relative errors {errors}")
        if max(errors) >= THRESHOLD:
            print(
                f"Existing numerical symptom: exceeds original {THRESHOLD:g} threshold"
            )
        if args.sweep > 0:
            sweep(library, args.sweep)
