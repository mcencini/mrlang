"""Semantic checks of the native axis rules, without torch or MLIR.

The rules are tested through the same C ABI as _rules.separable/readout,
using synthetic, valid factor descriptions and independent small complex
operators. This is complementary to test_rules.py (the real frontend)
and test_rule_descriptors.py (descriptor correspondence). It checks the
logical claims of admitted axes, not kernel availability or performance.
Run directly with Python + NumPy + a C++ compiler, or under pytest.
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from collections.abc import Callable

import numpy as np

# Public descriptor values from rules.h, not implementation-specific outcomes.
SAME, EACH, MIXES, RESIZES, UNKNOWN = range(5)
OTHER, MULTIPLY, FFT, PAD, MIX = range(5)


@dataclasses.dataclass
class Factor:
    ishape: tuple[int, ...]
    oshape: tuple[int, ...]
    labels: tuple[int, ...]
    apply: Callable[[np.ndarray], np.ndarray]
    kind: int = OTHER
    fft_axes: tuple[int, ...] = ()
    adjoint: bool = False

    @property
    def lead(self):
        return len(self.oshape) - len(self.ishape)


def random_complex(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def weights(rng, shape, varying):
    sizes = tuple(n if a in varying else 1 for a, n in enumerate(shape))
    return random_complex(rng, sizes)


def diagonal(rng, shape, varying):
    w = weights(rng, shape, varying)
    labels = tuple(EACH if a in varying else SAME for a in range(len(shape)))
    return Factor(shape, shape, labels, lambda x: w * x, MULTIPLY)


def transform(shape, axes, inverse=False):
    # The reference is the unitary Fourier transform, not native FFT code.
    fft = np.fft.ifftn if inverse else np.fft.fftn
    labels = tuple(MIXES if a in axes else SAME for a in range(len(shape)))
    return Factor(
        shape,
        shape,
        labels,
        lambda x: fft(x, axes=axes, norm="ortho") if axes else x,
        FFT,
        tuple(axes),
        inverse,
    )


def mix(rng, shape, axis, n):
    m = random_complex(rng, (n, shape[axis]))
    out = shape[:axis] + (n,) + shape[axis + 1 :]
    labels = tuple(MIXES if a == axis else SAME for a in range(len(shape)))

    def apply(x):
        return np.moveaxis(np.tensordot(m, x, axes=(1, axis)), 0, axis)

    return Factor(shape, out, labels, apply, MIX)


def resize(shape, axis, n):
    out = shape[:axis] + (n,) + shape[axis + 1 :]
    labels = tuple(RESIZES if a == axis else SAME for a in range(len(shape)))
    slices = tuple(slice(0, min(a, b)) for a, b in zip(shape, out, strict=True))

    def apply(x):
        y = np.zeros(out, dtype=np.complex128)
        y[slices] = x[slices]
        return y

    return Factor(shape, out, labels, apply, PAD)


def broadcast(rng, shape, n, varying):
    out = (n, *shape)
    w = weights(rng, out, (0, *(a + 1 for a in varying)))
    labels = (EACH, *(EACH if a in varying else SAME for a in range(len(shape))))
    return Factor(shape, out, labels, lambda x: w * x[None, ...], MULTIPLY)


def reduction(rng, shape, varying):
    out = shape[1:]
    w = weights(rng, shape, (0, *(a + 1 for a in varying)))
    labels = tuple(EACH if a in varying else SAME for a in range(len(out)))
    return Factor(shape, out, labels, lambda x: (w.conj() * x).sum(axis=0), MULTIPLY)


def opaque(shape):
    # Even though this function is *actually* identity, the descriptor does
    # not know it. No property may be inferred across surviving opaque axes.
    return Factor(shape, shape, (UNKNOWN,) * len(shape), lambda x: x)


def draw(rng):
    shape = tuple(int(n) for n in rng.integers(2, 4, size=rng.integers(1, 4)))
    factors = []
    for _ in range(rng.integers(1, 8)):
        rank = len(shape)
        axes = tuple(a for a in range(rank) if rng.random() < 0.5)
        axis = int(rng.integers(rank))
        kind = int(rng.integers(8))
        if kind == 0:
            f = diagonal(rng, shape, axes)
        elif kind in (1, 2):
            f = transform(shape, axes or (axis,), bool(rng.integers(2)))
        elif kind == 3:
            f = mix(rng, shape, axis, int(rng.integers(2, 4)))
        elif kind == 4:
            f = resize(shape, axis, 5 - shape[axis])
        elif kind == 5 and rank < 4:
            f = broadcast(rng, shape, 2, axes)
        elif kind == 6 and rank > 1:
            f = reduction(rng, shape, tuple(a - 1 for a in axes if a > 0))
        elif kind == 7:
            f = opaque(shape)
        else:
            f = diagonal(rng, shape, axes)
        factors.append(f)
        shape = f.oshape
    return factors


def apply(factors, x):
    for f in factors:
        x = f.apply(x)
    return x


def dense(factors):
    into, out = factors[0].ishape, factors[-1].oshape
    cols = np.eye(math.prod(into), dtype=np.complex128)
    return np.stack(
        [apply(factors, v.reshape(into)).reshape(math.prod(out)) for v in cols],
        axis=1,
    )


def ancestor(factors, axis):
    """Follow just the logical position of an output axis.

    None means the axis did not exist in the product input. There is then no
    input-axis matrix-block property to test; a birth is tested separately.
    """
    for f in reversed(factors):
        if f.lead > 0 and axis < f.lead:
            return None
        axis -= f.lead
    return axis


class TestAxisRuleContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None or os.name == "nt":
            raise unittest.SkipTest("standalone native rules need a Unix C++ compiler")
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        lib = pathlib.Path(temp.name) / "rules.so"
        source = pathlib.Path(__file__).resolve().parents[2] / "runtime/cpu/rules.cpp"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
            capture_output=True,
        )
        cls.lib = ctypes.CDLL(str(lib))
        for name in ("mrlang_cpu_rules_separable", "mrlang_cpu_rules_readout"):
            fn = getattr(cls.lib, name)
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int32),
            ]
            fn.restype = ctypes.c_int64

    def query(self, factors, readout=False):
        rank = len(factors[-1].oshape)
        words = [len(factors), rank]
        for f in factors:
            words += [f.lead, len(f.labels), *f.labels, *([0] * (8 - len(f.labels)))]
            if readout:
                words += [f.kind, int(f.adjoint)]
        fn = (
            self.lib.mrlang_cpu_rules_readout
            if readout
            else self.lib.mrlang_cpu_rules_separable
        )
        out = (ctypes.c_int32 * rank)()
        count = fn((ctypes.c_int64 * len(words))(*words), out)
        found = tuple(out)
        self.assertEqual(count, sum(n >= 0 if readout else n == 1 for n in found))
        return found

    def matrix_blocks(self, factors, matrix, axis):
        incoming = ancestor(factors, axis)
        if incoming is None:
            return False
        into, out = factors[0].ishape, factors[-1].oshape
        self.assertEqual(into[incoming], out[axis])
        rows = np.indices(out)[axis].ravel()
        cols = np.indices(into)[incoming].ravel()
        # A true separability claim along a surviving axis is stronger than
        # approximate sparsity: other positions of this axis cannot contribute.
        outside = matrix[rows[:, None] != cols[None, :]]
        scale = max(1.0, np.linalg.norm(matrix))
        self.assertLessEqual(np.linalg.norm(outside), 2e-12 * scale)
        return True

    def check_readout(self, factors, matrix, axis, index):
        f = factors[index]
        shifted = axis - sum(x.lead for x in factors[index + 1 :])
        self.assertIn(shifted, f.fft_axes)
        reduced = list(factors)
        reduced[index] = transform(
            f.ishape, tuple(a for a in f.fft_axes if a != shifted), f.adjoint
        )
        back = transform(factors[-1].oshape, (axis,), not f.adjoint)
        # Remove that one transform from its original location, and apply its
        # inverse at the output instead: these two operations must agree for
        # every input basis vector, not just for one random image.
        expected = dense(reduced)
        out = back.oshape
        got = np.stack(
            [back.apply(v.reshape(out)).ravel() for v in matrix.T], axis=1
        )
        scale = max(1.0, np.linalg.norm(expected))
        self.assertLessEqual(np.linalg.norm(got - expected), 2e-12 * scale)
        return self.matrix_blocks(reduced, expected, axis)

    def test_explicit_rank_and_opacity_guards(self):
        rng = np.random.default_rng(42)
        shape = (2, 3)
        f = transform(shape, (1,))
        independent = diagonal(rng, shape, (0,))
        varying = diagonal(rng, shape, (1,))
        self.assertEqual(self.query([f, independent], True), (-1, 0))
        self.assertEqual(self.query([f, varying], True), (-1, -1))
        moved_wrongly = dense([varying, f])
        self.assertGreater(np.linalg.norm(dense([f, varying]) - moved_wrongly), 0.1)
        self.assertEqual(self.query([opaque(shape), f], True), (-1, -1))
        self.assertEqual(self.query([f, opaque(shape)]), (0, 0))
        # A leading axis made after an opaque operation is an independent
        # output slice, not a claim about axes the unknown operator reads.
        born = broadcast(rng, shape, 2, (0, 1))
        self.assertEqual(self.query([opaque(shape), born]), (1, 0, 0))
        down = reduction(rng, born.oshape, (0,))
        rank_changing = [f, born, down]
        # Both maps vary along readout; moving a transform here is illegal.
        self.assertEqual(self.query(rank_changing, True), (-1, -1))
        born_same = broadcast(rng, shape, 2, (0,))
        movable = [f, born_same, down]
        self.assertEqual(self.query(movable, True), (-1, 0))
        self.check_readout(movable, dense(movable), 1, 0)

    def test_random_descriptions_against_complex_dense_semantics(self):
        seed = int(os.environ.get("MRLANG_AXIS_TEST_SEED", "731209"))
        rng = np.random.default_rng(seed)
        blocks = moves = 0
        for trial in range(160):
            factors = draw(rng)
            with self.subTest(seed=seed, trial=trial):
                matrix = dense(factors)
                for axis, admitted in enumerate(self.query(factors)):
                    if admitted:
                        blocks += self.matrix_blocks(factors, matrix, axis)
                for axis, found in enumerate(self.query(factors, True)):
                    if found >= 0:
                        self.check_readout(factors, matrix, axis, found)
                        moves += 1
        # Ensure this is not a vacuous soundness-only test.
        self.assertGreater(blocks, 0)
        self.assertGreater(moves, 0)
        print(
            f"Axis contracts seed {seed}: {blocks} surviving-axis block checks, "
            f"{moves} readout moves"
        )


if __name__ == "__main__":
    unittest.main()
