"""Independent, standard-library oracle for two orthogonal unit atoms.

Not a native mrlang test.  Exact dyadic float64 values and an IEEE float32
cast isolate the agreed single-precision score policy from double-precision
projection and its fixed-atom derivative.  No numerical tolerance is needed.
"""

from fractions import Fraction
import math
import struct
import unittest


def f32(value):
    """Round a representable binary64 input to binary32, ties to even."""
    return struct.unpack("!f", struct.pack("!f", value))[0]


def identity_projection(first, second, *, single_scores):
    """Projection onto either e_0 or e_1, with first-index tie breaking."""
    a, b = (f32(first), f32(second)) if single_scores else (first, second)
    index = int(abs(b) > abs(a))
    scale = (first, second)[index]
    return index, scale, (0.0, scale) if index else (scale, 0.0)


class DictionaryScorePrecision(unittest.TestCase):
    def test_rounding_tie_retains_original_double_component(self):
        a = float(1 + Fraction(1, 2**28))
        for sign in (-1, 1):
            b = sign * float(1 + Fraction(1, 2**26))
            with self.subTest(sign=sign):
                self.assertGreater(abs(b), abs(a))
                self.assertEqual((f32(a), abs(f32(b))), (1.0, 1.0))
                self.assertEqual(identity_projection(a, b, single_scores=False),
                                 (1, b, (0.0, b)))
                self.assertEqual(identity_projection(a, b, single_scores=True),
                                 (0, a, (a, 0.0)))
                self.assertNotEqual(a, f32(a))

    def test_non_tie_retains_original_double_component(self):
        a = float(1 + Fraction(1, 2**28))
        for sign in (-1, 1):
            b = sign * float(1 + Fraction(1, 2**22) + Fraction(1, 2**28))
            with self.subTest(sign=sign):
                self.assertGreater(abs(f32(b)), f32(a))
                self.assertNotEqual(b, f32(b))
                self.assertEqual(identity_projection(a, b, single_scores=False),
                                 (1, b, (0.0, b)))
                self.assertEqual(identity_projection(a, b, single_scores=True),
                                 (1, b, (0.0, b)))

    def test_half_ulp_rounds_to_even(self):
        half_ulp = Fraction(1, 2**24)
        self.assertEqual(f32(float(1 + half_ulp)), 1.0)
        self.assertEqual(f32(float(1 + half_ulp + Fraction(1, 2**26))),
                         float(1 + Fraction(1, 2**23)))

    def test_ideal_continuous_noise_ambiguity_mass(self):
        # For a=1, with identity scores and binary32 input rounding only,
        # exact vs. rounded winner can differ only for 1 < |b+sigma Z|
        # <= 1 + 2^-24.  Bound both signed intervals by the normal's
        # maximum density, independently of b.  Not a universal bound
        # on native score arithmetic or dictionary algorithms.
        sigma = 0.2
        upper = 2 * 2**-24 / (sigma * math.sqrt(2 * math.pi))
        self.assertLess(upper, 2.4e-7)
        self.assertLess(64 * 2048 * upper, 0.032)


if __name__ == "__main__":
    unittest.main()
