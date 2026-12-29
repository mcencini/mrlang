"""Independent #230 reference for the even part of a finite perturbation.

At main 0f4800bf, uncertainty._linearity uses only (up - down)/(2*step).
This reference does not import MRLang or certify the runtime. In particular,
checking one direction cannot certify local linearity even with both parts.
"""

import math
import random
import unittest
from fractions import Fraction as Q


def components(f, x, v, step):
    """Odd derivative estimate and even displacement, without cancellation."""
    up, down, base = f(x + step * v), f(x - step * v), f(x)
    return (up - down) / (2 * step), (up + down) / 2 - base


class TestLinearity(unittest.TestCase):
    def test_quadratic(self):
        # For a zero-mean Gaussian Z of variance sigma^2, Var(Z^2)=2*sigma^4.
        for sigma in (Q(1, 100), Q(1, 4), Q(2)):
            for v in (sigma, -sigma, 2 * sigma):
                for step in (Q(1), Q(1, 8)):
                    odd, even = components(lambda z: z * z, Q(0), v, step)
                    self.assertEqual(odd, 0)
                    self.assertEqual(even, (step * v) ** 2)
                    self.assertGreater(2 * sigma**4, 0)
                    # Current diagnostic returns zero when maps and off are zero.
                    current = math.inf if odd else 0.0
                    self.assertEqual(current, 0.0)

    def test_odd_and_even_are_distinct(self):
        rng = random.Random(230294)
        for _ in range(500):
            a, b, c, x, v = [Q(rng.randrange(-20, 21), 7) for _ in range(5)]
            step = Q(rng.randrange(1, 9), 8)
            f = lambda z: a * z * z + b * z + c
            odd, even = components(f, x, v, step)
            self.assertEqual(odd, (2 * a * x + b) * v)
            self.assertEqual(even, a * (step * v) ** 2)
            self.assertEqual(
                f(x + step * v) - f(x) - step * odd, even
            )
            self.assertEqual(
                f(x - step * v) - f(x) + step * odd, even
            )

    def test_single_direction_not_certificate(self):
        # A perturbation confined to one coordinate misses an orthogonal term.
        f = lambda x, y: y * y
        self.assertEqual(f(1, 0), f(-1, 0))
        self.assertEqual(f(1, 0), f(0, 0))
        self.assertNotEqual(f(0, 1), f(0, 0))


if __name__ == "__main__":
    unittest.main()
