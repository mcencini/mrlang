"""Independent replica statistics reference (#230), not native validation.

Even Gaussian inputs can give non-Gaussian outputs. For thresholded noise,
all possible replica samples are determined by the number of successes.
Use exact rational binomial weights, not Monte Carlo or the native estimator.
"""

import math
import unittest
from fractions import Fraction


def variance_moments(n, p):
    """Mean and variance of the unbiased sample variance of Bernoulli(p)."""
    assert n >= 2 and 0 < p < 1
    distribution = [
        (
            Fraction(math.comb(n, k)) * p**k * (1 - p) ** (n - k),
            Fraction(k * (n - k), n * (n - 1)),
        )
        for k in range(n + 1)
    ]
    mean = sum(w * v for w, v in distribution)
    variance = sum(w * (v - mean) ** 2 for w, v in distribution)
    return mean, variance, distribution


class TestReplicaContract(unittest.TestCase):
    def test_exact_variance_of_sample_variance(self):
        for n in (2, 3, 5, 10, 30, 100):
            for p in (Fraction(1, 100), Fraction(1, 5), Fraction(1, 2)):
                m, v, d = variance_moments(n, p)
                sigma2 = p * (1 - p)
                mu4 = p * (1 - p) ** 4 + (1 - p) * p**4
                self.assertEqual(sum(w for w, _ in d), 1)
                self.assertEqual(m, sigma2)
                self.assertEqual(v, (mu4 - Fraction(n - 3, n - 1) * sigma2**2) / n)

    def test_rare_threshold_output(self):
        # A threshold applied to Gaussian noise can have exactly this law.
        n, p = 100, Fraction(1, 100)
        sigma = math.sqrt(float(p * (1 - p)))
        _, _, d = variance_moments(n, p)
        zero = sum(w for w, v in d if v == 0)
        mean_sd = sum(float(w) * math.sqrt(float(v)) for w, v in d)
        rmse = math.sqrt(
            sum(float(w) * (math.sqrt(float(v)) - sigma) ** 2 for w, v in d)
        )
        relative_sd = (
            math.sqrt(
                sum(float(w) * (math.sqrt(float(v)) - mean_sd) ** 2 for w, v in d)
            )
            / sigma
        )
        gaussian_error = 1 / math.sqrt(2 * (n - 1))
        self.assertEqual(zero, p**n + (1 - p) ** n)
        self.assertGreater(float(zero), 0.36)
        self.assertGreater(relative_sd, 5 * gaussian_error)
        print(
            f"p={float(p)}, n={n}: P(zero SD)={float(zero):.6f}, "
            f"relative SD={relative_sd:.6f}, relative RMSE={rmse / sigma:.6f}, "
            f"Gaussian asymptotic={gaussian_error:.6f}"
        )


if __name__ == "__main__":
    unittest.main()
