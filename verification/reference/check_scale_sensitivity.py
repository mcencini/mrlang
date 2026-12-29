"""Exact reference for scale-reparameterized nonlinear least squares (#173/#294).

For fixed data and F(x,a)=G(B(a)x), an invertible linear B maps an
unconstrained, unregularized solution branch x(a) to the same stationary
point z of G. In real coordinates let J=G'(z) B, h=B^-1 dB x.
Then d_a F=J h. The frozen Gauss-Newton normal equation is
J.T J dx=-J.T J h, and returns -h if J has full column rank. This
is also the derivative of x(a)=B(a)^-1 z, for arbitrary residual on
that branch. No such conclusion follows for data perturbations, a
ridge, constraints, a singular B, or a changing optimizer branch.

This executable oracle uses scalar B=a and a nonlinear G(z)=(z,z^2).
It checks exact rational stationary points with nonzero residual and
positive curvature, not any MRLang implementation or Lean theorem.
"""

from fractions import Fraction as Q
import itertools
import unittest


def stationary(z, r):
    # Residual (2*z*r, -r), orthogonal to G'(z)=(1, 2*z).
    return z - 2 * z * r, z * z + r


def gradient(z, y1, y2):
    return z - y1 + 2 * z * (z * z - y2)


class TestScaleSensitivity(unittest.TestCase):
    def test_scale_only_and_mixed_data(self):
        n = 0
        for z, r, a in itertools.product(
            (Q(-3, 2), Q(-1, 3), Q(1, 3), Q(1), Q(2)),
            (Q(-1, 2), Q(-1, 7), Q(1, 11), Q(1, 4)),
            (Q(-3), Q(-2, 3), Q(1, 2), Q(2), Q(5)),
        ):
            y1, y2 = stationary(z, r)
            self.assertEqual(gradient(z, y1, y2), 0)
            normal = 1 + 4 * z * z
            hessian = normal - 2 * r
            self.assertGreater(hessian, 0)
            x = z / a
            # J_x=(a,2*a*z), F_a=(x,2*z*x).
            gn_scale = -(a * x + 4 * a * z * z * x) / (a * a * normal)
            exact_scale = -z / (a * a)
            self.assertEqual(gn_scale, exact_scale)
            # Reparameterizing exactly preserves the stationary point and
            # its positive curvature, including at a perturbed scale.
            eps = Q(1, 100000)
            up, down = z / (a + eps), z / (a - eps)
            for b, value in ((a + eps, up), (a - eps, down)):
                self.assertEqual(gradient(b * value, y1, y2), 0)
                self.assertGreater(b * b * hessian, 0)
            fd = (up - down) / (2 * eps)
            self.assertLess(abs(fd - exact_scale), Q(1, 1000000))
            # Holding a fixed, implicit stationarity gives dz/dy1=1/H;
            # the frozen Gauss-Newton normal uses 1/N instead.
            exact_data = 1 / (a * hessian)
            gn_data = 1 / (a * normal)
            self.assertNotEqual(exact_data, gn_data)
            # The mismatch persists for a shared perturbation of data and a.
            self.assertNotEqual(exact_scale + exact_data, gn_scale + gn_data)
            n += 1
        self.assertEqual(n, 100)
        print(f"{n} exact stationary branch and mixed-sensitivity cases")

    def test_explicit_misfit(self):
        z, r, a = Q(1), Q(1, 4), Q(2)
        self.assertEqual(stationary(z, r), (Q(1, 2), Q(5, 4)))
        self.assertEqual(-z / a**2, Q(-1, 4))
        self.assertEqual(1 / (a * (1 + 4 * z**2 - 2 * r)), Q(1, 9))
        self.assertEqual(1 / (a * (1 + 4 * z**2)), Q(1, 10))


if __name__ == "__main__":
    unittest.main()
