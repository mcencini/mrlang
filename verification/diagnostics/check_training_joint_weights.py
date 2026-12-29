"""Finite dense reference for masked quadratic training with joint weights (#283)."""

import unittest

import numpy as np


def quadratic(r, weight):
    return float(np.real(np.vdot(r, weight @ r)) / 2)


def statistics(a, b, weight):
    return a.conj().T @ weight @ a, a.conj().T @ weight @ b, quadratic(b, weight)


def normal_loss(stat, x):
    k, h, c = stat
    return float(np.real(np.vdot(x, k @ x)) / 2 - np.real(np.vdot(x, h)) + c)


def normal_gradient(stat, x):
    k, h, _ = stat
    return k @ x - h


class JointWeights(unittest.TestCase):
    def assert_close(self, actual, expect):
        np.testing.assert_allclose(actual, expect, rtol=2e-11, atol=2e-11)

    def test_mask_partition_and_independent_raw_rows(self):
        for seed in range(128):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)

                def z(shape):
                    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

                n, k = 7, 3
                a, b, x = z((n, k)), z(n), z(k)
                indices = rng.permutation(n)
                t, v = indices[:3], indices[3:]
                f = z((n, n))
                w = f.conj().T @ f + np.eye(n)
                tt, vv, tv = w[np.ix_(t, t)], w[np.ix_(v, v)], w[np.ix_(t, v)]
                rt, rv = (a @ x - b)[t], (a @ x - b)[v]
                at, av = a[t], a[v]
                st, sv = statistics(at, b[t], tt), statistics(av, b[v], vv)
                self.assert_close(normal_loss(st, x), quadratic(rt, tt))
                self.assert_close(normal_gradient(st, x), at.conj().T @ tt @ rt)
                summed = tuple(s + q for s, q in zip(st, sv, strict=True))
                cross = np.real(np.vdot(rt, tv @ rv))
                self.assert_close(
                    quadratic(a @ x - b, w), normal_loss(summed, x) + cross
                )
                cross_grad = at.conj().T @ tv @ rv + av.conj().T @ tv.conj().T @ rt
                self.assert_close(
                    a.conj().T @ w @ (a @ x - b),
                    normal_gradient(summed, x) + cross_grad,
                )

                # Block-separated weights (not necessarily diagonal within a set)
                # constitute a sufficient additive-reuse guard.
                separated = w.copy()
                separated[np.ix_(t, v)] = 0
                separated[np.ix_(v, t)] = 0
                for expected, actual in zip(
                    summed, statistics(a, b, separated), strict=True
                ):
                    self.assert_close(actual, expected)

                # Only training rows determine specified raw-subset statistics.
                edited_a, edited_b = a.copy(), b.copy()
                edited_a[v] += z((len(v), k))
                edited_b[v] += z(len(v))
                for expected, actual in zip(
                    st, statistics(edited_a[t], edited_b[t], tt), strict=True
                ):
                    np.testing.assert_array_equal(actual, expected)

                # If W is joint precision, marginal subset precision is generally
                # not the principal block W[T,T]. Schur identity is exact in
                # arithmetic; neither may be silently substituted for the other.
                covariance = np.linalg.inv(w)
                marginal = np.linalg.inv(covariance[np.ix_(t, t)])
                self.assert_close(marginal, tt - tv @ np.linalg.solve(vv, tv.conj().T))
                self.assertGreater(np.linalg.norm(tt - marginal), 1e-4)

    def test_two_row_leakage_witness(self):
        rho = 0.5
        w = np.array([[1.0, rho], [rho, 1.0]])
        # Positive square root mixes the two raw samples.
        lam, u = np.linalg.eigh(w)
        root = (u * np.sqrt(lam)) @ u.T
        self.assert_close(root.T @ root, w)
        a = np.array([[1.0], [1.0]])
        x = np.array([1.0])
        b = np.array([0.0, 0.0])
        changed = np.array([0.0, 3.0])
        def raw_first(y):
            return quadratic((a @ x - y)[:1], w[:1, :1])

        def whiten_first(y):
            return float(np.linalg.norm((root @ (a @ x - y))[:1]) ** 2 / 2)

        self.assertEqual(raw_first(b), raw_first(changed))
        self.assertGreater(abs(whiten_first(b) - whiten_first(changed)), 0.1)
        # Disjoint raw rows do not imply additive joint objective.
        r = a @ x - b
        self.assert_close(quadratic(r, w) - quadratic(r, np.eye(2)), rho)
        self.assert_close(np.linalg.inv(np.linalg.inv(w)[:1, :1]), [[0.75]])


if __name__ == "__main__":
    unittest.main()
