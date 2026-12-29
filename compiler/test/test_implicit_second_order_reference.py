"""Independent executable oracle for MRLang #294 (requires NumPy).

No MRLang import, hardware, AD library, or solver implementation under test.
Real parameters, complex matrices, Hermitian positive-definite ridge system.
Run: python compiler/test/test_implicit_second_order_reference.py
"""

import unittest

import numpy as np


def adj(a):
    return a.conj().T


def system(A, y, lam):
    return adj(A) @ A + lam * np.eye(A.shape[1]), adj(A) @ y


def jet(A, y, lam):
    """Value, first derivatives, and mixed derivative at (0, 0)."""
    a, a1, a2, a12 = A
    z, z1, z2, z12 = y
    lam0, l1, l2, l12 = lam
    eye = np.eye(a.shape[1])
    K, b = system(a, z, lam0)
    K1 = adj(a1) @ a + adj(a) @ a1 + l1 * eye
    K2 = adj(a2) @ a + adj(a) @ a2 + l2 * eye
    K12 = adj(a12) @ a + adj(a1) @ a2 + adj(a2) @ a1 + adj(a) @ a12 + l12 * eye
    b1 = adj(a1) @ z + adj(a) @ z1
    b2 = adj(a2) @ z + adj(a) @ z2
    b12 = adj(a12) @ z + adj(a1) @ z2 + adj(a2) @ z1 + adj(a) @ z12
    return (K, K1, K2, K12), (b, b1, b2, b12)


def evaluate(j, s, t):
    return j[0] + s * j[1] + t * j[2] + s * t * j[3]


def solve_jet(K, b):
    k, k1, k2, k12 = K
    f, f1, f2, f12 = b
    x = np.linalg.solve(k, f)
    x1 = np.linalg.solve(k, f1 - k1 @ x)
    x2 = np.linalg.solve(k, f2 - k2 @ x)
    x12 = np.linalg.solve(k, f12 - k12 @ x - k1 @ x2 - k2 @ x1)
    return x, x1, x2, x12


def fixed_count_jet(K, b, iterations, step):
    """Differentiate the exact prescribed finite Richardson algorithm."""
    k, k1, k2, k12 = K
    f, f1, f2, f12 = b
    x, x1, x2, x12 = (np.zeros_like(f) for _ in range(4))
    for _ in range(iterations):
        # All right-hand sides use the previous iteration, simultaneously.
        x, x1, x2, x12 = (
            x + step * (f - k @ x),
            x1 + step * (f1 - k1 @ x - k @ x1),
            x2 + step * (f2 - k2 @ x - k @ x2),
            x12 + step * (f12 - k12 @ x - k1 @ x2 - k2 @ x1 - k @ x12),
        )
    return x, x1, x2, x12


def fixed_count(K, b, iterations, step):
    x = np.zeros_like(b)
    for _ in range(iterations):
        x = x + step * (b - K @ x)
    return x


def mixed_difference(fn, h):
    return (fn(h, h) - fn(h, -h) - fn(-h, h) + fn(-h, -h)) / (4 * h * h)


def first_difference(fn, h, axis):
    diff = fn(h, 0) - fn(-h, 0) if axis == 1 else fn(0, h) - fn(0, -h)
    return diff / (2 * h)


def mixed_loss(x, target):
    v, v1, v2, v12 = x
    return np.real(np.vdot(v2, v1) + np.vdot(v - target, v12))


def covariance_jet(J, C):
    j, j1, j2, j12 = J
    return (
        j @ C @ adj(j),
        j1 @ C @ adj(j) + j @ C @ adj(j1),
        j2 @ C @ adj(j) + j @ C @ adj(j2),
        j12 @ C @ adj(j) + j1 @ C @ adj(j2) + j2 @ C @ adj(j1) + j @ C @ adj(j12),
    )


def fixture(seed):
    rng = np.random.default_rng(seed)

    def rand(shape, scale):
        return scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

    A = tuple(rand((5, 3), s) for s in (0.4, 0.2, 0.2, 0.15))
    y = tuple(rand((5,), s) for s in (0.8, 0.3, 0.3, 0.25))
    lam = (1.2, 0.15, -0.19, 0.12)
    target = rand((3,), 0.7)
    noise = rand((5, 5), 0.15)
    C = noise @ adj(noise) + 0.2 * np.eye(5)
    return A, y, lam, target, C


class TestReference(unittest.TestCase):
    def assert_close(self, analytic, numerical, tolerance):
        # Absolute-scaled norm, including near-zero derivatives.
        scale = max(1.0, np.linalg.norm(np.asarray(analytic).ravel()))
        self.assertLessEqual(
            np.linalg.norm(np.asarray(analytic - numerical).ravel()) / scale, tolerance
        )

    def test_derivatives_and_covariance(self):
        for seed in range(128):
            with self.subTest(seed=seed):
                self.derivative_fixture(seed)

    def derivative_fixture(self, seed):
        A, y, lam, target, C = fixture(seed)
        K, b = jet(A, y, lam)
        x = solve_jet(K, b)
        J = solve_jet(K, tuple(adj(a) for a in A))
        V = covariance_jet(J, C)

        def problem(s, t):
            return system(evaluate(A, s, t), evaluate(y, s, t), evaluate(lam, s, t))

        def direct(s, t):
            return np.linalg.solve(*problem(s, t))

        def covariance(s, t):
            k, _ = problem(s, t)
            j = np.linalg.solve(k, adj(evaluate(A, s, t)))
            return j @ C @ adj(j)

        def loss(s, t):
            d = direct(s, t) - target
            return 0.5 * np.real(np.vdot(d, d))

        for axis in (1, 2):
            self.assert_close(x[axis], first_difference(direct, 0.0005, axis), 2e-6)
            self.assert_close(V[axis], first_difference(covariance, 0.0005, axis), 2e-6)
        for analytic, fn in (
            (x[3], direct),
            (V[3], covariance),
            (mixed_loss(x, target), loss),
        ):
            self.assert_close(analytic, mixed_difference(fn, 0.002), 1.6e-5)
            self.assert_close(analytic, mixed_difference(fn, 0.001), 4e-6)
            self.assert_close(analytic, mixed_difference(fn, 0.0005), 1e-6)

        # Reversing parameter order must commute for this smooth problem.
        def swap(j):
            return j[0], j[2], j[1], j[3]

        self.assert_close(x[3], solve_jet(swap(K), swap(b))[3], 1e-13)
        self.assert_close(V[3], adj(V[3]), 1e-13)
        self.assertGreater(np.linalg.eigvalsh(V[0])[0], 0.0)

    def test_fixed_algorithm_is_not_converged_algorithm(self):
        for seed in range(128):
            with self.subTest(seed=seed):
                self.fixed_fixture(seed)

    def fixed_fixture(self, seed):
        A, y, lam, target, _ = fixture(seed)
        K, b = jet(A, y, lam)
        implicit = solve_jet(K, b)
        step = 0.05
        n = 4
        self.assertLess(step * np.linalg.eigvalsh(K[0])[-1], 2.0)
        finite = fixed_count_jet(K, b, n, step)

        def direct(s, t):
            k, f = system(evaluate(A, s, t), evaluate(y, s, t), evaluate(lam, s, t))
            return fixed_count(k, f, n, step)

        def loss(s, t):
            d = direct(s, t) - target
            return 0.5 * np.real(np.vdot(d, d))

        self.assert_close(finite[0], direct(0.0, 0.0), 1e-13)
        self.assert_close(finite[3], mixed_difference(direct, 0.002), 1.6e-5)
        self.assert_close(finite[3], mixed_difference(direct, 0.001), 4e-6)
        self.assert_close(finite[3], mixed_difference(direct, 0.0005), 1e-6)
        self.assert_close(
            mixed_loss(finite, target), mixed_difference(loss, 0.0005), 1e-6
        )
        # Four prescribed updates are not the same program as a solve.
        self.assertGreater(np.linalg.norm(finite[3] - implicit[3]), 1e-4)
        settled = fixed_count_jet(K, b, 800, step)
        self.assert_close(settled[3], implicit[3], 1e-10)


if __name__ == "__main__":
    unittest.main()
