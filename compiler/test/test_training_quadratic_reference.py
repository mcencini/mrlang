"""Independent normal-form quadratic training oracle (#283); not MRLang AD."""

import unittest

import numpy as np


def residual_loss(A, x, b, w):
    residual = A @ x - b
    return 0.5 * np.real(np.vdot(residual, w * residual))


def residual_gradient(A, x, b, w):
    return A.conj().T @ (w * (A @ x - b))


def statistics(A, b, w, mask):
    # Apply the mask before forming anything, including the scalar constant.
    a, y, weight = A[mask], b[mask], w[mask]
    return (
        a.conj().T @ (weight[:, None] * a),
        a.conj().T @ (weight * y),
        np.real(np.vdot(y, weight * y)),
    )


def normal_loss(stat, x):
    K, h, c = stat
    return 0.5 * (np.real(np.vdot(x, K @ x)) - 2 * np.real(np.vdot(x, h)) + c)


def normal_gradient(stat, x):
    K, h, _ = stat
    return K @ x - h


def fixture(seed):
    rng = np.random.default_rng(seed)

    def z(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    A, dA = z((9, 4)), 0.2 * z((9, 4))
    x, dx = z((4,)), 0.3 * z((4,))
    b, db = z((9,)), 0.2 * z((9,))
    w = rng.uniform(0.1, 2, 9)
    dw = 0.1 * rng.uniform(-1, 1, 9)
    order = rng.permutation(9)
    train = np.zeros(9, dtype=bool)
    valid = train.copy()
    train[order[:5]] = True
    valid[order[5:]] = True
    return A, dA, x, dx, b, db, w, dw, train, valid


class QuadraticTrainingContract(unittest.TestCase):
    def assert_close(self, a, b, atol=1e-10):
        self.assertTrue(np.allclose(a, b, atol=atol, rtol=atol), (a, b))

    def test_masked_normals_and_parameter_gradients(self):
        for seed in range(128):
            with self.subTest(seed=seed):
                self.check_fixture(seed)

    def check_fixture(self, seed):
        A, dA, x, dx, b, db, w, dw, train, valid = fixture(seed)
        stat = statistics(A, b, w, train)
        self.assert_close(
            residual_loss(A[train], x, b[train], w[train]), normal_loss(stat, x)
        )
        self.assert_close(
            residual_gradient(A[train], x, b[train], w[train]),
            normal_gradient(stat, x),
        )

        def actual(t):
            return residual_loss(
                (A + t * dA)[train],
                x + t * dx,
                (b + t * db)[train],
                (w + t * dw)[train],
            )

        def recomputed(t):
            updated = statistics(A + t * dA, b + t * db, w + t * dw, train)
            return normal_loss(updated, x + t * dx)

        r = (A @ x - b)[train]
        dr = (dA @ x + A @ dx - db)[train]
        analytic = np.real(np.vdot(dr, w[train] * r)) + 0.5 * np.real(
            np.vdot(r, dw[train] * r)
        )
        h = 1e-5
        for fn in (actual, recomputed):
            self.assert_close(analytic, (fn(h) - fn(-h)) / (2 * h), 1e-7)

        # The frozen encoding/measurement/weight gradient is not the whole one.
        frozen = np.real(np.vdot(dx, normal_gradient(stat, x)))
        self.assertGreater(abs(analytic - frozen), 1e-6)

        # Change only held-out samples and coefficients: training must not change.
        edited_b = b.copy()
        edited_A = A.copy()
        edited_w = w.copy()
        edited_b[valid] += 100 + 50j
        edited_A[valid] += 15j
        edited_w[valid] *= 7
        edited = statistics(edited_A, edited_b, edited_w, train)
        for old, new in zip(stat, edited, strict=True):
            np.testing.assert_array_equal(old, new)
        self.assert_close(normal_gradient(stat, x), normal_gradient(edited, x))
        self.assert_close(normal_loss(stat, x), normal_loss(edited, x))
        self.assertGreater(
            abs(
                residual_loss(edited_A[valid], x, edited_b[valid], edited_w[valid])
                - residual_loss(A[valid], x, b[valid], w[valid])
            ),
            1.0,
        )

        # A disjoint, additive mask partition with the same weights and indexing.
        valstat = statistics(A, b, w, valid)
        full = statistics(A, b, w, train | valid)
        total = tuple(a + v for a, v in zip(stat, valstat, strict=True))
        for a, v in zip(full, total, strict=True):
            self.assert_close(a, v)
        # Intentionally do NOT use this full aggregate for training.
        self.assertGreater(
            np.linalg.norm(normal_gradient(full, x) - normal_gradient(stat, x)), 1e-3
        )

    def test_cancellation(self):
        # Representable difference in FP32, but the expanded loss loses it.
        A = np.eye(2, dtype=np.float32)
        b = np.array([10000.0, -10000.0], dtype=np.float32)
        x = b + np.array([0.125, -0.125], dtype=np.float32)
        w = np.ones(2, dtype=np.float32)
        direct = residual_loss(A, x, b, w)
        stat = statistics(A, b, w, np.ones(2, dtype=bool))
        expanded = normal_loss(stat, x)
        self.assertEqual(direct, 0.015625)
        self.assertNotEqual(float(expanded), float(direct))
        self.assert_close(normal_gradient(stat, x), residual_gradient(A, x, b, w))


if __name__ == "__main__":
    unittest.main()
