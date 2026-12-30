"""Small independent FP64 examples for #290's singular-system contract.

No native solver, automatic choice or change of production semantics.
Run directly with Python and NumPy; the dense references are not production
algorithms or rank/compatibility tolerance recommendations.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose


def adj(x):
    return x.conj().T


def projector(n):
    """The supplied columns are a complete orthonormal null-space basis."""
    return np.eye(n.shape[0]) - n @ adj(n)


def representative(x, n, c, target):
    """Change only the null-space representative, if c^H n is invertible."""
    return x + n @ np.linalg.solve(adj(c) @ n, target - adj(c) @ x)


def compatibility(n, b):
    """The exact condition is n^H b == 0; return the defect, not permission."""
    return np.linalg.norm(adj(n) @ b)


def reduced_solution(k, b, q, n, tolerance):
    """Explicit solve on a supplied orthonormal complement of the kernel.

    Test-only compatibility check for known finite matrices. An incompatible
    b is rejected. This function never chooses a replacement RHS.
    """
    if compatibility(n, b) > tolerance:
        raise ValueError("incompatible RHS: nonzero null-space component")
    return q @ np.linalg.solve(adj(q) @ k @ q, adj(q) @ b)


def svd_solution(a, y):
    """Independent least-squares/direct SVD reference for our known rank."""
    # These synthetic graph fixtures have no near-threshold singular values.
    return np.linalg.lstsq(a, y, rcond=1e-12)[0]


def masked_encoding(rng):
    """Disconnected 1-D finite differences, with complex phase gauges.

    Each component is a path. Missing edges split components; singletons
    are allowed. D acts on x after demodulation by a fixed unit phase.
    """
    n = 8
    phase = rng.choice([1, 1j, -1, -1j], size=n)
    # Force at least two active edges and at least one masked edge.
    edges = rng.integers(0, 2, size=n - 1).astype(bool)
    edges[:2] = True
    edges[2] = False
    components = np.r_[0, np.cumsum(~edges)]
    count = int(components[-1] + 1)
    null = np.zeros((n, count), dtype=np.complex128)
    anchors = np.zeros_like(null)
    for k in range(count):
        inds = np.flatnonzero(components == k)
        null[inds, k] = phase[inds] / np.sqrt(inds.size)
        anchors[inds[0], k] = phase[inds[0]]
    d = np.zeros((int(edges.sum()) + 1, n), dtype=np.complex128)
    for j, i in enumerate(np.flatnonzero(edges)):
        d[j, i] = -phase[i].conjugate()
        d[j, i + 1] = phase[i + 1].conjugate()
    # Duplicate one measurement, so incompatible rectangular data can have
    # a nonzero left-null-space component even where b = D^H y is compatible.
    d[-1] = d[0]
    return d, null, anchors


class NullspaceContract(unittest.TestCase):
    def test_masked_complex_least_squares(self):
        rng = np.random.default_rng(290)
        for _ in range(64):
            d, null, anchors = masked_encoding(rng)
            p = projector(null)
            # Complete QR here constructs a dense independent complement,
            # not a suggestion to materialize P or Q in the compiler.
            full_q, _ = np.linalg.qr(null, mode="complete")
            q = full_q[:, null.shape[1] :]
            assert_allclose(adj(null) @ null, np.eye(null.shape[1]), atol=1e-12)
            assert_allclose(d @ null, 0, atol=1e-12)
            assert_allclose(adj(p), p, atol=1e-12)
            assert_allclose(p @ p, p, atol=1e-12)
            assert_allclose(q @ adj(q), p, atol=1e-12)
            self.assertEqual(np.linalg.matrix_rank(d), q.shape[1])

            x = rng.normal(size=d.shape[1]) + 1j * rng.normal(size=d.shape[1])
            y = d @ x
            # This left-null mode preserves b but changes the minimum
            # possible data residual. No exact solution matches these data.
            y[0] += 0.75
            y[-1] -= 0.75
            k = adj(d) @ d
            b = adj(d) @ y
            self.assertLess(compatibility(null, b), 1e-11)
            x_min = reduced_solution(k, b, q, null, 1e-11)
            x_svd = svd_solution(d, y)
            assert_allclose(x_min, x_svd, atol=1e-10, rtol=1e-10)
            assert_allclose(adj(null) @ x_min, 0, atol=1e-12)
            data_residual = d @ x_min - y
            assert_allclose(adj(d) @ data_residual, 0, atol=1e-10)
            assert_allclose(np.linalg.norm(data_residual), 0.75 * np.sqrt(2))

            # An independently requested phase-aware anchor per component
            # selects a different minimizer without changing fit/normal RHS.
            g = np.ones(null.shape[1]) * (3 + 2j)
            x_g = representative(x_min, null, anchors, g)
            assert_allclose(adj(anchors) @ x_g, g, atol=1e-12)
            assert_allclose(d @ x_g, d @ x_min, atol=1e-10)
            assert_allclose(k @ x_g, b, atol=1e-10)
            self.assertGreater(np.linalg.norm(x_g), np.linalg.norm(x_min))
            # Independent verification: min Euclidean norm vs fixed anchor.
            assert_allclose(
                np.linalg.norm(x_g) ** 2,
                np.linalg.norm(x_min) ** 2 + np.linalg.norm(x_g - x_min) ** 2,
            )

    def test_singular_system_must_refuse_incompatible_rhs(self):
        k = np.diag([2.0, 0.0, 0.0])
        null = np.eye(3)[:, 1:]
        q = np.eye(3)[:, :1]
        p = projector(null)
        b = np.array([4.0, 3.0, -4.0])
        self.assertEqual(compatibility(null, b), 5.0)
        with self.assertRaises(ValueError):
            reduced_solution(k, b, q, null, 1e-12)

        # A separately authorized projection gives a different RHS;
        # it solves the original equation only when b is compatible.
        b_projected = p @ b
        projected = reduced_solution(k, b_projected, q, null, 1e-12)
        assert_allclose(k @ projected - b_projected, 0)
        original_residual = k @ projected - b
        self.assertEqual(np.linalg.norm(original_residual), 5.0)
        assert_allclose(adj(k) @ original_residual, 0)
        assert_allclose(p @ original_residual, 0)
        # Least-squares for Kx ~ b is a legitimate different requested
        # problem; it has the same residual lower bound, but not zero.
        assert_allclose(svd_solution(k, b), projected)
        for x in (np.zeros(3), np.array([1.0, 2.0, 3.0]), projected):
            self.assertGreaterEqual(np.linalg.norm(k @ x - b), 5.0)
        # A diagonal shift removes the singularity by changing the model.
        regularized = np.linalg.solve(k + np.eye(3), b)
        self.assertEqual(regularized[1], 3.0)
        self.assertGreater(np.linalg.norm(k @ regularized - b), 5.0)

    def test_warm_start_and_preconditioned_representative(self):
        k = np.diag([2.0, 0.0])
        null = np.eye(2)[:, 1:]
        p = projector(null)
        b = np.array([4.0, 0.0])
        x_min = svd_solution(k, b)
        assert_allclose(x_min, [2.0, 0.0])

        # One exact, unpreconditioned CG step from x0=(0,7) solves
        # the range coordinate but preserves the initial gauge.
        x0 = np.array([0.0, 7.0])
        r = b - k @ x0
        alpha = (r @ r) / (r @ k @ r)
        warm = x0 + alpha * r
        assert_allclose(warm, [2.0, 7.0])
        assert_allclose(k @ warm, b)

        # One exact PCG step from zero with a fixed SPD inverse
        # preconditioner can introduce an entirely different representative.
        m = np.array([[2.0, 1.0], [1.0, 2.0]])
        np.linalg.cholesky(m)
        z = m @ b
        alpha = (b @ z) / (z @ k @ z)
        pcg = alpha * z
        assert_allclose(pcg, [2.0, 1.0])
        assert_allclose(k @ pcg, b)
        # PCG's preconditioned metric selects a different representative.
        assert_allclose(adj(null) @ np.linalg.solve(m, pcg), 0, atol=1e-12)
        self.assertNotEqual(np.linalg.norm(pcg), np.linalg.norm(x_min))
        # A small backward error / equal true residual cannot resolve
        # which gauge was requested.
        assert_allclose(k @ x_min, k @ pcg)
        self.assertFalse(np.allclose(null @ adj(null) @ z, 0))

        # In a separately selected range-restricted contract the inverse
        # preconditioner is P M P, HPD on range(P), singular on the full
        # space. Check positivity in those coordinates, not globally.
        restricted = p @ m @ p
        assert_allclose(restricted @ null, 0)
        assert_allclose(restricted @ b, p @ z)
        self.assertGreater(restricted[0, 0], 0)
        self.assertEqual(np.linalg.matrix_rank(restricted), 1)
        z_good = restricted @ b
        alpha = (b @ z_good) / (z_good @ k @ z_good)
        assert_allclose(alpha * z_good, x_min)
        # No algorithm change is permissible without an explicit request.

        # A zero RHS still permits an initial null-space component.
        x0_null = np.array([0.0, 7.0])
        assert_allclose(k @ x0_null, np.zeros(2))
        self.assertNotEqual(np.linalg.norm(x0_null), 0.0)

    def test_extra_constraint_is_not_just_gauge(self):
        k = np.diag([2.0, 0.0])
        b = np.array([4.0, 0.0])
        null = np.eye(2)[:, 1:]
        x_min = svd_solution(k, b)
        # A valid gauge x[0] + x[1] = 3 is invertible on the null space.
        c = np.ones((2, 1))
        x = representative(x_min, null, c, np.array([3.0]))
        assert_allclose(x, [2.0, 1.0])
        assert_allclose(k @ x, b)
        # But x[0] = 3 changes the determined coordinate. No null
        # representative meets it: it changes or makes infeasible the
        # scientific problem, rather than merely selecting a gauge.
        c = np.eye(2)[:, :1]
        self.assertEqual((adj(c) @ null).item(), 0.0)
        with self.assertRaises(np.linalg.LinAlgError):
            representative(x_min, null, c, np.array([3.0]))

    def test_moving_null_space_derivative(self):
        # K(t) = v v^T, b(t) = v, minimum norm x(t) = v, where
        # v = (cos(t), sin(t)). Rank is constantly one.
        v = np.array([1.0, 0.0])
        dv = np.array([0.0, 1.0])
        k = np.outer(v, v)
        dk = np.outer(dv, v) + np.outer(v, dv)
        x = v.copy()
        # The differentiated equation alone has RHS zero. Choosing its
        # minimum-norm solution would falsely give dx=0.
        rhs = dv - dk @ x
        assert_allclose(rhs, 0)
        assert_allclose(svd_solution(k, rhs), 0)
        # The gauge/orthogonality equation n(t)^T x(t) = 0 moves too.
        # n=(-sin(t),cos(t)): n^T dx = -dn^T x = 1.
        null = np.array([0.0, 1.0])
        dnull = np.array([-1.0, 0.0])
        assert_allclose(k @ dv, rhs)
        assert_allclose(null @ dv, -dnull @ x)

        # Independent SVD solution and FD of the actual requested gauge.
        def solution(t):
            w = np.array([np.cos(t), np.sin(t)])
            return svd_solution(np.outer(w, w), w)

        for h in (1e-4, 1e-5, 1e-6):
            fd = (solution(h) - solution(-h)) / (2 * h)
            assert_allclose(fd, dv, atol=2e-8, rtol=2e-8)


if __name__ == "__main__":
    unittest.main()
