"""Small independent FP64 examples for #259, opt-in problem compilation.

The fixture uses dense LAPACK only as an independent local/direct reference.
It is not a production planner, algorithm implementation or benchmark.
"""

import unittest
from dataclasses import dataclass

import numpy as np
from numpy.testing import assert_allclose


def adj(x):
    return x.conj().T


def columns(op, n):
    """Small dense oracle assembled from independent forward applications."""
    return np.column_stack([op(e).ravel() for e in np.eye(n)])


def sense(maps, acceleration):
    """Unitary DFT, regularly sampled k=0,R,2R,...; no data-space weights."""
    coils, n = maps.shape

    def forward(x):
        return np.fft.fft(maps * x, norm="ortho")[:, ::acceleration]

    def transpose(y):
        full = np.zeros((coils, n), dtype=np.complex128)
        full[:, ::acceleration] = y
        return np.sum(maps.conj() * np.fft.ifft(full, norm="ortho"), axis=0)

    return forward, transpose


def partition(groups, acceleration):
    """Image coordinate labels of the alias groups in the fixture."""
    return np.tile(np.arange(groups), acceleration)


def local_rows(regularizer, labels):
    """Sufficient exact support guard for this particular declared row model.

    Each nonzero row may involve coordinates from only one group. An
    unknown or approximately zero cross term is not a certificate.
    """
    for row in regularizer:
        if np.unique(labels[row != 0]).size > 1:
            return False
    return True


def local_sense(maps, y, acceleration, lam, regularizer):
    """Exact independent minimizers, only for the eligible local objective."""
    _, n = maps.shape
    groups = n // acceleration
    labels = partition(groups, acceleration)
    if not local_rows(regularizer, labels):
        raise ValueError("the regularizer couples different alias groups")
    if lam <= 0:
        raise ValueError("this fixture requires a positive identity shift")
    rhs = np.fft.ifft(y, norm="ortho")
    x = np.empty(n, dtype=np.complex128)
    for group in range(groups):
        block = labels == group
        r = regularizer[:, block]
        r = r[np.any(r != 0, axis=1)]
        a = maps[:, block] / np.sqrt(acceleration)
        design = np.vstack([a, np.sqrt(lam) * np.eye(acceleration), r])
        target = np.r_[rhs[:, group], np.zeros(acceleration + r.shape[0])]
        x[block] = np.linalg.lstsq(design, target, rcond=1e-12)[0]
    return x


def objective(forward, x, y, lam, regularizer):
    r = forward(x) - y
    return 0.5 * (
        np.linalg.norm(r) ** 2
        + lam * np.linalg.norm(x) ** 2
        + np.linalg.norm(regularizer @ x) ** 2
    )


def dense_reference(forward, n, y, lam, regularizer):
    design = np.vstack([columns(forward, n), np.sqrt(lam) * np.eye(n), regularizer])
    rhs = np.r_[y.ravel(), np.zeros(n + regularizer.shape[0])]
    return np.linalg.lstsq(design, rhs, rcond=1e-12)[0]


def cg_action(normal, b, x0, cap, stop):
    """Fixture-specific scalar CG; no hidden early stop in a one-step lock."""
    x = x0.copy()
    r = b - normal(x)
    p = r.copy()
    rr = np.vdot(r, r).real
    calls = 1
    for _ in range(cap):
        if rr == 0:
            break
        q = normal(p)
        calls += 1
        alpha = rr / np.vdot(p, q).real
        x += alpha * p
        r -= alpha * q
        new = np.vdot(r, r).real
        if stop is not None and np.sqrt(new) <= stop:
            break
        p = r + (new / rr) * p
        rr = new
    # Compare against a separately recomputed true residual outside CG.
    return x, calls


@dataclass(frozen=True)
class Candidate:
    method: str
    formulation: str
    supports_trace: bool
    estimated_cost: float
    working_bytes: int
    eligible: bool
    preconditioner: str = "none"


def select(candidates, method, formulation, trace, budget, preconditioner="auto"):
    """Illustrative legality filter over externally supplied estimates.

    Explicit method/formulation choices are binding. A separate delegated
    choice is the string "auto" in that field. This is not an API proposal.
    """
    admitted = [
        c
        for c in candidates
        if c.eligible
        and (method == "auto" or c.method == method)
        and (formulation == "auto" or c.formulation == formulation)
        and (not trace or c.supports_trace)
        and (preconditioner == "auto" or c.preconditioner == preconditioner)
        and c.working_bytes <= budget
    ]
    if not admitted:
        raise ValueError("no legal plan under supplied locks and budget")
    return min(admitted, key=lambda c: c.estimated_cost)


def eliminate(design_x, design_z, target):
    """Eliminate z from a coupled complex quadratic, as a dense reference.

    All original rows, including coupled regularizer rows, must be present.
    This example admits only a full-rank eliminated block. Any changed
    gauge or damping of a deficient block must be explicitly specified.
    """
    rank = np.linalg.matrix_rank(design_z)
    if rank != design_z.shape[1]:
        raise ValueError("eliminated block has no unique conditional minimizer")
    kxx = adj(design_x) @ design_x
    kxz = adj(design_x) @ design_z
    kzz = adj(design_z) @ design_z
    bx = adj(design_x) @ target
    bz = adj(design_z) @ target
    np.linalg.cholesky(kzz)
    z0 = np.linalg.solve(kzz, bz)
    zx = np.linalg.solve(kzz, adj(kxz))
    schur = kxx - kxz @ zx
    reduced_rhs = bx - kxz @ z0
    constant = 0.5 * (np.vdot(target, target) - np.vdot(bz, z0)).real
    return schur, reduced_rhs, constant, z0, zx


def complex_draw(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


class SelectionContract(unittest.TestCase):
    def test_exact_local_alias_groups(self):
        rng = np.random.default_rng(259)
        for _ in range(32):
            acceleration = int(rng.integers(2, 4))
            groups = int(rng.integers(3, 7))
            n = groups * acceleration
            maps = complex_draw(rng, (acceleration + 1, n))
            y = complex_draw(rng, (acceleration + 1, groups))
            lam = 0.2
            # A local, nonconstant quadratic penalty. No global Fourier
            # weighting, field map or nonlocal prior is silently ignored.
            reg = np.diag(rng.uniform(0.1, 0.3, size=n))
            forward, transpose = sense(maps, acceleration)
            v = complex_draw(rng, n)
            assert_allclose(
                np.vdot(forward(v), y), np.vdot(v, transpose(y)), atol=1e-12
            )
            # Independently confirm the alias groups against the DFT.
            grouped = np.empty_like(y)
            for group in range(groups):
                ix = np.arange(group, n, groups)
                grouped[:, group] = (maps[:, ix] @ v[ix]) / np.sqrt(acceleration)
            assert_allclose(grouped, np.fft.ifft(forward(v), norm="ortho"))
            best = dense_reference(forward, n, y, lam, reg)
            local = local_sense(maps, y, acceleration, lam, reg)

            def normal(x, op=forward, adjoint=transpose, lam=lam, reg=reg):
                return adjoint(op(x)) + lam * x + np.diag(reg) ** 2 * x

            b = transpose(y)
            cg, _ = cg_action(normal, b, np.zeros_like(v), cap=96, stop=1e-11)
            assert_allclose(local, best, atol=1e-10, rtol=1e-10)
            assert_allclose(cg, best, atol=1e-9, rtol=1e-9)
            assert_allclose(normal(cg), b, atol=1e-9, rtol=1e-9)
            assert_allclose(
                objective(forward, local, y, lam, reg),
                objective(forward, cg, y, lam, reg),
                atol=1e-10,
            )

    def test_coupled_regularizer_rules_out_local_split(self):
        rng = np.random.default_rng(260)
        groups, acceleration = 4, 2
        n = groups * acceleration
        maps = complex_draw(rng, (3, n))
        y = complex_draw(rng, (3, groups))
        forward, transpose = sense(maps, acceleration)
        lam = 0.3
        # A spatial nearest-neighbor difference, not an alias-group local
        # penalty. Preserve coupling in the actual objective.
        reg = 0.7 * np.diff(np.eye(n), axis=0)
        self.assertFalse(local_rows(reg, partition(groups, acceleration)))
        with self.assertRaises(ValueError):
            local_sense(maps, y, acceleration, lam, reg)
        best = dense_reference(forward, n, y, lam, reg)

        def normal(x):
            diff = (0.7**2) * np.diff(x)
            result = transpose(forward(x)) + lam * x
            result[:-1] -= diff
            result[1:] += diff
            return result

        b = transpose(y)
        cg, _ = cg_action(normal, b, np.zeros(n, dtype=complex), 80, 1e-11)
        assert_allclose(cg, best, atol=1e-10, rtol=1e-10)
        # Replacing a coupled regularizer by unrelated independent blocks
        # is a changed objective; its minimizer is demonstrably worse.
        wrong = local_sense(maps, y, acceleration, lam, np.zeros((0, n)))
        self.assertGreater(
            objective(forward, wrong, y, lam, reg)
            - objective(forward, best, y, lam, reg),
            1e-3,
        )
        self.assertGreater(np.linalg.norm(normal(wrong) - b), 1e-3)

    def test_elimination_respects_full_objective(self):
        rng = np.random.default_rng(261)
        for _ in range(32):
            # Two blocks of unknowns, coupled data and coupled penalties.
            # The last 3 rows form a nontrivial target-zero regularizer.
            a = complex_draw(rng, (8, 3))
            e = complex_draw(rng, (8, 2))
            y = np.r_[complex_draw(rng, 5), np.zeros(3)]
            k, b, c, z0, zx = eliminate(a, e, y)
            x = np.linalg.solve(k, b)
            z = z0 - zx @ x
            whole = np.linalg.lstsq(np.c_[a, e], y, rcond=1e-12)[0]
            assert_allclose(np.r_[x, z], whole, atol=1e-10, rtol=1e-10)
            for trial in (x, complex_draw(rng, 3)):
                full_residual = a @ trial + e @ (z0 - zx @ trial) - y
                full = 0.5 * np.vdot(full_residual, full_residual).real
                reduced = (0.5 * np.vdot(trial, k @ trial) - np.vdot(trial, b)).real + c
                assert_allclose(reduced, full, atol=1e-10)
                # Recovered z minimizes its own original coupled objective.
                assert_allclose(adj(e) @ full_residual, 0, atol=1e-10)

        # Deficient eliminated block: no inverse and no silently introduced
        # ridge, rank truncation, or solution convention.
        with self.assertRaises(ValueError):
            eliminate(a, np.c_[e[:, 0], e[:, 0]], y)

    def test_automatic_selection_requires_locks_and_eligibility(self):
        # Deliberately hypothetical cost units and bytes; only legality is
        # under test. "original" means iterative matrix-free normal action.
        loop = Candidate("cg", "original", True, 10.0, 1000, True)
        local = Candidate("direct", "local", False, 2.0, 2000, True)
        candidates = [loop, local]
        self.assertEqual(select(candidates, "auto", "auto", False, 3000), local)
        self.assertEqual(select(candidates, "auto", "auto", False, 1200), loop)
        self.assertEqual(select(candidates, "cg", "auto", False, 3000), loop)
        self.assertEqual(select(candidates, "auto", "original", False, 3000), loop)
        self.assertEqual(select(candidates, "auto", "auto", True, 3000), loop)
        pcg = Candidate("cg", "original", False, 1.0, 1000, True, "fixture-pd")
        # Independent permission to change the solver does not imply
        # permission to change a separately pinned preconditioner.
        self.assertEqual(
            select([loop, pcg], "cg", "original", False, 3000, "none"), loop
        )
        self.assertEqual(
            select([loop, pcg], "cg", "original", False, 3000, "auto"), pcg
        )
        with self.assertRaises(ValueError):
            select(candidates, "direct", "auto", False, 1200)
        with self.assertRaises(ValueError):
            select(candidates, "auto", "local", True, 3000)
        # Missing or failed eligibility proof excludes the cheap candidate,
        # even if it is the user's lock. Explicit refusal is not fallback.
        blocked = Candidate("direct", "local", False, 0.1, 10, False)
        self.assertEqual(select([loop, blocked], "auto", "auto", False, 3000), loop)
        with self.assertRaises(ValueError):
            select([loop, blocked], "direct", "auto", False, 3000)

        # An actually requested finite one-step CG is not the minimizer even
        # of an easy separable problem, so replacing it by a direct solver
        # changes algorithm trace, output, and its differentiation.
        k = np.diag([2.0, 5.0])
        b = np.array([3.0, -4.0])
        x0 = np.array([2.0, -2.0])
        x, calls = cg_action(lambda v: k @ v, b, x0, 1, None)
        r = b - k @ x0
        expected = x0 + (r @ r) / (r @ k @ r) * r
        assert_allclose(x, expected)
        self.assertEqual(calls, 2)  # initial residual and one product
        self.assertGreater(np.linalg.norm(x - np.linalg.solve(k, b)), 0.1)


if __name__ == "__main__":
    unittest.main()
