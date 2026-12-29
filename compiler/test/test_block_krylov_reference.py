"""Small dense FP64 multi-RHS numerical contracts for #260.

This is an executable independent reference, NOT a test of a production block
solver. NumPy only: scalar PCG, independently batched PCG and a coupled,
rank-revealing block Galerkin reference. Nothing here selects an mrlang solver.
"""

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Result:
    x: np.ndarray
    trace: list
    counts: np.ndarray
    stopped: np.ndarray
    residual: np.ndarray


def norm_columns(x):
    return np.linalg.norm(x, axis=0)


def controls(b, rtol, atol, check):
    m = b.shape[1]
    return (
        np.broadcast_to(rtol, (m,)) * norm_columns(b) + np.broadcast_to(atol, (m,)),
        np.broadcast_to(check, (m,)),
    )


def scalar_pcg(a, b, x0, inverse, iters, limit, check):
    """Independent scalar recurrence; scheduled checks happen after a step.

    limit=None pins the finite iteration count. Exactly zero search
    directions are no-ops (no 0/0). This FP64 fixture is not the native
    solver's rounding guard, part tolerances or stop implementation.
    """
    x = x0.copy()
    r = b - a @ x
    z = r.copy() if inverse is None else inverse @ r
    p = z.copy()
    gamma = np.vdot(r, z).real
    trace, stopped = [x.copy()], False
    for step in range(1, iters + 1):
        q = a @ p
        curvature = np.vdot(p, q).real
        assert gamma == 0 or curvature > 0
        alpha = gamma / curvature if gamma else 0
        x += alpha * p
        r -= alpha * q
        trace.append(x.copy())
        if limit is not None and step % check == 0 and np.linalg.norm(r) <= limit:
            stopped = True
            break
        z = r.copy() if inverse is None else inverse @ r
        next_gamma = np.vdot(r, z).real
        p = z + (next_gamma / gamma if gamma else 0) * p
        gamma = next_gamma
    return trace, stopped, np.linalg.norm(b - a @ x)


def independent_batch(a, b, x0, inverse, iters, rtol, atol, check, *, fixed=False):
    """Shared matrix applications, but every PCG scalar and status is per RHS."""
    limit, interval = controls(b, rtol, atol, check)
    x = x0.copy()
    r = b - a @ x
    z = r.copy() if inverse is None else inverse @ r
    p = z.copy()
    gamma = np.sum(r.conj() * z, axis=0).real
    active = np.ones(b.shape[1], dtype=bool)
    stopped = np.zeros_like(active)
    counts = np.zeros(b.shape[1], dtype=int)
    trace = [x.copy()]
    for step in range(1, iters + 1):
        j = np.flatnonzero(active)
        if not len(j):
            break
        q = a @ p[:, j]
        curvature = np.sum(p[:, j].conj() * q, axis=0).real
        assert np.all((gamma[j] == 0) | (curvature > 0))
        alpha = np.divide(
            gamma[j], curvature, out=np.zeros(len(j)), where=gamma[j] != 0
        )
        x[:, j] += p[:, j] * alpha
        r[:, j] -= q * alpha
        counts[j] = step
        trace.append(x.copy())
        if not fixed:
            done = (step % interval[j] == 0) & (norm_columns(r[:, j]) <= limit[j])
            stopped[j[done]] = True
            active[j[done]] = False
        j = np.flatnonzero(active)
        if not len(j):
            break
        z = r[:, j] if inverse is None else inverse @ r[:, j]
        next_gamma = np.sum(r[:, j].conj() * z, axis=0).real
        beta = np.divide(
            next_gamma, gamma[j], out=np.zeros(len(j)), where=gamma[j] != 0
        )
        p[:, j] = z + p[:, j] * beta
        gamma[j] = next_gamma
    return Result(x, trace, counts, stopped, norm_columns(b - a @ x))


def require_hpd(a):
    """Dense numerical check for these examples, not a matrix-free proof."""
    if not np.all(np.isfinite(a)) or not np.array_equal(a, a.conj().T):
        raise ValueError("the reference requires a finite Hermitian matrix")
    try:
        np.linalg.cholesky(a)
    except np.linalg.LinAlgError as e:
        raise ValueError("the reference requires positive definiteness") from e


def coupled_block(a, b, x0, iters, rtol, atol, check, rank_rtol=1e-12):
    """Unpreconditioned full-basis block Krylov Galerkin reference.

    Expand a shared space with rank-revealing SVD; solve Q^H A Q on that
    space. This is intentionally a small dense reference, not a proposed
    short-recurrence block-CG or production rank-selection policy.
    """
    require_hpd(a)
    limit, interval = controls(b, rtol, atol, check)
    n, m = b.shape
    x = x0.copy()
    r0 = b - a @ x0
    lengths = norm_columns(r0)
    # Normalize nonzero columns separately, so a small independent RHS is
    # not lost just because another RHS has huge amplitude.
    seed = np.divide(r0, lengths, out=np.zeros_like(r0), where=lengths != 0)
    basis = np.empty((n, 0), dtype=b.dtype)
    counts = np.zeros(m, dtype=int)
    active = np.ones(m, dtype=bool)
    stopped = np.zeros(m, dtype=bool)
    trace, ranks = [x.copy()], []
    for step in range(1, iters + 1):
        j = np.flatnonzero(active)
        if not len(j):
            break
        scale = np.linalg.norm(seed, ord=2)
        for _ in range(2):
            seed -= basis @ (basis.conj().T @ seed)
        u, s, _ = np.linalg.svd(seed, full_matrices=False)
        rank = min(n - basis.shape[1], int(np.count_nonzero(s > rank_rtol * scale)))
        if rank:
            fresh = u[:, :rank]
            basis = np.column_stack((basis, fresh))
            ranks.append(rank)
            gram = basis.conj().T @ a @ basis
            rhs = basis.conj().T @ r0[:, j]
            x[:, j] = x0[:, j] + basis @ np.linalg.solve(gram, rhs)
        counts[j] = step
        trace.append(x.copy())
        # True residual per requested RHS. Exhaustion forces a final check:
        # rank loss alone is never synonymous with convergence.
        residual = norm_columns(b[:, j] - a @ x[:, j])
        done = ((step % interval[j] == 0) | (rank == 0)) & (residual <= limit[j])
        stopped[j[done]] = True
        active[j[done]] = False
        if not rank:
            break
        seed = a @ fresh
    return Result(x, trace, counts, stopped, norm_columns(b - a @ x)), ranks


@dataclass(frozen=True)
class Contract:
    """A conservative grouping oracle for these fixtures, not a public API."""

    matrix: np.ndarray
    inverse: np.ndarray | None = None
    dependency: tuple = ()
    fixed_operator: bool = True
    algorithm: str = "cg"
    allow_coupling: bool = False
    scalar_trace: bool = False


def same_operator(requests):
    if not requests:
        return False
    first = requests[0]
    return all(
        r.fixed_operator
        and r.dependency == first.dependency
        and r.matrix.dtype == first.matrix.dtype
        and np.array_equal(r.matrix, first.matrix)
        for r in requests
    )


def allow_block(requests):
    # This fixture supports a shared HPD matrix, without preconditioning, in
    # an explicitly permitted solution mode. Other modes need their own proof.
    if not same_operator(requests) or not all(
        r.allow_coupling
        and r.algorithm in ("block", "auto")
        and not r.scalar_trace
        and r.inverse is None
        for r in requests
    ):
        return False
    try:
        require_hpd(requests[0].matrix)
    except ValueError:
        return False
    return True


def test_independent_trace_and_status():
    rng = np.random.default_rng(260)
    # A finite shared HPD problem with mixed scales, duplicate vectors, zero
    # b and some nearly-eigenvector RHS, nonzero starts and a fixed inverse.
    a = np.diag([1, 2, 4, 8, 16, 32, 64]).astype(complex)
    b = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    b[:, 0] = 0
    b[0, 0] = 1
    b[:, 1] = 0
    b[:, 2] = b[:, 3]
    b[:, 4] *= 1e-10
    b[:, 5] *= 1e7
    x0 = np.zeros_like(b)
    x0[:, 3] = 0.02 * b[:, 3]
    x0[:, 6] = 0.01 * b[:, 6]
    limits = np.array([1e-12, 1e-12, 1e-9, 1e-3, 1e-10, 1e-7, 1e-8])
    intervals = np.array([1, 3, 1, 2, 1, 2, 3])
    thresholds, _ = controls(b, limits, 0, intervals)
    inverse = np.diag([1, 1, 0.8, 0.9, 0.2, 0.8, 0.9]).astype(complex)
    for fixed in (False, True):
        for prec in (None, inverse):
            # Also check a short cap: some lanes must report stopped=False.
            cap = 4 if fixed else 9
            batched = independent_batch(
                a, b, x0, prec, cap, limits, 0, intervals, fixed=fixed
            )
            for j in range(b.shape[1]):
                scalar, stopped, residual = scalar_pcg(
                    a,
                    b[:, j],
                    x0[:, j],
                    prec,
                    cap,
                    None if fixed else thresholds[j],
                    intervals[j],
                )
                assert batched.counts[j] == len(scalar) - 1
                assert batched.stopped[j] == stopped
                # Every finite iterate, not just the converged solution.
                for k, x in enumerate(batched.trace):
                    expected = scalar[min(k, len(scalar) - 1)]
                    scale = max(np.linalg.norm(b[:, j]), np.linalg.norm(x0[:, j]))
                    assert np.linalg.norm(x[:, j] - expected) <= 2e-12 * scale, (
                        j,
                        k,
                        fixed,
                    )
                    if k > batched.counts[j]:
                        np.testing.assert_array_equal(x[:, j], batched.x[:, j])
                np.testing.assert_allclose(
                    batched.residual[j],
                    residual,
                    atol=1e-10 * np.linalg.norm(b[:, j]),
                    rtol=0,
                )
            if fixed:
                assert np.all(batched.counts == cap)
                assert not batched.stopped.any()
            else:
                assert batched.counts[0] == 1
                assert batched.counts[1] == 3
                assert np.unique(batched.counts).size > 1

    short = independent_batch(a, b, x0, None, 1, limits, 0, intervals)
    assert short.stopped[0]
    assert not short.stopped[2]
    assert short.residual[2] > thresholds[2]


def test_coupled_block_rank_and_freeze():
    a = np.diag([1, 2, 4, 8, 16, 32]).astype(complex)
    b = np.zeros((6, 5), complex)
    b[:, 0] = [1, 0, 0, 0, 0, 0]
    b[:, 1] = [0, 1 + 1j, 2, 3j, 0, 0]
    b[:, 2] = b[:, 1]  # repeated RHS counts as its own requested result
    b[:, 3] = [0, 0, 0, 1, 1j, 2]
    # Last RHS is exactly zero and starts at zero.
    x0 = np.zeros_like(b)
    rtol = 1e-12
    block, ranks = coupled_block(a, b, x0, 6, rtol, 0, 1)
    assert ranks[0] == 3  # rank-deficient initial block
    assert sum(ranks) <= len(a)
    assert block.stopped.all(), block.residual
    assert block.counts[0] == block.counts[4] == 1
    assert max(block.counts) > 1
    np.testing.assert_allclose(block.x, np.linalg.solve(a, b), atol=1e-13)
    np.testing.assert_allclose(block.x[:, 1], block.x[:, 2], atol=1e-14)
    np.testing.assert_array_equal(block.x[:, 4], 0)
    for j in range(b.shape[1]):
        for x in block.trace[block.counts[j] :]:
            np.testing.assert_array_equal(x[:, j], block.x[:, j])
    # Coupling produces a different finite-step algorithm even with the same
    # starting vectors, system, check interval and tolerance.
    independent = independent_batch(a, b, x0, None, 1, rtol, 0, 1)
    assert np.linalg.norm(independent.x[:, 1] - block.trace[1][:, 1]) > 1e-3

    # A weak (nearly dependent) direction lost to rank truncation must not be
    # mislabeled solved. Preserve its original requested residual and status.
    a = np.diag([2, 6, 8]).astype(complex)
    b = np.array([[1, 1], [0, 1e-10], [0, 0]], dtype=complex)
    result, ranks = coupled_block(
        a, b, np.zeros_like(b), 4, [1e-8, 1e-13], 0, 1, rank_rtol=1e-8
    )
    assert ranks == [1]
    assert result.stopped.tolist() == [True, False]
    assert result.residual[1] > 1e-13


def random_hpd_cases():
    boundary_differences = 0
    rng = np.random.default_rng(7260)
    for trial in range(64):
        n = int(rng.integers(3, 13))
        m = int(rng.integers(1, 7))
        q = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        a = q @ q.conj().T + n * np.eye(n)
        a = (a + a.conj().T) / 2
        b = rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))
        start = 0.1 * (rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m)))
        if m > 1:
            b[:, 1] = b[:, 0]
            start[:, 1] = start[:, 0]
        if m > 2:
            b[:, 2] = 0
            start[:, 2] = 0
        if m > 3:
            b[:, 3] *= 1e-6
            start[:, 3] *= 1e-6
        if m > 4:
            b[:, 4] = 0  # nonzero supplied start, positive absolute tolerance
        rtol, atol = 1e-10, 1e-13
        interval = int(rng.integers(1, 4))
        expected = np.linalg.solve(a, b)
        inverse = np.diag(1 / a.diagonal().real)
        independent = independent_batch(
            a, b, start, inverse, 2 * n + 4, rtol, atol, interval
        )
        block, _ = coupled_block(a, b, start, n + 2, rtol, atol, interval)
        limit, _ = controls(b, rtol, atol, interval)
        for result in (independent, block):
            assert result.stopped.all(), trial
            # Verify against the actual system, not an iteration's recursively
            # updated residual nor against another iterative solver.
            assert np.all(result.residual <= limit + 1e-14 * norm_columns(b)), trial
            np.testing.assert_allclose(result.x, expected, rtol=1e-8, atol=1e-11)
        # The scalar and batch reference intentionally use independent NumPy
        # reductions. A stopping decision near roundoff need not be bitwise
        # invariant to their different reduction orders.
        short = min(3, n - 1)
        pinned = independent_batch(
            a, b, start, inverse, short, rtol, atol, interval, fixed=True
        )
        for j in range(m):
            scalar, done, true_residual = scalar_pcg(
                a, b[:, j], start[:, j], inverse, 2 * n + 4, limit[j], interval
            )
            assert done and true_residual <= limit[j] + 1e-14 * norm_columns(b)[j]
            if independent.counts[j] != len(scalar) - 1:
                boundary_differences += 1
                k = min(independent.counts[j], len(scalar) - 1)
                # The earlier check must actually be near the threshold for
                # both paths, rather than a global stop or skipped iteration.
                for x in (scalar[k], independent.trace[k][:, j]):
                    assert np.linalg.norm(b[:, j] - a @ x) <= 4 * limit[j]
            fixed_scalar, _, _ = scalar_pcg(
                a, b[:, j], start[:, j], inverse, short, None, interval
            )
            scale = np.linalg.norm(b[:, j]) + np.linalg.norm(start[:, j])
            for k, x in enumerate(pinned.trace):
                assert np.linalg.norm(x[:, j] - fixed_scalar[k]) <= 1e-12 * scale, (
                    trial,
                    j,
                    k,
                )
    return boundary_differences


def test_random_hpd():
    random_hpd_cases()


def test_frobenius_not_per_rhs_and_probe_multiplicity():
    # A large exactly solved RHS masks a completely unsolved weak one.
    a = np.eye(2)
    b = np.array([[1e8, 0.0], [0.0, 1.0]])
    bad = np.array([[1e8, 0.0], [0.0, 0.0]])
    r = b - a @ bad
    assert np.linalg.norm(r) <= 1e-6 * np.linalg.norm(b)
    assert norm_columns(r)[1] > 1e-6 * norm_columns(b)[1]

    # Repeated draws remain distinct sample IDs with their original weight.
    # Batching or rank deflation may share calculation, not change moments.
    a = np.diag([1.0, 2.0]).astype(complex)
    draws = np.array([[1, 1, 0], [1j, 1j, 1]], dtype=complex)
    block, _ = coupled_block(a, draws, np.zeros_like(draws), 2, 1e-12, 0, 1)
    assert block.stopped.all()
    solved = np.linalg.solve(a, draws)
    expected = sum(np.outer(x, x.conj()) for x in solved.T) / len(solved.T)
    actual = block.x @ block.x.conj().T / draws.shape[1]
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    deduplicated = solved[:, [0, 2]]
    assert np.linalg.norm(expected - deduplicated @ deduplicated.conj().T / 2) > 0.1


def test_safe_eligibility_and_changed_projection():
    a = np.diag([2.0, 4.0, 8.0]).astype(complex)
    locked = Contract(a, dependency=("encoding", 1, "rho", 1.0))
    assert same_operator([locked, locked])  # independent batching permitted
    assert not allow_block([locked, locked])
    opt = replace(locked, algorithm="block", allow_coupling=True)
    assert allow_block([opt, opt])
    assert not allow_block([opt, replace(opt, scalar_trace=True)])
    assert not allow_block([opt, replace(opt, fixed_operator=False)])
    assert not allow_block([opt, replace(opt, inverse=np.eye(3))])
    assert not allow_block([opt, replace(opt, dependency=("encoding", 2))])
    changed = a + np.eye(3)
    assert not same_operator([opt, replace(opt, matrix=changed)])
    for matrix in (
        np.diag([0, 1, 2]),
        np.diag([-1, 1, 2]),
        np.array([[1, 2], [0, 1]]),
    ):
        request = replace(opt, matrix=matrix)
        assert not allow_block([request, request])

    # A recycled vector is reusable as a direction, not as the old projected
    # matrix. This augmentation is not a full recycling solver.
    q = np.array([[1], [1], [0]], dtype=complex) / np.sqrt(2)
    b = q * 2
    old_gram = q.conj().T @ a @ q
    new_gram = q.conj().T @ changed @ q
    stale = q @ np.linalg.solve(old_gram, q.conj().T @ b)
    projected = q @ np.linalg.solve(new_gram, q.conj().T @ b)
    assert np.linalg.norm(q.conj().T @ (b - changed @ stale)) > 1e-2
    np.testing.assert_allclose(q.conj().T @ (b - changed @ projected), 0, atol=1e-14)
    # Even the new Galerkin correction needs a full true residual check.
    assert np.linalg.norm(b - changed @ projected) > 1e-2


if __name__ == "__main__":
    test_independent_trace_and_status()
    test_coupled_block_rank_and_freeze()
    differences = random_hpd_cases()
    test_frobenius_not_per_rhs_and_probe_multiplicity()
    test_safe_eligibility_and_changed_projection()
    print("5 multi-RHS/block Krylov reference checks passed (64 random HPD systems)")
    print(f"Near-threshold scalar/batch iteration-count differences: {differences}")
