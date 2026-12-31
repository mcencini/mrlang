"""Fixed CPU operators, Arnoldi diagnostics and memory gates."""

import mrlang as mr
import pytest
import torch
from mrlang import _gmres


def _matrix():
    rng = torch.Generator().manual_seed(935)
    a = torch.randn(15, 15, dtype=torch.complex64, generator=rng)
    a = torch.eye(15) + 0.1 * torch.triu(a)
    b = torch.randn(15, dtype=torch.complex64, generator=rng)
    return mr.Mix(a, b.shape, axis=0), a, b


def test_restarts_and_original_residual():
    a, matrix, b = _matrix()
    r = mr.gmres(a, b, restart=3, iters=50, tol=1e-6)
    assert r.converged and r.status == "converged" and not r.breakdown
    assert r.restart == 3 and r.restarts > 0
    assert r.iterations == 3 * (r.restarts + 1)
    assert r.forward_calls == r.iterations + r.restarts + 1
    assert r.residual == pytest.approx((a(r.x) - b).cdouble().norm().item())
    assert r.residual <= 1e-6 * b.norm()
    ref = torch.linalg.solve(matrix.cdouble(), b.cdouble())
    torch.testing.assert_close(r.x, ref.cfloat(), rtol=2e-5, atol=2e-6)
    short = mr.gmres(a, b, restart=3, iters=4, tol=1e-8)
    assert not short.converged and short.status == "iteration_limit"
    assert short.iterations == 4 and short.restarts == 1
    assert short.forward_calls == 6


def test_invariant_subspace_is_not_a_success_test():
    b = torch.tensor([1, 0], dtype=torch.complex64)
    for k in (0, 1):
        a = mr.Diagonal(torch.tensor([k, 0.0]))
        r = mr.gmres(a, b, restart=2, iters=10)
        assert r.iterations == 1 and r.breakdown
        assert r.converged == bool(k)
        assert r.status == ("converged" if k else "breakdown")
        assert r.residual == 1 - k
    zero = mr.gmres(a, 0 * b, restart=2, iters=10)
    assert zero.converged and zero.iterations == zero.forward_calls == 0
    assert not zero.x.count_nonzero()


def test_nearly_dependent_complex_direction():
    rng = torch.Generator().manual_seed(935)
    q = torch.linalg.qr(torch.randn(16, 8, dtype=torch.complex128, generator=rng)).Q.T
    v = q.sum(0) + 1e-10 * torch.randn(16, dtype=q.dtype, generator=rng)
    saved = v.clone()
    h = _gmres._orthogonalize(q, v)
    torch.testing.assert_close(h @ q + v, saved)
    assert (q.conj() @ (v / v.norm())).norm() < 1e-12


def test_state_bound_precedes_basis(monkeypatch):
    a, _, b = _matrix()
    cap = mr.gmres(a, b, restart=3, iters=30).state_bytes
    assert mr.gmres(a, b, restart=3, iters=30, max_state_bytes=cap).converged
    monkeypatch.setattr(_gmres, "_run", lambda *args: pytest.fail("allocated basis"))
    with pytest.raises(MemoryError):
        mr.gmres(a, b, restart=3, iters=30, max_state_bytes=cap - 1)
    with mr.memory(budget=cap):
        with pytest.raises(MemoryError):
            mr.gmres(a, b, restart=4, iters=30)


def test_refusals():
    a, matrix, b = _matrix()
    for restart in (0, False, 2.5, 129):
        with pytest.raises(ValueError, match="restart"):
            mr.gmres(a, b, restart=restart, iters=30)
    for bad, y in (
        (a, b.clone().requires_grad_()),
        (mr.Diagonal(b.clone().requires_grad_()), b),
        (mr.Mix(matrix[:, :3], (3,), axis=0), b),
        (a, b * torch.nan),
        (a, b.cdouble()),
    ):
        with pytest.raises(ValueError):
            mr.gmres(bad, y, restart=3, iters=30)
    with pytest.raises(FloatingPointError):
        mr.gmres(mr.Diagonal(b * torch.inf), b, restart=3, iters=30)
    with pytest.raises(TypeError):
        mr.gmres(a, b, restart=3, iters=30, precond="auto")
