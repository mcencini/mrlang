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


def _native_cpu():
    if not hasattr(_gmres.solver_library("cpu"), "mrlang_cpu_gmres"):
        pytest.skip("requires a CPU solver library with native GMRES")


@pytest.mark.parametrize("restart,iters", [(3, 4), (5, 40), (128, 20)])
def test_bound_program_and_old_library(monkeypatch, restart, iters):
    _native_cpu()
    a, _, b = _matrix()
    # The operator ABI expects contiguous, physical complex64 entries.
    b = torch.stack((b, b), dim=1)[:, 1].conj()
    saved = b.clone()
    opts = dict(restart=restart, iters=iters, tol=1e-6)
    programs = []
    program = _gmres._native.Program

    def bind(op, pool):
        programs.append(op)
        return program(op, pool)

    monkeypatch.setattr(_gmres._native, "Program", bind)
    native = mr.gmres(a, b, **opts)
    assert programs == [a]
    monkeypatch.setattr(_gmres, "solver_library", lambda kind: object())
    previous = mr.gmres(a, b, **opts)
    assert programs == [a]
    torch.testing.assert_close(b, saved)
    torch.testing.assert_close(native.x, previous.x, atol=2e-6, rtol=2e-6)
    assert native[1:7] == previous[1:7]
    assert native.forward_calls == previous.forward_calls
    assert native.state_bytes == previous.state_bytes
    true = (b.cdouble() - a(native.x).cdouble()).norm()
    assert native.residual == pytest.approx(float(true), abs=1e-10)
    assert native.converged == (true <= opts["tol"] * b.cdouble().norm())


def test_native_projected_failure_propagates(monkeypatch):
    _native_cpu()
    a, _, b = _matrix()

    def failed(*args):
        raise RuntimeError("small SVD failed")

    monkeypatch.setattr(_gmres, "_project", failed)
    with pytest.raises(RuntimeError, match="small SVD failed"):
        mr.gmres(a, b, restart=5, iters=10)


def test_native_rebinds_after_weight_update_and_checks_small_load(monkeypatch):
    _native_cpu()
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0])
    a = mr.Diagonal(weights)
    b = torch.tensor([1j, 2, -1, 2j], dtype=torch.complex64) * 1e-30

    def forbidden(*args):
        pytest.fail("unexpected Python fallback")

    monkeypatch.setattr(_gmres, "_python", forbidden)
    for _ in range(2):
        result = mr.gmres(a, b, restart=4, iters=20, tol=1e-6)
        assert result.converged and result.initial_residual > 0
        assert result.forward_calls > 0
        torch.testing.assert_close(result.x, b / weights, rtol=1e-6, atol=0.0)
        weights.add_(0.25)


def test_native_invariant_space_requires_real_readback(monkeypatch):
    _native_cpu()
    # Simulate a bad projected solve at exact Arnoldi breakdown. A solver
    # relying only on the last subdiagonal would report success.
    monkeypatch.setattr(_gmres, "_project", lambda h, steps, beta: h.new_zeros(steps))
    a = mr.Diagonal(torch.ones(2))
    b = torch.tensor([1, 0], dtype=torch.complex64)
    r = mr.gmres(a, b, restart=2, iters=4)
    assert r.breakdown and not r.converged and r.status == "breakdown"
    assert r.residual == 1 and r.forward_calls == 2


def test_forward_derivative_refused_before_binding(monkeypatch):
    a, _, b = _matrix()
    monkeypatch.setattr(_gmres, "_run", lambda *args: pytest.fail("entered solver"))
    with torch.autograd.forward_ad.dual_level():
        active = torch.autograd.forward_ad.make_dual(b, torch.ones_like(b))
        with pytest.raises(ValueError, match="fixed"):
            mr.gmres(a, active, restart=4, iters=20)
