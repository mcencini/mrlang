"""Independent references for the two native matrix-free recurrences."""

import mrlang as mr
import pytest
import torch
from mrlang import _mix_solve


def problem(m=9, n=4):
    g = torch.Generator().manual_seed(7)
    a = torch.randn(m, n, generator=g, dtype=torch.complex64)
    b = torch.randn(m, generator=g, dtype=torch.complex64)
    return a, mr.Mix(a, (n,)), b


@pytest.mark.parametrize("method", ["lsqr", "lsmr"])
@pytest.mark.parametrize("m,n", [(9, 4), (4, 9)])
@pytest.mark.parametrize("damp", [0.0, 0.35])
def test_rectangular(method, m, n, damp):
    a, op, b = problem(m, n)
    out = getattr(mr, method)(op, b, check=1, damp=damp)
    ref = torch.linalg.lstsq(
        torch.cat([a.cdouble(), damp * torch.eye(n)]),
        torch.cat([b.cdouble(), torch.zeros(n)]),
        driver="gelsd",
    ).solution
    assert out.converged and out.method == method
    torch.testing.assert_close(out.x.cdouble(), ref, rtol=4e-5, atol=5e-6)
    r = a @ out.x - b
    assert out.residual == pytest.approx(r.norm().item(), abs=2e-6)
    assert out.normal_residual == pytest.approx(
        (a.mH @ r + damp**2 * out.x).norm().item(), abs=4e-6
    )
    # A check costs a pair of products, once the recurrence says that it may pass.
    assert out.iterations < out.forward_calls <= 2 * out.iterations
    assert out.adjoint_calls in (out.forward_calls, out.forward_calls + 1)


@pytest.mark.parametrize("method", ["lsqr", "lsmr"])
def test_scipy_steps(method):
    scipy = pytest.importorskip("scipy.sparse.linalg")
    a, op, b = problem()
    for k in (1, 2, 3):
        out = getattr(mr, method)(op, b, damp=0.5, iters=k, check=10)
        opts = {"iter_lim" if method == "lsqr" else "maxiter": k}
        ref = getattr(scipy, method)(
            a.cdouble().numpy(), b.cdouble().numpy(), damp=0.5, **opts
        )[0]
        torch.testing.assert_close(
            out.x, torch.tensor(ref).cfloat(), rtol=3e-5, atol=3e-6
        )
        assert not out.converged and out.iterations == k


@pytest.mark.parametrize("solve", [mr.lsqr, mr.lsmr])
def test_stationary_and_breakdown(solve):
    a = mr.Diagonal(torch.tensor([0.0, 2.0]))
    b = torch.tensor([1j, 0])
    for y in (b, 0 * b):
        out = solve(a, y)
        assert out.iterations == 0 and out.converged
        assert out.residual == float(y.norm())
    out = solve(a, b.flip(0))
    assert out.iterations == 1 and out.converged
    torch.testing.assert_close(out.x, b.flip(0) / 2)


def test_weighted_cartesian():
    shape = (4, 6)
    w = torch.linspace(0, 1, 24).view(shape)
    f = mr.FFT(shape, (0, 1))
    d = mr.Diagonal(w)
    b = torch.ones(shape, dtype=torch.complex64) * 1j
    ref = f.H(w.square() * b / (w.square() + 0.25))
    for solve in (mr.lsmr, mr.lsqr):
        out = solve(d @ f, d(b), damp=0.5, check=2, tol=1e-6)
        assert out.converged
        torch.testing.assert_close(out.x, ref, rtol=1e-5, atol=6e-6)


def test_select_and_pin():
    _, op, b = problem()
    size = 8 * (4 * 4 + 2 * 9)
    assert mr.least_squares(op, b, method="auto").method == "lsmr"
    out = mr.least_squares(op, b, method="auto", max_state_bytes=size)
    assert out.method == "lsqr" and out.state_bytes == size
    with pytest.raises(MemoryError):
        mr.lsmr(op, b, max_state_bytes=size)
    with pytest.raises(MemoryError):
        mr.least_squares(op, b, method="auto", max_state_bytes=size - 1)
    for args in ({"damp": -1}, {"tol": 0}, {"check": 0}, {"iters": -1}):
        with pytest.raises(ValueError):
            mr.lsqr(op, b, **args)
    with pytest.raises(ValueError):
        mr.lsmr(op, b.requires_grad_())


@pytest.mark.parametrize("solve", [mr.lsqr, mr.lsmr])
def test_direct_noncartesian(solve):
    from test_precond import disc, spokes

    a = mr.NUFFT(spokes(8, 6), (8, 8), toeplitz=False)
    b = a(disc(8))
    out = solve(a, b, damp=0.5, tol=2e-5)
    assert out.converged
    assert (a.H(a(out.x) - b) + 0.25 * out.x).norm() <= 2e-5 * a.H(b).norm()


@pytest.mark.parametrize("solve", [mr.lsqr, mr.lsmr])
def test_rank_deficient_and_small_data(solve):
    a = mr.Mix(torch.tensor([[1.0, 1.0], [0.0, 0.0]]), (2,))
    for scale in (1.0, 1e-25):
        b = torch.tensor([1j, 1]) * scale
        out = solve(a, b, check=1)
        assert out.converged and out.initial_normal_residual > 0
        torch.testing.assert_close(out.x / scale, torch.full_like(b, 0.5j))


def test_cg_in_parts_reports_steps_and_not_their_sum(monkeypatch):
    """On a card CG may solve for a few places of a readout after others."""
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(3, 12, 20, 16, dtype=torch.complex64, generator=g)
    mask = (torch.rand(12, 20, 1, generator=g) < 0.5).float().expand(12, 20, 16)
    A = mr.Sense(maps, mask=mask.clone())
    b = A(torch.randn(A.ishape, dtype=torch.complex64, generator=g))
    how = dict(method="cg", damp=0.5, tol=1e-4, iters=200, check=1)
    monkeypatch.setattr(_mix_solve, "_on_card", lambda device: True)
    monkeypatch.setenv("MRLANG_PLACES", "0")
    whole = mr.least_squares(A, b, **how)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    parts = mr.least_squares(A, b, **how)
    assert parts.converged and 0 < parts.iterations <= whole.iterations + 1
