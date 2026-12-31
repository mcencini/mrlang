"""Both directions of a memory-planned CPU least-squares problem."""

import mrlang as mr
import pytest
import torch
from mrlang import _stream
from test_least_squares import problem as dense_problem
from test_least_squares_aliases import problem, weighted_grid
from torch.autograd import forward_ad


def check_derivatives(a, b, matrix, damp, **opts):
    def fit(y):
        return mr.solve(mr.LeastSquares(a, y, damp), implicit=True, **opts)

    eye = torch.eye(matrix.shape[1], dtype=torch.complex128)
    j = torch.linalg.solve(matrix.mH @ matrix + damp**2 * eye, matrix.mH)
    db = b.flip(0).conj()
    y = b.detach().requires_grad_()
    out = fit(y)
    grad = torch.autograd.grad(out.x.abs().square().sum(), y, create_graph=True)[0]
    hv = torch.autograd.grad(grad, y, db)[0]
    with torch.no_grad(), forward_ad.dual_level():
        _, dx = forward_ad.unpack_dual(fit(forward_ad.make_dual(b, db)).x)
    with forward_ad.dual_level():
        x = fit(forward_ad.make_dual(y, db)).x
        g = torch.autograd.grad(x.abs().square().sum(), y)[0]
        _, mixed = forward_ad.unpack_dual(g)
    with forward_ad.dual_level():
        x = fit(forward_ad.make_dual(y, db)).x
        _, loss_dot = forward_ad.unpack_dual(x.abs().square().sum())
        other = torch.autograd.grad(loss_dot, y)[0]

    x_ref = j @ b.cdouble().flatten()
    dx_ref = j @ db.cdouble().flatten()
    h_ref = 2 * j.mH @ dx_ref
    for actual, ref in (
        (out.x, x_ref),
        (grad, 2 * j.mH @ x_ref),
        (dx, dx_ref),
        (hv, h_ref),
        (mixed, h_ref),
        (other, h_ref),
    ):
        torch.testing.assert_close(
            actual.cdouble().flatten(), ref, atol=1e-5, rtol=8e-5
        )
    return out


@pytest.mark.parametrize("kind", ["real", "complex", "phase"])
@pytest.mark.parametrize("inverse", [True, False])
def test_weighted_alias_derivatives(kind, inverse):
    a, b, maps, w = weighted_grid(kind, inverse=inverse)
    n = maps[0].numel()
    eye = torch.eye(n, dtype=torch.complex128)
    basis = eye.view(n, 1, *a.ishape) * maps
    axes = (-2, -1)
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    y = transform(torch.fft.ifftshift(basis, dim=axes), dim=axes, norm="ortho")
    matrix = (w * torch.fft.fftshift(y, dim=axes)).flatten(1).T
    out = check_derivatives(a, b, matrix, 4, memory="24KiB")
    assert out.result.method == "direct" and out.precision == "single"
    assert 0 < out.adjoint_tile < out.tile
    assert out.peak_planned_bytes <= 24 * 1024


@pytest.mark.parametrize("m,n", [(9, 4), (4, 9)])
@pytest.mark.parametrize("cap,method", [(248, "cg"), (352, "lsqr"), (424, "lsmr")])
def test_iterative_pair_boundaries(m, n, cap, method):
    matrix, op, b = dense_problem(m, n)
    out = check_derivatives(op, b, matrix.cdouble(), 1, memory=cap, check=1)
    assert out.result.method == method and out.peak_planned_bytes == cap
    with pytest.raises(MemoryError, match=str(cap)):
        mr.solve(
            mr.LeastSquares(op, b, 1), implicit=True, method=method, memory=cap - 1
        )


def test_adjoint_budget_and_pins(monkeypatch):
    a, b, *_ = problem(2, 0, True, offset=1)
    task = mr.LeastSquares(a, b.requires_grad_(), 1)
    # Reverse has two extra coil arrays and a wider residual panel.
    base = 4 * b.nbytes + 2 * b[0].nbytes
    minimum = base + 832
    with pytest.raises(MemoryError, match="direct adjoint"):
        mr.solve(task, method="direct", implicit=True, memory=minimum - 1)
    with pytest.raises(ValueError, match="double"):
        mr.solve(task, implicit=True, precision="single")
    low = mr.solve(task, memory=minimum - 1, implicit=True)
    assert low.result.method == "cg" and "direct adjoint" in low.refusals[0]
    with mr.memory(budget=minimum):
        fit = mr.solve(task, implicit=True, memory="8MiB")
    assert fit.adjoint_tile == 1 and fit.peak_planned_bytes == minimum
    seen = []
    original = torch.linalg.cholesky_ex

    def trace(gram):
        seen.append((gram.shape[0], gram.dtype, _stream.budget(b.device)))
        return original(gram)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", trace)
    g = torch.autograd.grad(fit.x.real.sum(), b, retain_graph=True)[0]
    assert seen == [(1, torch.complex128, 0)] * 12
    with mr.memory(budget=minimum - 1), pytest.raises(MemoryError, match="adjoint"):
        fit.x.real.sum().backward()
    ref = torch.autograd.grad(low.x.real.sum(), b)[0]
    torch.testing.assert_close(g, ref, rtol=8e-5, atol=1e-5)


def test_zero_primal_does_not_skip_adjoint_or_weight_check():
    a, b, maps, _ = problem(2, 0, True)
    b = torch.zeros_like(b, requires_grad=True)
    out = mr.solve(mr.LeastSquares(a, b, 1), implicit=True)
    assert out.tile == 0 and out.adjoint_tile > 0
    g = torch.autograd.grad(out.x.real.sum(), b, retain_graph=True)[0]
    assert g.norm() > 0
    maps.mul_(2)
    with pytest.raises(RuntimeError, match="modified"):
        out.x.real.sum().backward()


def test_adjoint_must_converge():
    _, op, b = dense_problem()
    task = mr.LeastSquares(op, torch.zeros_like(b, requires_grad=True), 1)
    out = mr.solve(task, method="lsqr", implicit=True, iters=1)
    with pytest.raises(FloatingPointError, match="residual"):
        out.x.real.sum().backward()


def test_compact_sense_cg_runs_both_recurrences_on_image_grid(monkeypatch):
    from mrlang import _least_squares as ls

    a, b, *_ = problem(2, 0, True, offset=1)
    task = mr.LeastSquares(a, b.requires_grad_(), 1)
    # Force the three-long-vector residual check to determine the peak.
    cap = 3 * b.nbytes + b[0].nbytes
    calls = []
    original = ls._cg

    def trace(op, rhs, *args):
        calls.append(tuple(rhs.shape))
        return original(op, rhs, *args)

    monkeypatch.setattr(ls, "_cg", trace)
    with pytest.raises(MemoryError):
        mr.solve(task, memory=cap - 1, implicit=True)
    assert not calls
    fit = mr.solve(task, memory=cap, implicit=True)
    assert fit.result.method == "cg" and fit.peak_planned_bytes == cap
    grad = torch.autograd.grad(fit.x.abs().square().sum(), b)[0]
    assert calls == [a.ishape, a.ishape]
    direct = mr.solve(task, method="direct", precision="double", implicit=True)
    want = torch.autograd.grad(direct.x.abs().square().sum(), b)[0]
    torch.testing.assert_close(grad, want, atol=1e-5, rtol=8e-5)


def test_compact_cg_checks_original_equation(monkeypatch):
    from mrlang import _least_squares as ls

    _, op, b = dense_problem(4, 9)
    original = ls._cg

    def biased(*args):
        x, steps = original(*args)
        return x.mul_(1.01), steps

    monkeypatch.setattr(ls, "_cg", biased)
    with pytest.raises(FloatingPointError, match="original normal residual"):
        mr.solve(mr.LeastSquares(op, b, 1), optimize="memory", implicit=True)


def test_implicit_cg_budget_near_square():
    matrix, op, b = dense_problem(5, 4)
    # Here the recurrence rather than the wide residual sets the peak.
    out = check_derivatives(op, b, matrix.cdouble(), 1, memory=168, check=1)
    assert out.peak_planned_bytes == 168
    with pytest.raises(MemoryError):
        mr.solve(mr.LeastSquares(op, b, 1), memory=167, implicit=True)
