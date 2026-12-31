"""Implicit data derivatives against complex128 damped least squares."""

import mrlang as mr
import pytest
import torch
from test_least_squares import problem
from torch.autograd import forward_ad


@pytest.mark.parametrize("method", ["lsqr", "lsmr", "cg", "direct", "auto"])
@pytest.mark.parametrize("m,n", [(9, 4), (4, 9)])
def test_data_derivatives(method, m, n):
    a, op, b = problem(m, n)
    a = a.cdouble()
    matrix = torch.linalg.solve(a.mH @ a + 0.25 * torch.eye(n), a.mH)
    opts = dict(method=method, damp=0.5, implicit=True, check=1, tol=2e-6)
    b.requires_grad_()
    db = b.detach().flip(0).conj()
    with torch.no_grad(), forward_ad.dual_level():
        dual = forward_ad.make_dual(b, db)
        _, dx = forward_ad.unpack_dual(mr.least_squares(op, dual, **opts).x)
    x = mr.least_squares(op, b, **opts).x
    grad = torch.autograd.grad(x.abs().square().sum(), b, create_graph=True)[0]
    hv = torch.autograd.grad(grad, b, db)[0]
    for actual, ref in [
        (dx, matrix @ db.cdouble()),
        (grad, 2 * matrix.mH @ matrix @ b.cdouble()),
        (hv, 2 * matrix.mH @ matrix @ db.cdouble()),
    ]:
        torch.testing.assert_close(actual.cdouble(), ref, rtol=6e-5, atol=1e-5)


def test_refuse_truncation_and_mutation():
    a, op, b = problem()
    with pytest.raises(ValueError, match="positive damping"):
        mr.lsqr(op, b, implicit=True)
    with pytest.raises(RuntimeError, match="did not converge"):
        mr.lsmr(op, b, damp=0.5, implicit=True, iters=1)
    # Stationary data converge immediately but the adjoint problem does not.
    x = mr.lsqr(
        op, torch.zeros_like(b, requires_grad=True), damp=0.5, implicit=True, iters=1
    ).x
    with pytest.raises(RuntimeError, match="did not converge"):
        x.real.sum().backward()
    y = mr.lsmr(op, b.requires_grad_(), damp=0.5, implicit=True).x
    a.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        y.real.sum().backward()


def test_reverse_budget():
    _, op, b = problem()
    x = mr.lsqr(op, b.requires_grad_(), damp=0.5, implicit=True, max_state_bytes=272).x
    with pytest.raises(MemoryError):
        x.real.sum().backward()


@pytest.mark.parametrize("solve", [mr.lsqr, mr.lsmr])
def test_weighted_sense(solve):
    g = torch.Generator().manual_seed(411)
    maps = torch.randn(2, 4, 4, dtype=torch.complex64, generator=g)
    weights = torch.linspace(0, 1, 32).reshape(maps.shape)
    op = (
        mr.Diagonal(weights)
        @ mr.FFT(maps.shape, (1, 2), centred=False)
        @ mr.Coils(maps, (4, 4))
    )
    b = torch.randn(maps.shape, dtype=torch.complex64, generator=g, requires_grad=True)
    out = solve(op, b, damp=0.7, implicit=True, check=1, tol=3e-6)
    grad = torch.autograd.grad(out.x.abs().square().sum(), b)[0]
    basis = torch.eye(16, dtype=torch.complex128).view(16, 1, 4, 4)
    a = (
        (weights * torch.fft.fftn(basis * maps, dim=(-2, -1), norm="ortho"))
        .flatten(1)
        .T
    )
    j = torch.linalg.solve(a.mH @ a + 0.49 * torch.eye(16, dtype=a.dtype), a.mH)
    ref = 2 * j.mH @ (j @ b.cdouble().flatten())
    torch.testing.assert_close(grad.flatten().cdouble(), ref, rtol=6e-5, atol=1e-5)


@pytest.mark.parametrize("method", ["lsqr", "lsmr", "cg", "direct", "tune"])
def test_refresh_before_binding_retained_coil_normal(method):
    maps = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    n = mr.Coils(maps, (2,)).N
    b = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64)
    maps.mul_(2)
    opts = dict(damp=0.5, check=1)
    if method == "tune":
        result = mr.tune_least_squares(n, b, rounds=3, **opts).solve(b)
    else:
        result = mr.least_squares(n, b, method=method, **opts)
    energy = maps.square().sum(0)
    assert result.converged
    torch.testing.assert_close(
        result.x, energy * b / (energy.square() + 0.25), rtol=2e-5, atol=1e-7
    )


@pytest.mark.parametrize("action", ["backward", "replay"])
def test_refuse_derived_coil_weight_change(action):
    maps = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    n = mr.Coils(maps, (2,)).N
    b = torch.ones(2, dtype=torch.complex64)
    if action == "backward":
        x = mr.lsqr(n, b.requires_grad_(), implicit=True, damp=0.5, check=1).x
    else:
        plan = mr.tune_least_squares(n, b, damp=0.5, rounds=3, check=1)
    maps.mul_(2)
    with pytest.raises(RuntimeError, match="tensor replaced"):
        if action == "backward":
            torch.autograd.grad(x.real.sum(), b)
        else:
            plan.solve(b)


@pytest.mark.parametrize("method", ["lsqr", "lsmr", "cg", "tune"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("coils", [1, 2])
def test_radial_data_derivatives(method, weighted, coils):
    from test_precond import spokes

    traj = spokes(4, 3)
    w = torch.linspace(0.5, 1, 8) * (1 + 0.2j) if weighted else None
    g = torch.Generator().manual_seed(259)
    shape = (4, 4) if coils == 1 else (coils, 4, 4)
    op = mr.NUFFT(traj, shape, weights=w, toeplitz=False)
    if coils > 1:
        maps = torch.randn(shape, generator=g, dtype=torch.complex64)
        op = op @ mr.Coils(maps, (4, 4))
    b = torch.randn(op.oshape, generator=g, dtype=torch.complex64)
    db = b.flip(0).conj()
    opts = dict(damp=0.8, check=1, tol=5e-6)
    if method == "tune":
        plan = mr.tune_least_squares(
            op, b, cotangent=torch.ones(op.ishape, dtype=b.dtype), rounds=3, **opts
        )
        assert plan.method in ("lsqr", "lsmr") and plan.implicit
        solve = plan.solve
    else:

        def solve(data):
            return mr.least_squares(op, data, method=method, implicit=True, **opts)

    # Form the tiny matrix from forward products only, then differentiate
    # the dense minimizer independently of the paired native adjoint.
    eye = torch.eye(16, dtype=b.dtype)
    a = torch.stack([op(e.view(4, 4)).flatten() for e in eye], 1).cdouble()
    j = torch.linalg.solve(a.mH @ a + 0.64 * eye.cdouble(), a.mH)
    with torch.no_grad(), forward_ad.dual_level():
        _, dx = forward_ad.unpack_dual(solve(forward_ad.make_dual(b, db)).x)
    x = solve(b.requires_grad_()).x
    grad = torch.autograd.grad(x.abs().square().sum(), b, create_graph=True)[0]
    hv = torch.autograd.grad(grad, b, db)[0]
    for actual, ref in [
        (x, j @ b.flatten().cdouble()),
        (dx, j @ db.flatten().cdouble()),
        (grad, 2 * j.mH @ j @ b.flatten().cdouble()),
        (hv, 2 * j.mH @ j @ db.flatten().cdouble()),
    ]:
        torch.testing.assert_close(
            actual.flatten().cdouble(), ref, rtol=8e-5, atol=2e-5
        )


@pytest.mark.parametrize("name", ["traj", "weights"])
@pytest.mark.parametrize("replace", [False, True])
def test_radial_inputs_fixed_through_replay_and_backward(name, replace):
    from test_precond import spokes

    op = mr.NUFFT(spokes(4, 3), (4, 4), weights=torch.ones(8), toeplitz=False)
    b = torch.ones(op.oshape, dtype=torch.complex64)
    plan = mr.tune_least_squares(
        op, b, cotangent=torch.ones(op.ishape, dtype=b.dtype), rounds=3, damp=1.0
    )
    x = plan.solve(b.requires_grad_()).x
    source = getattr(op, name)
    if replace:
        setattr(op, name, source.clone())
    else:
        source.mul_(0.75)
    with pytest.raises(RuntimeError, match="retune|tensor replaced"):
        plan.solve(b)
    with pytest.raises(RuntimeError, match="modified|tensor replaced"):
        x.real.sum().backward()


def test_radial_sense_state_and_mutation():
    from test_precond import spokes

    maps = torch.ones(2, 4, 4, dtype=torch.complex64)
    op = mr.NUFFT(spokes(4, 3), maps.shape, toeplitz=False) @ mr.Coils(maps, (4, 4))
    b = torch.ones(op.oshape, dtype=maps.dtype)
    g = torch.ones(op.ishape, dtype=maps.dtype)
    # The adjoint LSQR problem needs four data and two image vectors.
    cap = 4 * b.nbytes + 2 * g.nbytes
    opts = dict(damp=1.0, check=1, cotangent=g, rounds=3)
    with pytest.raises(MemoryError):
        mr.tune_least_squares(op, b, max_state_bytes=cap - 1, **opts)
    plan = mr.tune_least_squares(op, b, max_state_bytes=cap, **opts)
    assert plan.method == "lsqr"
    y = plan.solve(b.requires_grad_()).x
    torch.autograd.grad(y, b, g, retain_graph=True)
    maps.mul_(1.125)
    with pytest.raises(RuntimeError, match="retune"):
        plan.solve(b)
    with pytest.raises(RuntimeError, match="modified"):
        y.real.sum().backward()


def test_radial_sense_requires_direct_pair():
    from test_precond import spokes

    maps = torch.ones(2, 4, 4, dtype=torch.complex64)
    coils = mr.Coils(maps, (4, 4))
    batched = mr.NUFFT(spokes(4, 3), maps.shape, toeplitz=False)
    approx = mr.NUFFT(spokes(4, 3), maps.shape, toeplitz=True) @ coils
    for op in (batched, batched.H, approx, approx.H):
        b = torch.ones(op.oshape, dtype=maps.dtype)
        with pytest.raises(ValueError, match="direct NUFFT"):
            mr.lsqr(op, b, damp=1.0, implicit=True)


@pytest.mark.parametrize("m,n", [(9, 4), (4, 9)])
def test_auto_state_budget_covers_both_orientations(m, n):
    a, op, b = problem(m, n)
    b.requires_grad_()
    opts = dict(method="auto", implicit=True, damp=0.5, check=1, tol=2e-6)
    # Both orientations must fit the pinned method. The actual primal
    # state reported by the result still depends on the direction.
    with pytest.raises(MemoryError, match="352"):
        mr.least_squares(op, b, max_state_bytes=351, **opts)
    for cap, method, vectors in [(352, "lsqr", 4), (423, "lsqr", 4), (424, "lsmr", 5)]:
        out = mr.least_squares(op, b, max_state_bytes=cap, **opts)
        assert out.method == method
        assert out.state_bytes == 8 * (vectors * n + 2 * m)
        grad = torch.autograd.grad(out.x.abs().square().sum(), b, create_graph=True)[0]
        hv = torch.autograd.grad(grad, b, b.detach())[0]
        matrix = a.cdouble()
        j = torch.linalg.solve(matrix.mH @ matrix + 0.25 * torch.eye(n), matrix.mH)
        ref = 2 * j.mH @ j @ b.cdouble()
        torch.testing.assert_close(hv.cdouble(), ref, rtol=6e-5, atol=1e-5)


def test_direct_cartesian_sense_derivatives_and_tuning():
    g = torch.Generator().manual_seed(290)
    maps = torch.randn(3, 4, 4, dtype=torch.complex64, generator=g)
    op = mr.FFT(maps.shape, (1, 2), centred=False) @ mr.Coils(maps, (4, 4))
    b = torch.randn(maps.shape, dtype=maps.dtype, generator=g)
    cotangent = torch.randn(op.ishape, dtype=b.dtype, generator=g)
    plan = mr.tune_least_squares(
        op, b, cotangent=cotangent, damp=0.8, allow_normal=True, rounds=3
    )
    direct = next(t for t in plan.trials if t.method == "direct")
    assert direct.rejection is None and direct.adjoint_iterations == (0, 0, 0)
    assert max(direct.adjoint_relative_residuals) <= plan.tol
    opts = dict(implicit=True, damp=0.8)
    y = b.requires_grad_()
    out = mr.least_squares(op, y, method="auto", allow_normal=True, **opts)
    assert out.method == "direct"
    grad = torch.autograd.grad(out.x.abs().square().sum(), y, create_graph=True)[0]
    hv = torch.autograd.grad(grad, y, b.detach())[0]
    power = maps.cdouble().abs().square().sum(0) + 0.8**2
    adj = (maps.cdouble().conj() * torch.fft.ifft2(b.cdouble(), norm="ortho")).sum(0)
    ref = torch.fft.fft2(maps.cdouble() * (2 * adj / power.square()), norm="ortho")
    for value in (grad, hv):
        torch.testing.assert_close(value.cdouble(), ref, rtol=4e-5, atol=2e-5)
    reverse = mr.least_squares(op.H, cotangent, method="direct", **opts)
    assert reverse.adjoint_calls == 3 and reverse.forward_calls == 1
    assert "data side" in reverse.reason
    x = mr.least_squares(op, y, method="direct", **opts).x
    maps.mul_(2)
    with pytest.raises(RuntimeError, match="modified"):
        x.real.sum().backward()
