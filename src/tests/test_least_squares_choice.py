"""Selection, explicit locks and accuracy of the same acquisition objective."""

import mrlang as mr
import pytest
import torch
from test_least_squares import problem
from test_mix_solve import small_solves
from test_precond import disc, spokes


def choose(a, b, **options):
    return mr.least_squares(a, b, method="auto", allow_normal=True, **options)


@pytest.mark.parametrize("method", ["cg", "direct", "lsqr", "lsmr", "auto"])
def test_same_complex_problem(method):
    a, op, b = problem()
    before = b.clone()
    out = mr.least_squares(op, b, method=method, allow_normal=True, damp=0.5, check=1)
    assert out.method == ("direct" if method == "auto" else method)
    ref = torch.linalg.lstsq(
        torch.cat([a.cdouble(), 0.5 * torch.eye(4)]),
        torch.cat([b.cdouble(), torch.zeros(4)]),
        driver="gelsd",
    ).solution
    assert out.converged
    torch.testing.assert_close(out.x.cdouble(), ref, rtol=4e-5, atol=5e-6)
    r = a @ out.x - b
    assert out.residual == pytest.approx(r.norm().item(), abs=2e-6)
    assert out.normal_residual == pytest.approx(
        (a.mH @ r + 0.25 * out.x).norm().item(), abs=4e-6
    )
    assert torch.equal(b, before)
    if out.method in ("direct", "cg"):
        assert out.forward_calls == out.iterations + 1
        assert out.adjoint_calls == out.iterations + 2


def test_budget_boundaries_and_pins():
    _, op, b = problem(5, 4)
    direct = choose(op, b, damp=0.5)
    assert direct.method == "direct" and direct.converged
    for budget, method in [(240, "lsmr"), (208, "lsqr"), (168, "cg")]:
        out = choose(op, b, damp=0.5, max_state_bytes=budget)
        assert out.method == method and out.state_bytes == budget and out.converged
        torch.testing.assert_close(out.x, direct.x, rtol=4e-5, atol=5e-6)
    with pytest.raises(MemoryError):
        choose(op, b, damp=0.5, max_state_bytes=167)
    with pytest.raises(MemoryError):
        mr.least_squares(op, b, method="auto", damp=0.5, max_state_bytes=168)
    with pytest.raises(MemoryError):
        mr.least_squares(
            op, b, method="lsmr", allow_normal=True, damp=0.5, max_state_bytes=208
        )
    with pytest.raises(ValueError, match="workspace"):
        mr.least_squares(op, b, method="direct", damp=0.5, max_state_bytes=240)


def test_weighted_sense_selection():
    g = torch.Generator().manual_seed(259)
    maps = torch.randn(3, 4, 4, dtype=torch.complex64, generator=g)
    f = mr.FFT(maps.shape, (1, 2), centred=False)
    coil = mr.Coils(maps, (4, 4))
    b = torch.randn(maps.shape, dtype=torch.complex64, generator=g)
    full = choose(f @ coil, b, damp=0.8)
    assert full.method == "direct" and full.converged
    weights = torch.linspace(0.1, 1, 16).expand(3, 16).reshape(maps.shape)
    op = mr.Diagonal(weights) @ f @ coil
    out = choose(op, b, damp=0.8)
    assert out.method == "cg" and out.converged
    basis = torch.eye(16, dtype=torch.complex128).view(16, 1, 4, 4)
    a = (
        (weights * torch.fft.fftn(basis * maps, dim=(-2, -1), norm="ortho"))
        .flatten(1)
        .T
    )
    ref = torch.linalg.solve(
        a.mH @ a + 0.64 * torch.eye(16, dtype=a.dtype), a.mH @ b.cdouble().flatten()
    )
    torch.testing.assert_close(out.x.flatten().cdouble(), ref, rtol=4e-5, atol=1e-5)
    with pytest.raises(ValueError, match="no verified"):
        mr.least_squares(op, b, method="direct", damp=0.8)


def test_preserve_solution_convention_and_derivative():
    _, op, b = problem()
    assert choose(op, b).method == "lsmr"
    assert mr.least_squares(op, b, method="auto", damp=0.5).method == "lsmr"
    out = choose(op, b.requires_grad_(), damp=0.5, implicit=True)
    assert out.method == "direct" and out.x.requires_grad
    capped = choose(op, b, damp=0.5, implicit=True, max_state_bytes=320)
    assert capped.method == "cg" and capped.x.requires_grad
    for method in ("direct", "cg"):
        with pytest.raises(ValueError, match="positive damping"):
            mr.least_squares(op, b.detach(), method=method)


def test_stationary_and_limit():
    _, op, b = problem()
    for method in ("direct", "cg"):
        out = mr.least_squares(op, b * 0, method=method, damp=0.5)
        assert out.converged and out.iterations == 0 and out.normal_residual == 0
    out = mr.least_squares(op, b, method="cg", iters=1, damp=0.5)
    assert out.iterations == 1 and not out.converged


def test_noncartesian_pair():
    a = mr.NUFFT(spokes(8, 10), (8, 8), toeplitz=False)
    b = a(disc(8))
    out = choose(a, b, damp=0.5, tol=2e-5)
    assert out.method == "cg" and out.converged
    assert (a.H(a(out.x) - b) + 0.25 * out.x).norm() <= 2e-5 * a.H(b).norm()


def test_cg_zero_start_and_original_products(monkeypatch):
    a, op, b = problem()

    # Deliberately dirty scratch to detect reliance on fresh allocator pages.
    empty = torch.empty_like

    def dirty(x, **kw):
        return empty(x, **kw).fill_(23)

    monkeypatch.setattr(torch, "empty_like", dirty)
    out = mr.least_squares(op, b, method="cg", damp=0.5, iters=1)
    p = a.mH @ b
    denom = (a @ p).norm().square() + 0.25 * p.norm().square()
    torch.testing.assert_close(out.x, p * (p.norm().square() / denom))


def test_fft_coordinate_reduction():
    w = torch.linspace(0, 1, 16).view(4, 4)
    f = mr.FFT(w.shape, (0, 1))
    a = mr.Diagonal(w) @ f
    b = torch.ones_like(w, dtype=torch.complex64) * (1 + 2j)
    out = choose(a, b, damp=0.5)
    assert out.method == "direct" and "Fourier coordinates" in out.reason
    torch.testing.assert_close(out.x, f.H(w * b / (w.square() + 0.25)))


def test_wide_mix_factors_small_side_in_both_directions(monkeypatch):
    a, op, b = problem(3, 19)
    calls = small_solves(monkeypatch)
    assert choose(op, b, damp=1.0, iters=2).method != "direct"
    assert not calls
    y = b.requires_grad_()
    result = choose(op, y, damp=1.0, iters=3, implicit=True)
    assert result.method == "direct" and result.adjoint_calls == 3
    grad = torch.autograd.grad(result.x.abs().square().sum(), y, create_graph=True)[0]
    hv = torch.autograd.grad(grad, y, b.detach())[0]
    # One forward, one reverse, then both again for the Hessian product.
    assert [c.size for c in calls] == [(19, 3)] * 4
    a = a.cdouble()
    j = torch.linalg.solve(a.mH @ a + torch.eye(19), a.mH)
    torch.testing.assert_close(
        result.x.cdouble(), j @ b.cdouble(), rtol=2e-5, atol=1e-6
    )
    torch.testing.assert_close(
        hv.cdouble(), 2 * j.mH @ j @ b.cdouble(), rtol=2e-5, atol=1e-6
    )


@pytest.mark.parametrize("damp", [0.8, 0.001])
@pytest.mark.parametrize("adjoint", [False, True])
def test_wide_mix_batched_rank_deficient(damp, adjoint):
    g = torch.Generator().manual_seed(290)
    w = torch.randn(2, 7, 3, dtype=torch.complex64, generator=g)
    w[1] = w[0]
    op = mr.Mix(w, (4, 7, 3), axis=1)
    if adjoint:
        op = mr.Mix(w.transpose(0, 1).conj().contiguous(), (4, 2, 3), axis=1).H
    b = torch.randn(4, 2, 3, dtype=w.dtype, generator=g).conj()
    out = choose(op, b, damp=damp)
    assert out.method == "direct" and out.converged
    a = w.movedim(-1, 0).cdouble()
    ref = torch.linalg.solve(
        a.mH @ a + damp**2 * torch.eye(7, dtype=a.dtype),
        a.mH @ b.cdouble().permute(2, 1, 0),
    )
    torch.testing.assert_close(
        out.x.cdouble(), ref.permute(2, 1, 0), rtol=4e-5, atol=2e-6
    )


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("damp", [0.01, 0.001, 0.0001])
def test_tall_mix_nearly_dependent_columns(adjoint, damp):
    g = torch.Generator().manual_seed(259)
    a = torch.randn(16, 2, dtype=torch.complex64, generator=g)
    a[:, 1] = a[:, 0] * (0.7 + 0.4j)
    b = torch.randn(16, dtype=a.dtype, generator=g)
    op = mr.Mix(a.mH.contiguous(), (16,)).H if adjoint else mr.Mix(a, (2,))
    out = choose(op, b, damp=damp)
    assert out.method == "direct" and out.converged
    # A small normal residual alone can hide a large error along the
    # nearly null direction. Use the augmented system as an independent check.
    ref = torch.linalg.lstsq(
        torch.cat([a.cdouble(), damp * torch.eye(2, dtype=torch.cdouble)]),
        torch.cat([b.cdouble(), torch.zeros(2)]),
        driver="gelsd",
    ).solution
    torch.testing.assert_close(out.x.cdouble(), ref, rtol=4e-5, atol=2e-6)


@pytest.mark.parametrize("damp", [1e-7, 1e-8])
@pytest.mark.parametrize("adjoint", [False, True])
def test_mix_weak_shift_preserves_small_direction(damp, adjoint):
    # A*A + d²I has determinant d²(3 + 2d²). At d=1e-8 the
    # shift disappears when added to 1 even in complex128.
    d = float(torch.tensor(damp, dtype=torch.float32))
    a = torch.tensor([[1, 1], [0, d], [0, 0]], dtype=torch.complex64)
    op = mr.Mix(a, (2,))
    if adjoint:
        op = op.H
        b = torch.ones(2, dtype=a.dtype)
        ref = torch.tensor([3, d, 0], dtype=a.dtype)
    else:
        b = torch.tensor([1, d, 0], dtype=a.dtype)
        ref = torch.tensor([1, 2 + d**2], dtype=a.dtype)
    out = choose(op, b, damp=d)
    assert out.converged and out.method == "direct"
    torch.testing.assert_close(out.x, ref / (3 + 2 * d**2), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("adjoint", [False, True])
def test_weak_shift_duplicate_columns(adjoint):
    g = torch.Generator().manual_seed(259)
    col = torch.randn(16, 1, dtype=torch.complex64, generator=g)
    a = mr.Mix(col.repeat(1, 2), (2,))
    op = a.H if adjoint else a
    b = torch.randn(*op.oshape, dtype=col.dtype, generator=g)
    damp = 1e-8
    out = choose(op, b, damp=damp)
    # The only nonzero singular value squared is twice the column power.
    ref = op.H(b) / (2 * col.abs().square().sum() + damp**2)
    assert out.converged
    torch.testing.assert_close(out.x, ref, rtol=2e-5, atol=1e-7)


def test_weak_shift_small_independent_channel():
    # This small diagonal entry has no cancellation in its singular direction.
    a = mr.Mix(torch.diag(torch.tensor([1.0, 1e-17])), (2,))
    b = torch.tensor([1.0, 1e-17], dtype=torch.complex64)
    out = choose(a, b, damp=1e-17)
    assert out.converged
    torch.testing.assert_close(out.x, torch.tensor([1.0, 0.5], dtype=b.dtype))


@pytest.mark.parametrize("side", ["input", "output", "both"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_fourier_mix_direct(side, adjoint):
    g = torch.Generator().manual_seed(259)
    w = torch.randn(2, 5, 3, dtype=torch.complex64, generator=g)
    op = mr.Mix(w, (5, 3))
    eye = torch.eye(3, dtype=torch.complex128)
    dense = torch.einsum("oik,kl->okil", w.cdouble(), eye).reshape(6, 15)
    f = torch.fft.fft(eye, norm="ortho")
    if side != "output":
        op = op @ mr.FFT(op.ishape, axes=1, centred=False)
        dense = dense @ torch.kron(torch.eye(5), f)
    if side != "input":
        op = mr.FFT(op.oshape, axes=1, centred=False).H @ op
        dense = torch.kron(torch.eye(2), f.conj()) @ dense
    if adjoint:
        op, dense = op.H, dense.mH
    b = torch.randn(*op.oshape, dtype=w.dtype, generator=g, requires_grad=True)
    out = choose(op, b, damp=0.5, iters=2, implicit=True)
    assert out.method == "direct" and out.converged
    grad = torch.autograd.grad(out.x.abs().square().sum(), b, create_graph=True)[0]
    hv = torch.autograd.grad(grad, b, b.detach())[0]
    j = torch.linalg.solve(dense.mH @ dense + 0.25 * torch.eye(dense.size(1)), dense.mH)
    ref = j @ b.detach().flatten().cdouble()
    torch.testing.assert_close(out.x.flatten().cdouble(), ref, rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(
        hv.flatten().cdouble(), 2 * j.mH @ ref, rtol=3e-5, atol=2e-6
    )


def test_fourier_mix_tuning_and_limits():
    g = torch.Generator().manual_seed(290)
    w = torch.randn(2, 5, 3, dtype=torch.complex64, generator=g)
    m = mr.Mix(w, (5, 3))
    op = mr.FFT(m.oshape, axes=1) @ m @ mr.FFT(m.ishape, axes=1)
    b = torch.randn(op.oshape, dtype=w.dtype, generator=g)
    cotangent = torch.randn(op.ishape, dtype=w.dtype, generator=g)
    assert choose(op, b, damp=0.8, iters=1).method != "direct"
    assert choose(op, b, damp=0.8, max_state_bytes=4096).method != "direct"
    plan = mr.tune_least_squares(
        op, b, cotangent=cotangent, damp=0.8, allow_normal=True, rounds=3
    )
    direct = next(t for t in plan.trials if t.method == "direct")
    assert direct.rejection is None and direct.adjoint_iterations == (0, 0, 0)
    assert max(direct.adjoint_relative_residuals) <= plan.tol


def test_card_solve_counts_its_own_arrays_once(monkeypatch):
    # The samples of the measures are gone when CG runs: with them taken off the budget
    # it had none left, and solved for one place of the volume after the other.
    from mrlang import _mix_solve, _solvers, _stream

    shape = (4, 16, 16)
    op = mr.Diagonal(torch.rand(8, *shape), (8, *shape)) @ mr.FFT((8, *shape), (2, 3))
    op = op @ mr.Coils(torch.randn(8, *shape, dtype=torch.complex64), shape)
    b = torch.randn(op.oshape, dtype=torch.complex64)
    image, left, cg = 8 * 4 * 16 * 16, [], _solvers.cg

    def record(normal, rhs, **how):
        left.append(_stream.budget(rhs.device))
        return cg(normal, rhs, **how)

    monkeypatch.setattr(_mix_solve, "_on_card", lambda _: True)
    monkeypatch.setattr(_solvers, "cg", record)
    with mr.memory(budget=7 * image):
        out = mr.least_squares(op, b, damp=0.5, method="cg", allow_normal=True)
    assert out.converged and out.state_bytes > 7 * image
    assert left == [6 * image]
