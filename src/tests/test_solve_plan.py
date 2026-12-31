"""Public solver recommendations, strict replay and numerical semantics."""

import mrlang as mr
import pytest
import torch
from mrlang import _least_squares, _poisson, _screened
from test_field_split import problem as fields
from test_least_squares import problem
from test_least_squares_aliases import weighted_grid
from test_problem_jacobi import problem as sense
from test_screened_poisson import _small


def forbidden(*args, **kwargs):
    raise AssertionError("preview started a numerical solve")


@pytest.mark.parametrize("method", ["auto", "cg", "lsqr", "lsmr"])
def test_preview_and_sensitivity(method, monkeypatch):
    weights, a, b = problem()
    p = mr.LeastSquares(a, b, 0.5)
    with monkeypatch.context() as m:
        m.setattr(_least_squares, "_normal_solve", forbidden)
        plan = mr.plan_solve(p, implicit=True, method=method, check=1)
        assert plan.facts.spectral_floor == 0.25
        assert plan.facts.condition_number is None
        assert plan.facts.derivative == "converged solution"
        assert set(plan.candidates()) == (
            {"direct", "cg", "lsqr", "lsmr"} if method == "auto" else {method}
        )
        locked = plan.pin()
    y = b.detach().requires_grad_()
    out = locked.solve(y)
    assert out.result.method == ("direct" if method == "auto" else method)
    assert out.result.converged
    assert out.peak_planned_bytes == plan.recommendation.peak_planned_bytes
    (g,) = torch.autograd.grad(out.x.abs().square().sum(), y, create_graph=True)
    (hv,) = torch.autograd.grad(g, y, b.flip(0))
    w = weights.cdouble()
    inv = torch.linalg.solve(w.mH @ w + 0.25 * torch.eye(w.shape[1]), w.mH)
    for value, ref in [
        (out.x, inv @ b.cdouble()),
        (g, 2 * inv.mH @ inv @ b.cdouble()),
        (hv, 2 * inv.mH @ inv @ b.flip(0).cdouble()),
    ]:
        torch.testing.assert_close(value.cdouble(), ref, rtol=2e-4, atol=2e-5)
    assert len(locked.candidates()) == 1
    assert locked.solve(torch.zeros_like(b)).result.converged


def test_controls_and_revision():
    weights, a, b = problem()
    plan = mr.plan_solve(mr.LeastSquares(a, b, 0.5))
    assert plan.recommendation.method == "direct"
    with pytest.raises(FloatingPointError, match="CG failed"):
        plan.override(method="cg", iters=1, check=1).pin().solve()
    with pytest.raises(ValueError):
        plan.override(method="lsmr", precision="double")
    with pytest.raises(MemoryError):
        plan.override(memory=1)
    with pytest.raises(TypeError):
        mr.plan_solve(lambda x: x)
    with (
        mr.memory(budget="64MiB", device="cpu"),
        pytest.raises(RuntimeError, match="budget"),
    ):
        plan.pin().solve()
    weights.mul_(1.5)
    with pytest.raises(RuntimeError, match="pinned"):
        plan.pin().solve()
    assert plan.solve().result.converged


def test_paired_alias_partition():
    a, b, _, _ = weighted_grid("real", inverse=False)
    plan = mr.plan_solve(mr.LeastSquares(a, b, 4), memory="24KiB", implicit=True)
    r = plan.recommendation
    assert r.precision == "single" and 0 < r.adjoint_tile < r.tile
    with pytest.raises(ValueError, match="adjoint"):
        plan.override(precision="single")
    data = b.requires_grad_()
    out = plan.pin().solve(data)
    assert out.tile == r.tile and out.adjoint_tile == r.adjoint_tile
    (g,) = torch.autograd.grad(out.x.abs().square().sum(), data)
    assert torch.isfinite(g).all()


@pytest.mark.parametrize(
    "kind", ["periodic", "screened", "split", "jacobi", "pointwise"]
)
def test_structured_plans(kind, monkeypatch):
    opts = {}
    if kind == "periodic":
        p = mr.PeriodicPoisson(
            mr.Gradient((3, 4), axes=(0, 1)), torch.zeros(3, 4), gauge="mean_zero"
        )
    elif kind == "screened":
        p = _small((7, 9), torch.complex64)
        opts = dict(method="cg", precond="two_level")
    elif kind == "pointwise":
        p = mr.LeastSquares(
            mr.Diagonal(torch.ones(8)), torch.ones(8, dtype=torch.complex64), 1
        )
    else:
        p = fields(8) if kind == "split" else sense()
        opts = dict(method="cg", precond="auto")
    with monkeypatch.context() as m:
        m.setattr(_least_squares, "_normal_solve", forbidden)
        m.setattr(_poisson, "_inverse", forbidden)
        m.setattr(_screened, "_cg_in_python", forbidden)
        plan = mr.plan_solve(p, **opts)
    r = plan.recommendation
    assert r.preconditioner == dict(
        screened="two_level", split="schur", jacobi="jacobi"
    ).get(kind)
    out = plan.pin().solve()
    assert out.result.converged
    assert out.peak_planned_bytes == r.peak_planned_bytes
    torch.testing.assert_close(out.x, mr.solve(p, **opts).x)


def test_trainable_operator():
    weights, _, b = problem(5, 4)
    a = mr.Mix(weights.requires_grad_(), (4,))
    plan = mr.plan_solve(
        mr.LeastSquares(a, b, 1), implicit=True, memory=168, check=1
    ).pin()
    assert "trainable" in plan.facts.parameters
    x = plan.solve().x
    (g,) = torch.autograd.grad(x.abs().square().sum(), weights)
    w = weights.cdouble()
    ref = torch.linalg.solve(w.mH @ w + torch.eye(4), w.mH @ b.cdouble())
    (exact,) = torch.autograd.grad(ref.abs().square().sum(), weights)
    torch.testing.assert_close(g, exact, rtol=3e-4, atol=2e-5)
    with torch.no_grad():
        weights.add_(0.25)
    with pytest.raises(RuntimeError, match="pinned"):
        plan.solve()


def test_packed_explicit_and_weak_shift():
    from test_least_squares_aliases import problem as alias
    from test_problem_packed import problem as packed

    _, a, b = packed()
    plan = mr.plan_solve(
        mr.LeastSquares(a, b, 1), implicit=True, method="direct", optimize="memory"
    )
    assert "packed Hermitian" in plan.recommendation.reason
    assert plan.recommendation.tile == 1
    assert plan.pin().solve().result.converged
    a, b, _, _ = alias(2, 0, True, offset=1)
    plan = mr.plan_solve(mr.LeastSquares(a, b, 0.005))
    assert plan.recommendation.precision == "double"
    assert "weak shift" in plan.recommendation.refusals[0]
    assert plan.pin().solve().precision == "double"
    with pytest.raises(FloatingPointError, match="weak shift"):
        plan.override(precision="single").pin().solve()


def test_circulant_setup_without_krylov(monkeypatch):
    from mrlang import _circulant_solve
    from test_problem_circulant import weighted

    p, ref = weighted()
    with monkeypatch.context() as m:
        m.setattr(_circulant_solve, "scaled", forbidden)
        plan = mr.plan_solve(p, method="cg", precond="auto", check=1)
    assert plan.recommendation.preconditioner == "circulant"
    out = plan.pin().solve()
    assert out.preconditioner == "circulant"
    torch.testing.assert_close(out.x.cdouble(), ref, rtol=1e-4, atol=2e-4)


def test_pinned_derivative_cannot_retile():
    a, b, _, _ = weighted_grid("real", inverse=False)
    p = mr.LeastSquares(a, b.requires_grad_(), 4)
    plan = mr.plan_solve(p, memory="24KiB", implicit=True)
    assert "Cartesian aliases" in plan.facts.separation
    out = plan.pin().solve()
    with (
        mr.memory(budget=out.peak_planned_bytes - 1),
        pytest.raises(MemoryError, match="partition"),
    ):
        torch.autograd.grad(out.x.abs().sum(), b)


def test_local_guard_respects_pins_and_panel_limit(monkeypatch):
    weights = torch.eye(3).unsqueeze(-1).repeat(1, 1, 64)
    task = mr.LeastSquares(
        mr.Mix(weights, (3, 64)), torch.ones(3, 64, dtype=torch.complex64), 0.05
    )
    seen = []
    run = _least_squares._normal_solve

    def trace(*args, **kwargs):
        seen.append(kwargs.get("single"))
        return run(*args, **kwargs)

    monkeypatch.setattr(_least_squares, "_normal_solve", trace)
    plan = mr.plan_solve(task)
    assert plan.recommendation.precision == "double" and not seen
    assert "image error risk" in plan.recommendation.refusals[0]
    assert plan.solve().precision == "double" and seen == [False]
    one = plan.override(precision="single", method="direct", optimize="memory")
    assert one.recommendation.precision == "single"
    assert (
        plan.override(
            memory=one.recommendation.peak_planned_bytes
        ).recommendation.precision
        == "single"
    )
    try:
        one.solve()
    except FloatingPointError:
        pass
    assert seen == [False, True]


@pytest.mark.parametrize("aliases", [True, False])
def test_explicit_partition(aliases):
    from test_problem_packed import problem as packed

    if aliases:
        a, b, _, _ = weighted_grid("real", inverse=False)
    else:
        _, a, b = packed()
    p = mr.LeastSquares(a, b, 4)
    plan = mr.plan_solve(p, implicit=True, method="direct", tile=3)
    assert plan.recommendation.tile == 3
    x = plan.pin().solve(b.requires_grad_())
    assert x.tile == 3
    (g,) = torch.autograd.grad(x.x.abs().square().sum(), b)
    assert torch.isfinite(g).all()
    assert plan.override(tile=2).pin().solve().tile == 2
    for changes in (
        dict(tile=True),
        dict(tile=1025),
        dict(method="cg"),
        dict(optimize="memory"),
    ):
        with pytest.raises(ValueError, match="tile"):
            plan.override(**changes)
    with pytest.raises(MemoryError):
        plan.override(memory=1)


@pytest.mark.parametrize("strength", [0.2, 0.985, 1.0])
def test_square_phase_feedback_stays_explicit(strength):
    # Circular shift feedback. Singular at unit strength with incompatible DC.
    n = 32
    phase = torch.arange(n, dtype=torch.float64) * (2 * torch.pi / n)
    spectrum = (1 - strength * torch.exp(1j * phase)).cfloat().expand(n, n).contiguous()
    fft = mr.FFT((n, n), (0, 1), centred=False)
    a = fft.H @ mr.Diagonal(spectrum) @ fft
    data = torch.randn(
        (n, n), dtype=torch.complex64, generator=torch.Generator().manual_seed(259)
    )
    data.add_(1)
    with pytest.raises(TypeError):
        mr.plan_solve(a)
    out = mr.gmres(a, data, restart=8, iters=64, tol=1e-5)
    rhs = torch.fft.fft2(data.cdouble(), norm="ortho")
    error = (
        spectrum * torch.fft.fft2(out.x.cdouble(), norm="ortho") - rhs
    ).norm() / rhs.norm()
    assert out.converged == bool(error <= 1e-5)
    if strength < 1:
        ref = torch.fft.ifft2(rhs / spectrum, norm="ortho")
        if strength == 0.2:
            assert out.converged
            torch.testing.assert_close(out.x.cdouble(), ref, rtol=5e-5, atol=5e-5)
        else:
            assert not out.converged and out.status == "iteration_limit"
            assert (out.x.cdouble() - ref).norm() > 1e-3 * ref.norm()
    else:
        assert not out.converged and error >= 0.5
