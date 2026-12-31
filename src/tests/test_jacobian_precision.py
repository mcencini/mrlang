"""Generated JVP and VJP products against independent complex128 signals."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _runtime

pytestmark = pytest.mark.skipif(_runtime.cpu_lines() is None, reason="needs CPU lines")


def fixture(kind):
    shape = (3, 5)
    times = torch.tensor([0.01, 0.02, 0.04, 0.08])
    if kind == "locker":
        times *= 12
        model = mr.LookLocker(times, shape)

        def signal(x):
            rate, ss, m0 = x
            return ss - (ss + m0) * torch.exp(-t * rate.real)

    else:
        fat = torch.tensor([0.9 + 0.1j, 0.1 - 0.8j, -0.5 + 0.3j, 0.1j])
        model = mr.MultiEcho(times, shape, fat=fat, scale={"field": 5, "R2": 10})

        def signal(x):
            rate, field, water, lipid = x
            decay = torch.exp(t * (2j * math.pi * 5 * field.real - 10 * rate.real))
            return (water + fat.cdouble()[:, None, None] * lipid) * decay

    t = times.double()[:, None, None]
    g = torch.Generator().manual_seed(840)
    x = torch.randn(model.ishape, generator=g, dtype=torch.complex64)
    x[0] = x[0].abs() + 0.1
    dx = torch.randn(model.ishape, generator=g, dtype=x.dtype)
    dy = torch.randn(model.oshape, generator=g, dtype=x.dtype)
    return model, signal, x, dx, dy


@pytest.mark.parametrize("kind", ["locker", "echo"])
@pytest.mark.parametrize("limit", [0.0, 0.1])
def test_products(kind, limit):
    model, signal, x, dx, dy = fixture(kind)
    jac = model.linearize(x)
    point = x.cdouble()
    tangent = torch.func.jvp(signal, (point,), (dx.cdouble(),))[1]
    _, pull = torch.func.vjp(signal, point)
    adjoint = pull(dy.cdouble())[0]
    normal = pull(tangent)[0]
    plan = mr.plan_jacobian(model, x, max_error=limit)
    assert plan.error_bound <= limit
    assert plan.matrix.weights[0].storage == (
        torch.bfloat16 if limit else torch.float32
    )
    assert plan.retained_bytes == x.numel() * dy.shape[0] * (4 if limit else 8)
    assert plan.workspace_bytes == max(x.nbytes + 2 * dy.nbytes, 3 * dy.nbytes)
    f, b = plan.jvp(dx), plan.vjp(dy)
    for result, want, scale, bound in [
        (f, tangent, dx, plan.error_bound),
        (b, adjoint, dy, plan.error_bound),
        (plan.normal(dx), normal, dx, plan.normal_error_bound),
    ]:
        assert (result.cdouble() - want).norm() <= (bound + 4e-6) * scale.norm()
    # Apply the original linearization's complex coefficient matrices
    # directly, independent of both generated passes and the signal oracle.
    matrix, projection = jac._factors()
    direction = dx.cdouble()
    direction[: projection.count].imag.zero_()
    exact = matrix.weights.cdouble()
    forward = torch.einsum("ij...,j...->i...", exact, direction)
    backward = torch.einsum("ij...,i...->j...", exact.conj(), dy.cdouble())
    backward[: projection.count].imag.zero_()
    for got, ref, arg in [(f, forward, dx), (b, backward, dy)]:
        assert (got.cdouble() - ref).norm() <= (plan.error_bound + 1e-6) * arg.norm()
    assert torch.all(b[: plan.reals].imag == 0)
    torch.testing.assert_close((f.conj() * dy).real.sum(), (dx.conj() * b).real.sum())
    # No later linearization or mutation can change the stored coefficients.
    x.zero_()
    model.linearize(x)
    model.times.zero_()
    assert torch.equal(f, plan.jvp(dx))
    assert torch.equal(b, plan.vjp(dy))


def test_budget_and_shared_storage():
    model, _, x, _, _ = fixture("echo")
    plan = mr.plan_jacobian(model, x, max_error=0.1)
    forward, backward = plan.matrix.operator, plan._back
    assert forward.called and backward.called
    assert forward._held[0].data_ptr() == backward._held[0].data_ptr()
    cap = plan.retained_bytes + plan.workspace_bytes
    mr.plan_jacobian(model, x, max_error=plan.error_bound, max_bytes=cap)
    with pytest.raises(MemoryError):
        mr.plan_jacobian(model, x, max_error=0.1, max_bytes=cap - 1)
    with pytest.raises(MemoryError):
        mr.plan_jacobian(model, x, max_bytes=cap)


def test_refusals():
    model, _, x, dx, dy = fixture("locker")
    plan = mr.plan_jacobian(model, x)
    with pytest.raises(TypeError):
        mr.plan_jacobian(mr.RealPart(x.shape, 1), x)
    for bad in [x[1:], x.cdouble(), x.clone().requires_grad_()]:
        with pytest.raises(ValueError, match="fixed"):
            mr.plan_jacobian(model, bad)
    with pytest.raises(ValueError, match="finite"):
        mr.plan_jacobian(model, x * torch.nan)
    with pytest.raises(ValueError, match="fixed"):
        plan.jvp(dx.requires_grad_())
    with pytest.raises(ValueError, match="fixed"):
        plan.vjp(dy[:1])
    with pytest.raises(ValueError, match="fixed"):
        torch.func.jvp(plan.vjp, (dy,), (dy,))
    model.times.requires_grad_()
    with pytest.raises(ValueError, match="fixed model"):
        mr.plan_jacobian(model, x)


def test_no_silent_removal_of_other_factors():
    model, _, x, _, _ = fixture("locker")
    encoded = mr.Diagonal(torch.ones(model.oshape)) @ model
    with pytest.raises(ValueError, match="Mix"):
        mr.plan_jacobian(encoded, x)


def test_custom_model_cannot_reinterpret_a_replaced_matrix():
    class Model(mr.NonlinearOperator):
        ishape = (2, 3, 5)
        oshape = (4, 3, 5)

        def linearize(self, x):
            m = mr.Mix(torch.ones(4, 2, 5, dtype=x.dtype), self.ishape)
            m.weights = torch.ones(4, 2, 1, dtype=x.dtype)
            return m @ mr.RealPart(self.ishape, 1)

    model = Model()
    with pytest.raises(ValueError, match="direct complex64"):
        mr.plan_jacobian(model, torch.ones(model.ishape, dtype=torch.complex64))


def test_expected_products_count_shared_reads():
    model, _, x, _, _ = fixture("echo")
    # Twelve reads tie in the traffic model. A thirteenth favors BF16.
    short = mr.plan_jacobian(model, x, max_error=0.1, expected_products=(1, 1, 5))
    long = mr.plan_jacobian(model, x, max_error=0.1, expected_products=(1, 2, 5))
    assert short.matrix.expected_uses == 12
    assert long.matrix.expected_uses == 13
    assert short.matrix.weights[0].storage == torch.float32
    assert long.matrix.weights[0].storage == torch.bfloat16
    assert short.retained_bytes == 2 * long.retained_bytes
    assert long.matrix.operator._held[0].data_ptr() == long._back._held[0].data_ptr()


def test_normal_gate_and_paired_workspace():
    model, _, x, _, _ = fixture("echo")
    low = mr.plan_jacobian(model, x, max_error=0.1)
    cap = low.retained_bytes + low.workspace_bytes
    # Short use prefers a full matrix. It fits in isolation, but not with
    # the complete staging cost of a normal. Retry the compact candidate.
    assert 2 * low.retained_bytes < cap
    options = dict(max_error=0.1, expected_products=(1, 0, 0))
    fit = mr.plan_jacobian(
        model, x, max_bytes=cap, max_normal_error=low.normal_error_bound, **options
    )
    assert fit.retained_bytes == low.retained_bytes
    assert any("Jacobian workspace" in reason for reason in fit.matrix.refusals)
    with pytest.raises(MemoryError):
        mr.plan_jacobian(model, x, max_bytes=cap - 1, **options)
    with pytest.raises(MemoryError):
        mr.plan_jacobian(model, x, max_bytes=cap, max_normal_error=0, **options)

    # A stricter normal target forces exact storage even at high reuse.
    upper = math.nextafter(low.normal_error_bound, 0.0)
    full = mr.plan_jacobian(
        model, x, max_error=0.1, max_normal_error=upper, expected_products=(0, 0, 20)
    )
    assert full.normal_error_bound == full.error_bound == 0
    assert any("normal bound" in reason for reason in full.matrix.refusals)


def test_normal_bound_against_real_block_spectra():
    model, _, x, _, _ = fixture("locker")
    plan = mr.plan_jacobian(model, x, max_error=0.1)
    matrix, projection = model.linearize(x)._factors()

    def gram(w):
        a, b = w.real, w.imag
        block = torch.cat((torch.cat((a, -b), 1), torch.cat((b, a), 1)), 0)
        block[:, a.shape[1] : a.shape[1] + projection.count] = 0
        block = block.movedim((0, 1), (-2, -1))
        return block.mT @ block

    w = matrix.weights
    rounded = torch.view_as_complex(torch.view_as_real(w).bfloat16().double())
    exact_change = torch.linalg.matrix_norm(
        gram(w.cdouble()) - gram(rounded), ord=2
    ).amax()
    assert 0 < exact_change <= plan.normal_error_bound


def test_adjoint_rejection_resumes_search(monkeypatch):
    from mrlang import _composed
    from mrlang._linop import _Adjoint

    model, _, x, _, _ = fixture("locker")
    compose = _composed.composed

    def reject_narrow_back(op, device):
        if isinstance(op, _Adjoint) and op.op.weights.dtype == torch.bfloat16:
            return "missing compact reverse"
        return compose(op, device)

    monkeypatch.setattr(_composed, "composed", reject_narrow_back)
    p = mr.plan_jacobian(model, x, max_error=0.1)
    assert p.matrix.weights[0].storage == torch.float32
    assert any("missing compact reverse" in reason for reason in p.matrix.refusals)

    # The second plan would only fit if its missing reverse were available.
    # An already bound reference can still solve the entire equation.
    room = p.retained_bytes // 2 + p.workspace_bytes
    cap = p.retained_bytes + 8 * x.nbytes + room
    dy = torch.ones(model.oshape, dtype=x.dtype)
    out = mr.jacobian_step(model, x, dy, lam=1, max_error=0.1, max_bytes=cap)
    assert out.compact_bytes == 0 and out.relative_residual <= 1e-5


def test_stage_constraints_are_validated():
    model, _, x, _, _ = fixture("locker")
    for value in (True, math.nan, math.inf, -1):
        with pytest.raises(ValueError, match="max_normal_error"):
            mr.plan_jacobian(model, x, max_normal_error=value)
    for value in (1, (0, 0, 0), (1, 0), (0, 1, -1), (True, 0, 0), (0, 0, 0.5)):
        with pytest.raises(ValueError, match="expected_products"):
            mr.plan_jacobian(model, x, expected_products=value)


def test_tiny_normal_still_requires_exact_storage_at_zero():
    class Model(mr.NonlinearOperator):
        ishape = (2, 3, 5)
        oshape = (4, 3, 5)

        def linearize(self, x):
            w = torch.full((4, 2, 3, 5), 1.003e-30 + 0.1e-30j, dtype=x.dtype)
            return mr.Mix(w, self.ishape) @ mr.RealPart(self.ishape, 1)

    model = Model()
    x = torch.ones(model.ishape, dtype=torch.complex64)
    low = mr.plan_jacobian(model, x, max_error=1e-20)
    assert 0 < low.normal_error_bound < torch.finfo(torch.float32).tiny
    exact = mr.plan_jacobian(model, x, max_error=1e-20, max_normal_error=0)
    assert exact.matrix.weights[0].storage == torch.float32
    assert "normal bound" in exact.matrix.weights[0].reason
    assert exact.normal_error_bound == 0


def acquisition():
    model, signal, x, dx, _ = fixture("echo")
    g = torch.Generator().manual_seed(871)
    maps = torch.randn((3, 3, 5), generator=g, dtype=dx.dtype)
    mask = (torch.rand(model.oshape, generator=g) > 0.3).float()
    encoding = mr.Sense(maps, image_shape=model.oshape, mask=mask)
    dy = torch.randn(encoding.oshape, generator=g, dtype=x.dtype)

    def measured(z):
        images = signal(z) * maps.cdouble()[:, None]
        axes = (-2, -1)
        shifted = torch.fft.ifftshift(images, dim=axes)
        data = torch.fft.fftn(shifted, dim=axes, norm="ortho")
        return torch.fft.fftshift(data, dim=axes) * mask

    return model, measured, x, dx, dy, encoding, maps


@pytest.mark.parametrize("limit", [0.0, 0.02, 0.04])
def test_encoded_products(limit):
    model, measured, x, dx, dy, encoding, maps = acquisition()
    p = mr.plan_jacobian(model, x, encoding=encoding, max_error=limit)
    assert p.oshape == encoding.oshape
    assert p.error_bound <= limit
    assert p.matrix.weights[0].storage == (torch.bfloat16 if limit else torch.float32)
    assert p.encoding.weights[-1].storage == (
        torch.bfloat16 if limit == 0.04 else torch.complex64
    )
    point = x.cdouble()
    tangent = torch.func.jvp(measured, (point,), (dx.cdouble(),))[1]
    _, pull = torch.func.vjp(measured, point)
    for result, want, scale, bound in [
        (p.jvp(dx), tangent, dx, p.error_bound),
        (p.vjp(dy), pull(dy.cdouble())[0], dy, p.error_bound),
        (p.normal(dx), pull(tangent)[0], dx, p.normal_error_bound),
    ]:
        assert (result.cdouble() - want).norm() <= (bound + 5e-6) * scale.norm()
    before = p.normal(dx)
    maps.zero_()
    assert torch.equal(before, p.normal(dx))


def test_encoded_joint_limits_and_reuse():
    model, _, x, _, dy, encoding, _ = acquisition()

    def plan(products, **kw):
        return mr.plan_jacobian(
            model,
            x,
            encoding=encoding,
            max_error=0.04,
            expected_products=products,
            **kw,
        )

    short, long = (1, 0, 0), (0, 0, 7)
    high, low = plan(short), plan(long)
    assert high.error_bound == 0 < low.error_bound
    assert low.matrix.expected_uses == low.encoding.expected_uses == 14
    assert low.retained_bytes < high.retained_bytes
    image = math.prod(model.oshape) * 8
    scratch = max(low.encoding.workspace_bytes, 8 * low._encoding_back.work)
    assert low.workspace_bytes == image + dy.nbytes + scratch
    assert low.workspace_bytes < 3 * image + dy.nbytes
    cap = low.retained_bytes + low.workspace_bytes
    assert plan(short, max_bytes=cap).retained_bytes == low.retained_bytes
    with pytest.raises(MemoryError):
        plan(long, max_bytes=cap - 1)
    with pytest.raises(MemoryError):
        plan(long, max_bytes=cap, max_normal_error=0)
    middle = plan(long, max_normal_error=0.4)
    assert middle.normal_error_bound <= 0.4 < low.normal_error_bound
    assert low.retained_bytes < middle.retained_bytes < high.retained_bytes
    assert any("normal bound" in why for why in middle.matrix.refusals)


def test_encoded_refusals():
    model, _, x, _, _, encoding, maps = acquisition()
    with pytest.raises(TypeError, match="LinearOperator"):
        mr.plan_jacobian(model, x, encoding=model)
    with pytest.raises(ValueError, match="encoding input"):
        mr.plan_jacobian(model, x, encoding=encoding.H)
    p = mr.plan_jacobian(model, x, encoding=encoding)
    with pytest.raises(ValueError, match="shape"):
        p.vjp(x)
    maps.requires_grad_()
    with pytest.raises(ValueError, match="fixed"):
        mr.plan_jacobian(model, x, encoding=encoding)


def test_attenuation_can_admit_a_larger_local_perturbation():
    model, _, x, _, _ = fixture("locker")
    local = mr.plan_jacobian(model, x, max_error=0.1)
    limit = local.error_bound / 2
    encoding = mr.Diagonal(torch.full(model.oshape, 0.25))
    p = mr.plan_jacobian(model, x, encoding=encoding, max_error=limit)
    assert p.matrix.error_bound == local.error_bound > limit
    assert p.error_bound == local.error_bound / 4
    assert p.normal_error_bound == local.normal_error_bound / 16


def test_encoded_gauss_newton_correction():
    """Convergence on a rounded equation can leave the original unsolved."""
    model, measured, x, _, dy, encoding, _ = acquisition()

    def real_signal(v):
        y = measured(torch.view_as_complex(v.contiguous()))
        return torch.view_as_real(y).flatten()

    # Small independent dense reference in real coordinates, including
    # channels where the signal ignores the imaginary parameter.
    point = torch.view_as_real(x.cdouble())
    j = torch.autograd.functional.jacobian(real_signal, point).flatten(1)
    lam = 1.0
    lhs = j.T @ j + lam * torch.eye(j.shape[1], dtype=j.dtype)
    rhs = j.T @ torch.view_as_real(dy.cdouble()).flatten()
    exact = torch.linalg.solve(lhs, rhs)
    full = mr.plan_jacobian(model, x, encoding=encoding)
    target = full.vjp(dy)
    for limit in (0.02, 0.04):
        plan = mr.plan_jacobian(
            model, x, encoding=encoding, max_error=limit, expected_products=(0, 1, 80)
        )
        opts = dict(lam=lam, iters=80, check=1, tol=1e-6)
        b = plan.vjp(dy)
        step = mr.cg(plan.normal, b, **opts)
        assert (b - plan.normal(step) - lam * step).norm() < 3e-6 * b.norm()

        residual = target - full.normal(step) - lam * step
        assert residual.norm() > 1e-4 * target.norm()
        corrected = step + mr.cg(plan.normal, residual, **opts)
        assert (
            target - full.normal(corrected) - lam * corrected
        ).norm() < 2e-5 * target.norm()
        observed = torch.view_as_real(corrected.cdouble()).flatten()
        assert (observed - exact).norm() < 2e-5 * exact.norm()

        # The checked solver forms the RHS once with the original
        # coefficients and applies the compact normal only inside CG.
        out = mr.jacobian_step(
            model, x, dy, encoding=encoding, lam=lam, max_error=limit, tol=2e-5
        )
        first, second = out.compact_residuals
        assert first > 1e-4
        assert second == out.relative_residual <= 2e-5
        observed = torch.view_as_real(out.step.cdouble()).flatten()
        assert (observed - exact).norm() < 2e-5 * exact.norm()
        assert (lhs @ observed - rhs).norm() < 2e-5 * rhs.norm()


def test_checked_step_budget_and_fallback():
    model, _, x, _, dy, encoding, _ = acquisition()
    ref = mr.plan_jacobian(model, x, encoding=encoding)
    low = mr.plan_jacobian(model, x, encoding=encoding, max_error=0.04)
    work = 3 * math.prod(model.oshape) * 8
    assert work < min(ref.workspace_bytes, low.workspace_bytes)
    # Only the reduced matrix and coil maps are new. The binary mask
    # and centered transform phase tables are shared with the reference.
    added = low.matrix.retained_bytes + low.encoding.weights[-1].retained_bytes
    cap = ref.retained_bytes + added + work + 7 * x.nbytes
    minimum = ref.retained_bytes + work + 6 * x.nbytes

    def solve(budget, **opts):
        return mr.jacobian_step(
            model,
            x,
            dy,
            encoding=encoding,
            lam=1.0,
            max_error=0.04,
            max_bytes=budget,
            **opts,
        )

    # A tight residual forces a fresh reference solve after two updates.
    out = solve(cap, tol=2e-6)
    assert out.total_bytes == cap
    assert out.reference_bytes == ref.retained_bytes
    assert out.compact_bytes == added < low.retained_bytes
    assert out.workspace_bytes == work
    assert out.state_bytes == 7 * x.nbytes
    assert out.relative_residual <= 2e-6 < out.compact_residuals[-1]
    # A larger standalone plan can cost less when the original matrix
    # or the original maps stay shared. Test every boundary and its neighbor.
    assert (cap, minimum) == (8580, 6960)
    for budget, total, extra in (
        (8579, 8100, 1140),
        (8100, 8100, 1140),
        (8099, 7920, 960),
        (7920, 7920, 960),
        (7919, 7620, 180),
        (7620, 7620, 180),
        (7619, 7140, 180),
        (7140, 7140, 180),
    ):
        fit = solve(budget, tol=2e-5)
        assert fit.total_bytes == total <= budget
        assert fit.compact_bytes == extra
        assert fit.relative_residual == fit.compact_residuals[-1] <= 2e-5
    for budget in (7139, minimum):
        full = solve(budget, tol=2e-6)
        assert not full.compact_residuals
        assert full.total_bytes == minimum
        assert full.compact_bytes == 0
        torch.testing.assert_close(full.step, out.step)
    assert solve(cap, max_normal_error=0).total_bytes == minimum
    with pytest.raises(MemoryError):
        solve(minimum - 1)
    with pytest.raises(RuntimeError, match="original relative residual"):
        solve(cap, iters=1)


def test_checked_step_single_linearization_and_zero_rhs(monkeypatch):
    model, _, x, _, dy = fixture("locker")
    calls = []
    original = model.linearize

    def once(point):
        calls.append(point)
        return original(point)

    monkeypatch.setattr(model, "linearize", once)
    out = mr.jacobian_step(model, x, dy.zero_(), lam=1, max_error=0.1)
    assert len(calls) == 1
    assert out.compact_bytes and not out.compact_residuals
    assert not out.step.any() and out.relative_residual == 0


def test_checked_step_refusals():
    model, _, x, _, dy = fixture("echo")
    for args in (
        dict(lam=0),
        dict(lam=math.inf),
        dict(lam=True),
        dict(tol=math.nan),
        dict(iters=False),
        dict(max_bytes=True),
        dict(max_error=-1),
        dict(max_normal_error=-1),
    ):
        with pytest.raises(ValueError):
            mr.jacobian_step(model, x, dy, **({"lam": 1.0} | args))
    for bad in (dy * math.nan, dy[1:], dy.clone().requires_grad_()):
        with pytest.raises(ValueError):
            mr.jacobian_step(model, x, bad, lam=1)
    with pytest.raises(MemoryError, match="CG state"):
        mr.jacobian_step(model, x, dy, lam=1, max_bytes=0)


def test_checked_step_reserves_larger_reference_workspace(monkeypatch):
    from dataclasses import replace

    from mrlang import _jacobian_precision as precision

    model, _, x, _, dy, encoding, _ = acquisition()
    bind = precision._bind

    def larger_reference(stage, error, *args):
        plan = bind(stage, error, *args)
        if error == 0:
            return replace(plan, workspace_bytes=plan.workspace_bytes + 64)
        return plan

    opts = dict(encoding=encoding, lam=1.0, max_error=0.04, tol=2e-5)
    monkeypatch.setattr(precision, "_bind", larger_reference)
    mixed = mr.jacobian_step(model, x, dy, **opts)
    assert mixed.compact_bytes
    cap = mixed.total_bytes - x.nbytes - 1
    out = mr.jacobian_step(model, x, dy, max_bytes=cap, **opts)
    assert out.total_bytes <= cap
    assert 0 < out.compact_bytes < mixed.compact_bytes


def test_encoded_data_released_before_signal_pullback(monkeypatch):
    import weakref

    model, _, x, dx, _, encoding, _ = acquisition()
    plan = mr.plan_jacobian(model, x, encoding=encoding, max_error=0.04)
    expected = plan.vjp(plan.jvp(dx))
    forward, backward = plan.jvp, plan._pullback
    calls = []

    def observe(self, v):
        data = forward(v)
        calls.append(weakref.ref(data))
        return data

    def check(self, v):
        assert calls[-1]() is None
        return backward(v)

    monkeypatch.setattr(type(plan), "jvp", observe)
    monkeypatch.setattr(type(plan), "_pullback", check)
    torch.testing.assert_close(plan.normal(dx), expected)
    assert len(calls) == 1


@pytest.mark.parametrize("limit", [0.02, 0.04])
def test_shared_snapshot_storage(limit):
    from mrlang import _composed
    from mrlang._jacobian_precision import _step_plans

    model, _, x, dx, dy, encoding, maps = acquisition()
    ref, compact, state, added = _step_plans(model, x, dy, encoding, limit, None, None)

    def allocations(p):
        return {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for op in (
                p.matrix.operator,
                p._back,
                p.encoding.operator,
                p._encoding_back,
                p._encoding_normal,
            )
            for t in _composed._arrays(op._held, "cpu")
        }

    a, b = allocations(ref), allocations(compact)
    assert sum((a | b).values()) == ref.retained_bytes + added
    shared = sum(a[k] for k in a.keys() & b.keys())
    assert shared == ref.encoding.retained_bytes - (maps.nbytes if limit == 0.04 else 0)
    assert shared > 0
    before = ref.normal(dx), compact.normal(dx)
    for plan, actual in zip((ref, compact), before, strict=True):
        assert plan._encoding_normal is not None
        torch.testing.assert_close(actual, plan.vjp(plan.jvp(dx)))
    maps.zero_()
    assert torch.equal(before[0], ref.normal(dx))
    assert torch.equal(before[1], compact.normal(dx))


@pytest.mark.parametrize("fallback", [False, True])
def test_correction_consumes_residual_and_replays_rhs(monkeypatch, fallback):
    import weakref

    from mrlang import _jacobian_precision as precision
    from mrlang import _native

    if fallback:
        monkeypatch.setattr(_native, "library", lambda *args: None)
    elif _runtime.solver_library("cpu") is None:
        pytest.skip("needs native CPU solves")
    model, _, x, _, dy, encoding, maps = acquisition()
    saved = [t.clone() for t in (x, dy, maps)]
    original = precision.JacobianPlan.vjp
    correct = precision._correction
    targets = []
    checks = []

    def vjp(self, data):
        out = original(self, data)
        targets.append(weakref.ref(out))
        return out

    def consumed(normal, residual, **settings):
        checks.append(targets[-1]() is None)
        before = residual.clone()
        delta = correct(normal, residual, **settings)
        assert not torch.equal(before, residual)
        assert residual.data_ptr() != delta.data_ptr()
        return delta

    monkeypatch.setattr(precision.JacobianPlan, "vjp", vjp)
    monkeypatch.setattr(precision, "_correction", consumed)
    for tol in (2e-5, 2e-6):
        # The second tolerance also forces a fresh reference CG after replay.
        how = dict(encoding=encoding, lam=1.0, max_error=0.04, tol=tol)
        targets.clear()
        checks.clear()
        normal = mr.jacobian_step(model, x, dy, **how)
        assert checks == [False] and len(targets) == 1
        tight = mr.jacobian_step(model, x, dy, max_bytes=8100, **how)
        assert checks == [False, True] and len(targets) == 3
        assert tight.state_bytes == 6 * x.nbytes
        assert normal.total_bytes - tight.total_bytes == x.nbytes
        assert torch.equal(tight.step, normal.step)
        assert tight.compact_residuals == normal.compact_residuals
        assert tight.relative_residual == normal.relative_residual <= tol
        assert (tight.compact_residuals[-1] > tol) == (tol == 2e-6)
        for t, before in zip((x, dy, maps), saved, strict=True):
            assert torch.equal(t, before)


def test_correction_refuses_borrowed_or_incompatible_buffers():
    from mrlang import _loops, _solvers

    y = torch.ones((2, 3), dtype=torch.complex64)
    for solve in (_loops.cg, _solvers._cg_in_python):
        for rhs in (y[:1], y.mT, y.conj(), y.clone().requires_grad_(), y.cdouble()):
            with pytest.raises(ValueError, match="private contiguous"):
                solve(None, rhs, 1, None, 2, 1e-4, 1, consume=True)
        with pytest.raises(ValueError, match="private contiguous"):
            solve(None, y, 1, y, 2, 1e-4, 1, consume=True)
    with pytest.raises(ValueError, match="private contiguous"):
        _loops.cg(None, y, 1, None, 2, 1e-4, 1, apart=1, consume=True)
    assert torch.equal(y, torch.ones_like(y))


@pytest.mark.parametrize("samples", [1, 5, 15])
@pytest.mark.parametrize("limit", [0.0, 0.1])
def test_broadcast_matching_jacobian_blocks(samples, limit):
    _, _, x, dx, dy = fixture("echo")
    g = torch.Generator().manual_seed(893)
    matrix = torch.randn(4, 4, samples, generator=g, dtype=x.dtype)
    w = matrix.repeat(1, 1, 15 // samples).reshape(4, 4, 3, 5)

    class Model(mr.NonlinearOperator):
        ishape = oshape = tuple(x.shape)

        def linearize(self, x):
            return mr.Mix(w, x.shape) @ mr.RealPart(x.shape, 2)

    model = Model()
    plan = mr.plan_jacobian(model, x, max_error=limit)
    assert plan.retained_bytes == samples * 16 * (4 if limit else 8)
    assert plan.error_bound <= limit
    cap = plan.retained_bytes + plan.workspace_bytes
    with pytest.raises(MemoryError):
        mr.plan_jacobian(model, x, max_error=limit, max_bytes=cap - 1)
    exact = w.cdouble()
    w.zero_()
    direction = dx.cdouble()
    direction[:2].imag.zero_()
    f = torch.einsum("ij...,j...->i...", exact, direction)
    b = torch.einsum("ij...,i...->j...", exact.conj(), dy.cdouble())
    b[:2].imag.zero_()
    for got, want, arg in [(plan.jvp(dx), f, dx), (plan.vjp(dy), b, dy)]:
        assert (got.cdouble() - want).norm() <= (plan.error_bound + 2e-6) * arg.norm()


def test_broadcast_checks_bits_of_actual_derivative():
    class Model(mr.NonlinearOperator):
        ishape = oshape = (2, 3, 5)

        def linearize(self, x):
            w = torch.ones(2, 2, 3, 5, dtype=x.dtype)
            w[-1, -1, -1, -1].imag.fill_(-0.0)
            return mr.Mix(w, x.shape) @ mr.RealPart(x.shape, 1)

    model = Model()
    plan = mr.plan_jacobian(model, torch.ones(model.ishape, dtype=torch.complex64))
    assert plan.retained_bytes == 2 * 2 * 3 * 5 * 4  # Exact BF16, dense samples.


def test_shared_step_budget_and_missing_broadcast_pass(monkeypatch):
    from mrlang import _composed

    model, _, x, _, dy = fixture("echo")
    x.copy_(x[:, :1, :1].clone())
    opts = dict(lam=1.0, max_error=0.1, tol=2e-5)
    reference = mr.jacobian_step(model, x, dy, lam=1.0)
    if reference.reference_bytes != 16 * 8:  # a library without that pass
        assert reference.reference_bytes == 15 * 16 * 8
        pytest.skip("no kernel for one matrix shared by all voxels here")
    cap = reference.total_bytes + 16 * 4
    tight = mr.jacobian_step(model, x, dy, max_bytes=cap, **opts)
    assert tight.compact_bytes == 16 * 4
    assert tight.total_bytes == cap
    assert tight.compact_residuals[-1] == tight.relative_residual <= opts["tol"]
    assert not mr.jacobian_step(model, x, dy, max_bytes=cap - 1, **opts).compact_bytes

    compose, linearize = _composed.composed, model.linearize
    calls = []

    def dense_only(op, device):
        if type(op) is mr.Mix and op.weights.ndim == 2:
            return "no broadcast kernel"
        return compose(op, device)

    def counted(point):
        calls.append(point)
        return linearize(point)

    monkeypatch.setattr(_composed, "composed", dense_only)
    monkeypatch.setattr(model, "linearize", counted)
    dense = mr.jacobian_step(model, x, dy, **opts)
    assert len(calls) == 1
    assert dense.reference_bytes == 15 * reference.reference_bytes
    torch.testing.assert_close(dense.step, tight.step)


@pytest.mark.parametrize("reason", ["missing", "scratch", "storage", "strides"])
def test_checked_step_retains_split_workspace_when_needed(monkeypatch, reason):
    from mrlang import _composed

    model, _, x, _, dy, encoding, _ = acquisition()
    opts = dict(encoding=encoding, lam=1.0, max_error=0.04, tol=2e-5)
    fused = mr.jacobian_step(model, x, dy, **opts)
    compose = _composed.composed
    attempts = []

    def limit(op, device):
        if op.ishape != model.oshape or op.oshape != model.oshape:
            return compose(op, device)
        attempts.append(op)
        if reason == "missing":
            return "no encoding normal"
        paired = compose(op, device)
        if reason == "scratch":
            paired.work += dy.numel()
        else:
            paired._held.append(torch.ones(1))
        return paired

    if reason == "strides":
        dy = dy.mT.contiguous().mT
        assert not dy.is_contiguous()
    monkeypatch.setattr(_composed, "composed", limit)
    split = mr.jacobian_step(model, x, dy, **opts)
    assert bool(attempts) == (reason != "strides")
    # The split normal keeps the image and coil stack alive together.
    # The two directions reuse scratch, which can grow with worker count.
    scratch = 0
    for error in (0.0, opts["max_error"]):
        plan = mr.plan_jacobian(model, x, encoding=encoding, max_error=error)
        scratch = max(
            scratch, plan.encoding.workspace_bytes, 8 * plan._encoding_back.work
        )
    buffers = math.prod(model.oshape) * dy.element_size() + dy.nbytes
    assert split.workspace_bytes == buffers + scratch > fused.workspace_bytes
    assert split.compact_bytes == fused.compact_bytes
    torch.testing.assert_close(split.step, fused.step)
    # This cap fits even the fused reference, but not the split reference.
    minimum = fused.reference_bytes + fused.workspace_bytes + 6 * x.nbytes
    with pytest.raises(MemoryError):
        mr.jacobian_step(model, x, dy, max_bytes=minimum, **opts)


def test_step_skips_full_coil_stack_even_with_weighted_mask(monkeypatch):
    from mrlang import _composed

    model, _, x, _, dy, _, maps = acquisition()
    mask = torch.linspace(0.1, 0.9, math.prod(model.oshape)).reshape(model.oshape)
    encoding = mr.Sense(maps, image_shape=model.oshape, mask=mask)
    reference = mr.plan_jacobian(model, x, encoding=encoding)
    target = reference.vjp(dy)
    apply = _composed.Composed._apply_native
    outputs = []

    def observe(self, *args, **kwargs):
        outputs.append(self.oshape)
        return apply(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_composed.Composed, "_apply_native", observe)
        result = mr.jacobian_step(
            model, x, dy, encoding=encoding, lam=1, max_error=0.04, tol=2e-5
        )
    assert model.oshape in outputs and encoding.oshape not in outputs
    assert (
        result.compact_residuals and result.workspace_bytes < reference.workspace_bytes
    )
    residual = target - reference.normal(result.step) - result.step
    assert residual.norm() <= 2e-5 * target.norm()


def varying_echo():
    model = mr.MultiEcho(torch.linspace(0.005, 0.04, 8), (8, 8))
    x = model.initial(R2=25, field=4, water=1 + 0.3j)
    x[0] += torch.linspace(-5, 5, 64).view(8, 8)
    g = torch.Generator().manual_seed(903)
    dy = torch.randn(model.oshape, generator=g, dtype=x.dtype)
    return model, x, dy


def test_reuse_private_tile_without_allocating_rounded_snapshot():
    from mrlang import _jacobian_precision as precision
    from torch.utils._python_dispatch import TorchDispatchMode

    model, x, dy = varying_echo()
    dense = mr.plan_jacobian(model, x, max_error=0.04)
    full = mr.jacobian_step(model, x, dy, lam=1.0)
    tile_bytes = dense.retained_bytes // 8
    cap = full.total_bytes + tile_bytes
    buffers = {torch.bfloat16: [], torch.float64: []}

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype in buffers:
                buffers[out.dtype].append(out.untyped_storage().nbytes())
            return out

    with Observe():
        ref, compact, state, added = precision._step_plans(
            model, x, dy, None, 0.04, None, cap
        )
    assert max(buffers[torch.bfloat16]) == tile_bytes
    assert max(buffers[torch.float64]) == 4 * tile_bytes
    assert added == tile_bytes == compact.matrix.retained_bytes
    assert compact._source.data_ptr() == ref.matrix.operator.op.weights.data_ptr()
    tile = compact.matrix.operator.op.weights
    assert tile.data_ptr() == compact._back._held[0].data_ptr()
    assert tile.untyped_storage().nbytes() == tile_bytes
    assert compact.workspace_bytes + state + precision._joint_bytes(ref, compact) == cap
    assert compact.error_bound == pytest.approx(dense.error_bound, rel=1e-14)
    assert compact.normal_error_bound == pytest.approx(
        dense.normal_error_bound, rel=1e-14
    )
    original = compact._source.clone()
    for product, probe in (("normal", x), ("vjp", dy), ("jvp", x)):
        # No tile contents may survive a refill, even on a repeated call.
        tile.fill_(torch.nan)
        torch.testing.assert_close(
            getattr(compact, product)(probe), getattr(dense, product)(probe)
        )
    assert torch.equal(original, compact._source)


@pytest.mark.parametrize("fallback", [False, True])
def test_tile_budget_and_reference_retry(monkeypatch, fallback):
    from mrlang import _native

    model, x, dy = varying_echo()
    if fallback:
        monkeypatch.setattr(_native, "library", lambda *args: None)
    full = mr.jacobian_step(model, x, dy, lam=1.0)
    opts = dict(lam=1.0, max_error=0.04)
    dense = mr.jacobian_step(model, x, dy, **opts)
    cap = full.total_bytes + dense.compact_bytes // 8
    tiled = mr.jacobian_step(model, x, dy, max_bytes=cap, **opts)
    assert tiled.total_bytes == cap
    assert tiled.relative_residual == tiled.compact_residuals[-1] <= 1e-5
    torch.testing.assert_close(tiled.step, dense.step)
    retry = mr.jacobian_step(model, x, dy, max_bytes=cap, tol=5e-7, **opts)
    assert retry.relative_residual <= 5e-7 < retry.compact_residuals[-1]
    fits = mr.jacobian_step(model, x, dy, max_bytes=cap - 1, **opts)
    assert not fits.compact_bytes and not fits.compact_residuals


def test_missing_tile_kernel_preserves_reference(monkeypatch):
    from mrlang import _composed

    model, x, dy = varying_echo()
    full = mr.jacobian_step(model, x, dy, lam=1.0)
    compose = _composed.composed
    attempts = []

    def dense_only(op, device):
        if op.ishape == (16, 8):
            attempts.append(op)
            return "no tile adjoint"
        return compose(op, device)

    monkeypatch.setattr(_composed, "composed", dense_only)
    out = mr.jacobian_step(
        model, x, dy, lam=1.0, max_error=0.04, max_bytes=full.total_bytes + 768
    )
    assert attempts and not out.compact_bytes
    assert torch.equal(out.step, full.step)


def test_streamed_matrix_guards_on_last_tile():
    from mrlang import _jacobian_precision as precision

    # A finite FP32 coefficient can overflow in BF16. Keep checking
    # later coefficients for nonfinite reference values even then.
    w = torch.arange(64, dtype=torch.float32).view(2, 1, 4, 8)
    matrix = mr.Mix(w, (1, 4, 8))
    (exact,), _ = precision._solve_matrix(matrix, 1)
    assert exact.delta == 0
    assert exact.compact.ishape == matrix.ishape
    w[0, 0, -1, -1] = torch.finfo(torch.float32).max
    (overflow,), _ = precision._solve_matrix(matrix, 1)
    assert overflow.fixed and overflow.compact is None
    w[1, 0, -1, -1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        precision._solve_matrix(matrix, 1)


def test_tiled_matrix_obeys_both_error_limits():
    model, x, dy = varying_echo()
    dense = mr.plan_jacobian(model, x, max_error=0.04)
    full = mr.jacobian_step(model, x, dy, lam=1.0)
    cap = full.total_bytes + dense.retained_bytes // 8
    for limit, normal in (
        (math.nextafter(dense.error_bound, 0.0), None),
        (0.04, math.nextafter(dense.normal_error_bound, 0.0)),
    ):
        result = mr.jacobian_step(
            model, x, dy, lam=1, max_error=limit, max_normal_error=normal, max_bytes=cap
        )
        assert not result.compact_residuals and not result.compact_bytes
        assert torch.equal(result.step, full.step)


def test_encoding_union_selects_physical_matrix_before_allocation():
    from mrlang import _jacobian_precision as precision
    from torch.utils._python_dispatch import TorchDispatchMode

    model, x, _ = varying_echo()
    generator = torch.Generator().manual_seed(913)
    maps = torch.randn(4, 8, 8, generator=generator, dtype=x.dtype)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(model.oshape, generator=generator) > 0.3).float()
    encoding = mr.Sense(maps, image_shape=model.oshape, mask=mask)
    dy = torch.randn(encoding.oshape, generator=generator, dtype=x.dtype)

    def plan(cap):
        return precision._step_plans(model, x, dy, encoding, 0.04, None, cap)

    ref, dense, _, added = plan(None)
    size = dense.matrix.retained_bytes
    limit = (
        6 * x.nbytes
        + ref.retained_bytes
        + added
        + max(ref.workspace_bytes, dense.workspace_bytes)
    )
    allocations = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16:
                allocations.append(out.untyped_storage().nbytes())
            return out

    # Both matrices fit until the encoding is included. One byte decides
    # whether the solver can keep the entire rounded matrix.
    assert limit - 1 >= 6 * x.nbytes + 3 * size + ref.workspace_bytes
    with Observe():
        _, tiled, _, tile_added = plan(limit - 1)
    assert max(allocations) < size
    assert tiled.matrix.retained_bytes == size // 8
    assert added - tile_added == 7 * size // 8
    allocations.clear()
    with Observe():
        _, kept, state, kept_added = plan(limit)
    assert max(allocations) == size
    assert kept._source is None and kept_added == added and state == 6 * x.nbytes
    assert torch.equal(
        kept.matrix.operator.op.weights, dense.matrix.operator.op.weights
    )
    for other in (tiled, dense):  # sums of other lengths round differently
        assert kept.error_bound == pytest.approx(other.error_bound, rel=1e-14)
        assert kept.normal_error_bound == pytest.approx(
            other.normal_error_bound, rel=1e-14
        )
    for _ in range(2):
        assert torch.equal(kept.normal(x), tiled.normal(x))


def test_exact_bf16_releases_measurement_tile_before_reference():
    from mrlang import _jacobian_precision as precision
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import TorchDispatchMode

    w = torch.arange(64, dtype=torch.float32).view(2, 1, 4, 8)
    buffers = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16:
                if out.numel() == w.numel():
                    assert buffers and all(b.expired() for b in buffers)
                else:
                    buffers.append(StorageWeakRef(out.untyped_storage()))
            return out

    with Observe():
        (group,), _ = precision._solve_matrix(mr.Mix(w, (1, 4, 8)), w.nbytes)
    assert group.delta == 0
    assert torch.equal(group.compact.weights.float(), w)
