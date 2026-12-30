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
