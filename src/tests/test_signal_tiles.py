"""Joint emitted-program scheduling and mixed training objectives."""

import mrlang as mr
import pytest
import torch
from mrlang import _formula, _signal_tiles
from test_signal_curvature import _signal


@pytest.fixture(autouse=True)
def native():
    if _formula.formula_library("cpu") is None:
        pytest.skip("needs native CPU formulas")


def test_emitted_sparsity_and_cache(monkeypatch):
    x = torch.linspace(0.1, 0.8, 12).reshape(4, 3)
    d = torch.ones_like(x)
    model = mr.SignalModel(
        lambda p: torch.cat((2 * p[:, :1], p[:, 1:2].exp(), p[:, 2:].square()), -1)
    )
    products = mr.signal_derivatives(model, x, d, contrasts=1)
    schedule = products.plan.passes
    assert len(schedule) == 18
    assert products.plan.program_table_bytes > 0
    assert [(s.source, s.first, s.product) for s in schedule if s.zero] == [
        ("directional", 0, "jvp"),
        ("directional", 0, "vjp"),
    ]
    assert [s.tangent_channels for s in schedule if s.product == "jvp"] == [
        (0,),
        (1,),
        (2,),
        (),
        (1,),
        (2,),
    ]
    assert [s.image_channels for s in schedule if s.product == "vjp"] == [
        (0,),
        (1,),
        (2,),
        (),
        (1,),
        (2,),
    ]

    # A nonzero literal, uninitialized register or unknown opcode must keep the pass.
    program = products._df.program(_formula.PRODUCT, 0, 1)
    steps, table = program.tables
    for row, column, word in [(0, 3, 7), (0, 0, 255), (1, 1, 1)]:
        other = steps.clone()
        other[row, column] = word
        assert not _signal_tiles._zero(other, table.tolist(), 3)

    def unexpected(*args):
        pytest.fail("unexpected native recompile")

    calls = []
    run = _formula.Formula._run

    def called(self, kind, first, *args, **kwargs):
        calls.append((kind, first))
        return run(self, kind, first, *args, **kwargs)

    monkeypatch.setattr(_formula, "_PROGRAMS", {})
    monkeypatch.setattr(_formula, "_Program", unexpected)
    monkeypatch.setattr(_formula.Formula, "_run", called)
    got = products.mixed(d)
    gt = products.mixed_vjp(torch.ones_like(got))
    expected = torch.stack([x[:, 0] * 0, x[:, 1].exp(), d[:, 2] * 2])
    torch.testing.assert_close(got, expected.cfloat())
    torch.testing.assert_close(gt, expected.T)
    assert calls == [
        (_formula.PRODUCT, 1),
        (_formula.PRODUCT, 2),
        (_formula.ADJOINT, 1),
        (_formula.ADJOINT, 2),
    ]


@pytest.mark.parametrize("chunk", [1, 3])
def test_streamed_products(chunk, monkeypatch):
    rng = torch.Generator().manual_seed(294)
    x = torch.rand(3, 5, 4, generator=rng)
    d, b = torch.randn(2, *x.shape, generator=rng)
    target = torch.randn(4, 5, 3, generator=rng, dtype=torch.complex64).mT
    exact = mr.signal_derivatives(mr.SignalModel(_signal), x, d, contrasts=chunk)
    cap = 8 * 3 * 5 * chunk
    op = mr.signal_derivatives(
        mr.SignalModel(_signal), x, d, contrasts=4, max_contrast_bytes=cap
    )
    assert op.plan.contrast_buffer_bytes == cap
    assert op.plan.contrasts_per_pass == chunk
    assert op.plan.streamed and not exact.plan.streamed

    def request(plan):
        return (*plan.loss(target), *plan.normal_response(b, lam=3.0, precond=x + 1))

    expected = request(exact)
    writes = set()
    run = _formula.Formula._run

    def checked(self, kind, first, count, *args, **kwargs):
        if "y" in kwargs:
            storage = kwargs["y"].untyped_storage()
            assert storage.nbytes() <= cap
            writes.add(storage.data_ptr())
        return run(self, kind, first, count, *args, **kwargs)

    monkeypatch.setattr(_formula.Formula, "_run", checked)
    actual = request(op)
    assert 1 <= len(writes) <= 2
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="complete signal"):
        op.loss(target, objective=lambda y, t: (y - t).abs().sum())


def test_workspace_refusals():
    x = torch.ones(3, 2)
    model = mr.SignalModel(lambda p: p.square())
    with pytest.raises(MemoryError, match="one complex image"):
        mr.signal_derivatives(model, x, x, max_contrast_bytes=8 * 3 - 1)
    with pytest.raises(ValueError, match="positive integer"):
        mr.signal_derivatives(model, x, x, max_contrast_bytes=True)
    with pytest.raises(ValueError, match="complete signal"):
        mr.signal_derivatives(
            model, x, x, max_contrast_bytes=8 * 3, encoding=mr.Diagonal(x.T)
        )


def test_training_objective_with_changing_acquisition():
    rng = torch.Generator().manual_seed(283)
    params, dparams = torch.randn(2, 2, 4, generator=rng)
    features = torch.randn(4, 2, generator=rng)
    mask = torch.tensor([1.0, 0.0, 1.0, 1.0])
    w, dw, target, probe = torch.randn(4, 4, 4, generator=rng, dtype=torch.complex64)

    def predict(p):
        return torch.sigmoid(features.to(p) @ p)

    def objective(y, t):
        return (mask * torch.sqrt(1 + (y - t).abs().square())).mean()

    x, d = torch.func.jvp(predict, (params,), (dparams,))
    plan = mr.signal_derivatives(
        mr.SignalModel(_signal),
        x,
        d,
        encoding=mr.Diagonal(w),
        dencoding=mr.Diagonal(dw),
        contrasts=2,
    )
    val, (grad,), (dg,) = plan.training_loss(
        target, predict, (params,), (dparams,), objective=objective
    )
    noise = mr.uncertainty.Noisy(x, std=0.2)
    var, dvar = plan.variance(noise, probe)

    def reference(t):
        p = (params.double() + t * dparams.double()).requires_grad_()
        tissue = predict(p)
        y = (w.cdouble() + t * dw.cdouble()) * _signal(tissue).T
        value = objective(y, target)
        g = torch.autograd.grad(value, p, retain_graph=True)[0]
        pull = torch.autograd.grad((probe.conj() * y).real.sum(), tissue)[0]
        return value, g, (0.2 * pull).square().sum()

    h = 1e-4
    expected = reference(0)
    _, delta, noise_change = (
        (u - v) / (2 * h) for u, v in zip(reference(h), reference(-h), strict=True)
    )
    for got, want in zip(
        (val, grad, var, dg, dvar), (*expected, delta, noise_change), strict=True
    ):
        torch.testing.assert_close(got, want.to(got), atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="real scalar"):
        plan.loss(target, objective=lambda y, t: y - t)
