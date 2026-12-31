"""Joint map precision, preconditioning and implicit CPU sensitivities."""

import mrlang as mr
import pytest
import torch
from mrlang import _adaptive_cg as adaptive
from mrlang import _tune_adaptive as tune
from test_adaptive_cg import check, native, problem
from test_adaptive_grad import dense, inputs, products
from torch.autograd import forward_ad


def calibration(m, y, mask, **kwargs):
    p = mr.LeastSquares(mr.Sense(m, mask=mask), y, 0.5)
    with torch.no_grad():
        return mr.tune_adaptive_cg(
            p, reuses=30, rounds=4, cotangent=torch.ones_like(m[0]), **kwargs
        )


def test_joint_storage_and_jacobi(monkeypatch):
    native()
    p, matrix, rhs = problem(weak=True)
    monkeypatch.setattr(
        tune, "_select", lambda _, t, n: t.precond and t.storage == torch.bfloat16
    )
    plan = mr.tune_adaptive_cg(p, accuracy=0.02, reuses=25, precond="auto", rounds=4)
    assert {(t.storage, t.precond) for t in plan.trials} == {
        (dtype, pc)
        for dtype in (torch.bfloat16, torch.complex64)
        for pc in (None, "jacobi")
    }
    for t in plan.trials:
        assert len(t.times_ns) == 4 and t.relative_residual <= 0.02
        assert t.precond_bytes == (rhs.numel() * 4 if t.precond else 0)
    assert plan.selected.precond == "jacobi"
    out = plan.solve(p.data)
    assert "Jacobi" in out.decisions[0]
    assert out.corrections[0].map_storage == torch.bfloat16
    check(out, matrix, rhs, 0.02)


def test_trainable_jacobi_products_and_updated_maps(monkeypatch):
    native()
    (m, y), tangents, mask = inputs()
    observed = []
    cg = adaptive.cg

    def inspect(normal, rhs, **options):
        if rhs.dtype == torch.complex64:
            observed.append(options["precond"].weights.clone())
        return cg(normal, rhs, **options)

    monkeypatch.setattr(adaptive, "cg", inspect)
    plan = calibration(m, y, mask, accuracy=1e-11, precond="jacobi")
    assert plan.implicit and not plan.rejections
    assert m.grad is None and y.grad is None
    assert len(observed) >= 2
    original = mask.clone()
    mask.zero_()

    def replay(a, b, _):
        return plan.solve(b, maps=a).x

    for maps in (m, m * 1.5, m):
        observed.clear()
        args = maps, y
        expected = products(dense, args, tangents, original)
        actual = products(replay, args, tangents, original)
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
        diag = (
            maps.detach().cdouble().abs().square().sum(0) * original.double().mean()
            + 0.25
        )
        assert len(observed) >= 3
        for inverse in observed:
            torch.testing.assert_close(inverse, (diag.min() / diag).float())
    with forward_ad.dual_level():
        a, b = (
            forward_ad.make_dual(v, d) for v, d in zip((m, y), tangents, strict=True)
        )
        actual = forward_ad.unpack_dual(replay(a, b, None)).tangent
        expected = forward_ad.unpack_dual(dense(a, b, original)).tangent
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)


def test_compact_eligibility_rechecked_after_in_place_edit(monkeypatch):
    native()
    (m, y), _, mask = inputs()
    with torch.no_grad():
        m.div_(m.norm(dim=0))
    monkeypatch.setattr(
        tune, "_select", lambda _, t, n: t.precond and t.storage == torch.bfloat16
    )
    plan = calibration(m, y, mask, accuracy=0.02, precond="auto")
    assert plan.selected.storage == torch.bfloat16 and plan.selected.precond
    out = plan.solve(y, maps=m)
    assert out.corrections[0].map_storage == torch.bfloat16
    with torch.no_grad():
        m.mul_(10)
    with pytest.raises(RuntimeError, match="modified"):
        out.x.real.sum().backward()
    fresh = plan.solve(y, maps=m)
    assert fresh.corrections[0].map_storage == torch.complex64
    want = dense(m, y, mask)
    assert (fresh.x - want).norm() <= fresh.image_bound * want.norm()
    (g,) = torch.autograd.grad(fresh.x.real.sum(), (y,))
    (ref,) = torch.autograd.grad(want.real.sum(), (y,))
    torch.testing.assert_close(g, ref, atol=1e-6, rtol=1e-6)


def test_refusals_and_partial_failure(monkeypatch):
    native()
    p, matrix, rhs = problem()
    with pytest.raises(ValueError, match="precond"):
        mr.adaptive_cg(p, precond="auto")
    with pytest.raises(ValueError, match="precond"):
        mr.tune_adaptive_cg(p, reuses=2, precond="invalid")
    for value in (
        torch.zeros_like(p.data[0]),
        p.data,
        p.data[0].real,
        p.data[0] * torch.nan,
    ):
        with pytest.raises(ValueError, match="cotangent"):
            mr.tune_adaptive_cg(p, reuses=1, cotangent=value)
    (m, y), _, mask = inputs()
    plan = calibration(m, y, mask, accuracy=1e-9)
    with pytest.raises(ValueError, match="maps"):
        plan.solve(y)
    with pytest.raises(ValueError, match="maps"):
        plan.solve(y, maps=m * torch.nan)
    sample = tune._sample

    def fail(record, *args):
        if record.inverse is None:
            raise FloatingPointError("missed original target")
        return sample(record, *args)

    monkeypatch.setattr(tune, "_sample", fail)
    plan = mr.tune_adaptive_cg(p, accuracy=1e-9, reuses=2, precond="auto")
    assert plan.selected.precond == "jacobi" and len(plan.rejections) == 1
    check(plan.solve(p.data), matrix, rhs, 1e-9)
    with pytest.raises(FloatingPointError, match="no verified"):
        mr.tune_adaptive_cg(p, reuses=2)


def test_samples_and_rejections(monkeypatch):
    native()
    p, _, _ = problem()
    data = 1j * p.data
    kwargs = dict(reuses=30, accuracy=1e-10, rounds=4)
    for extra in ([p.data, data], [data[:1]], [data * torch.nan]):
        with pytest.raises(ValueError):
            mr.tune_adaptive_cg(p, samples=extra, **kwargs)
    with pytest.raises(ValueError, match="nonzero"):
        mr.tune_adaptive_cg(p, samples=[data * 0], **kwargs)
    sample = tune._sample
    calls = []

    def record(replay, b, q):
        calls.append((replay.inverse is not None, b is data))
        if replay.inverse is None and b is data:
            raise FloatingPointError("failed on next acquisition")
        return sample(replay, b, q)

    monkeypatch.setattr(tune, "_sample", record)
    plan = mr.tune_adaptive_cg(p, samples=[data], precond="auto", **kwargs)
    assert plan.selected.precond == "jacobi"
    assert len(plan.selected.times_ns) == 4 and "sample 1" in plan.rejections[0]
    assert calls.count((True, True)) == 2 and calls.count((False, True)) == 1


def test_reject_one_large_loss_despite_typical_savings():
    def trial(*times):
        return tune.AdaptiveTrial(torch.complex64, 0, times, 0.0, 1, 0, 0)

    assert not tune._select(trial(10, 10, 10, 10), trial(8, 8, 8, 30), 100)
    assert not tune._select(trial(*([10] * 6)), trial(5, 5, 5, 5, 11, 11), 100)
