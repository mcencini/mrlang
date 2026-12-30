"""Accelerate only the CG recurrence, always check the original system."""

import mrlang as mr
import pytest
import torch
from mrlang import _least_squares as ls
from test_encoding_solve import compare
from test_trainable_nufft_solve import inputs, matrix

OPTS = dict(
    toeplitz=True, tolerance=1e-6, upsampling=2, psf_tolerance=1e-6, psf_upsampling=2
)


def test_coil_sensitivity_with_fixed_sampling():
    b, m, k, w = inputs()
    op = mr.NUFFT(k, m.shape, weights=w, **OPTS)

    def fit(b, m):
        a = op @ mr.Coils(m, m.shape[1:])
        out = mr.solve(mr.LeastSquares(a, b, 3), implicit=True, accuracy=3e-6, check=1)
        assert "Toeplitz" in out.result.reason
        assert out.result.forward_calls == 1 and out.result.adjoint_calls == 2
        return out.x

    def direct(b, m):
        f = matrix(k.double(), m.shape[1:]) * w.expand(*b.shape[1:]).reshape(-1, 1)
        a = (f * m.flatten(1)[:, None, :]).flatten(0, 1)
        return torch.linalg.solve(
            a.mH @ a + 9 * torch.eye(12), a.mH @ b.flatten()
        ).reshape(3, 4)

    compare(fit, direct, [b, m])
    assert op.toeplitz and op.asked is True


def test_reuse_and_refresh(monkeypatch):
    b, _, k, w = inputs()
    k.requires_grad_()
    a = mr.NUFFT(k, (3, 4), weights=w, **OPTS)
    task = mr.LeastSquares(a, b[0], 3)
    seen = []
    cg = ls._cg_normal

    def trace(*args, **kwargs):
        seen.append(args[0])
        return cg(*args, **kwargs)

    monkeypatch.setattr(ls, "_cg_normal", trace)

    def fit(**opts):
        return mr.solve(task, implicit=True, accuracy=3e-6, check=1, **opts)

    out = fit()
    (grad,) = torch.autograd.grad(out.x.real.sum(), k, create_graph=True)
    torch.autograd.grad(grad.sum(), k)
    first = seen[0]
    assert len(seen) >= 3 and first is not None and all(g is first for g in seen)
    with torch.no_grad():
        k.mul_(0.85)
    fresh = fit()
    assert seen[-1] is not first
    ordinary = fit(optimize="memory")
    assert isinstance(seen[-1], ls._Pair)
    torch.testing.assert_close(fresh.x, ordinary.x, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(out.x, fresh.x)
    with pytest.raises(MemoryError):
        fit(memory=out.peak_planned_bytes - 1)
    with pytest.raises(ValueError):
        fit(method="direct")


@pytest.mark.parametrize("bad_primal", [True, False])
@pytest.mark.parametrize("fixed", [False, True])
def test_guard_original_equation(monkeypatch, bad_primal, fixed):
    b, m, k, w = inputs()
    b.requires_grad_(fixed)
    a = mr.Sense(m, traj=k.requires_grad_(not fixed), weights=w, **OPTS)

    cg = ls._cg_normal

    def broken(*args, **kwargs):
        # CG converges on the wrong operator. The original, independent
        # forward/adjoint check must still refuse both solution directions.
        assert not isinstance(args[0], ls._Pair)
        return cg(mr.Diagonal(torch.ones_like(args[1])), *args[1:], **kwargs)

    def fit():
        return mr.solve(mr.LeastSquares(a, b, 3), implicit=True).x

    if bad_primal:
        monkeypatch.setattr(ls, "_cg_normal", broken)
        with pytest.raises(FloatingPointError, match="original normal"):
            fit()
    else:
        x = fit()
        monkeypatch.setattr(ls, "_cg_normal", broken)
        with pytest.raises(FloatingPointError, match="sensitivity"):
            x.real.sum().backward()


@pytest.mark.parametrize("extra", [dict(compress=True), dict(storage=torch.bfloat16)])
def test_compressed_rejected(extra):
    b, _, k, _ = inputs()
    a = mr.NUFFT(k.requires_grad_(), (3, 4), **OPTS, **extra)
    with pytest.raises(ValueError, match="uncompressed"):
        mr.solve(mr.LeastSquares(a, b[0], 3), implicit=True)


def test_fixed_sampling_data_products():
    b, m, k, w = inputs()
    a = mr.NUFFT(k, (3, 4), weights=w.real, **OPTS)
    f = matrix(k.double(), m.shape[1:]) * w.real.expand(*b.shape[1:]).reshape(-1, 1)

    def fit(data):
        out = mr.solve(
            mr.LeastSquares(a, data, 3), implicit=True, accuracy=3e-6, check=1
        )
        assert "Toeplitz" in out.result.reason
        return out.x

    def direct(data):
        return torch.linalg.solve(
            f.mH @ f + 9 * torch.eye(12), f.mH @ data.flatten()
        ).reshape(3, 4)

    compare(fit, direct, [b[0]])
    assert a.asked is True and a.toeplitz


@pytest.mark.parametrize("index", range(3))
def test_update_between_solve_and_pullback(index):
    b, m, k, w = inputs()
    a = mr.Sense(m, traj=k, weights=w, **OPTS)
    b.requires_grad_()
    task = mr.LeastSquares(a, b, 3)
    x = mr.solve(task, implicit=True).x
    (m, k, w)[index].view(-1)[0].mul_(0.4)
    with pytest.raises(RuntimeError, match="modified|replaced"):
        x.real.sum().backward()
    y = mr.solve(task, implicit=True).x
    current = mr.Sense(m, traj=k, weights=w, **dict(OPTS, toeplitz=False))
    z = mr.solve(mr.LeastSquares(current, b, 3), implicit=True, method="cg").x
    assert not torch.allclose(x, y)
    torch.testing.assert_close(y, z, atol=1e-5, rtol=1e-4)


def test_fixed_sense_budget_and_pins(monkeypatch):
    b, m, k, w = inputs()
    a = mr.Sense(m, traj=k, weights=w, **OPTS)
    task = mr.LeastSquares(a, b, 3)
    cap = 4 * m[0].nbytes + b.nbytes
    first = mr.solve(task, memory=cap)
    assert "Toeplitz" in first.result.reason
    for pin in [
        dict(method="lsqr"),
        dict(method="lsmr"),
        dict(method="direct"),
        dict(precision="double"),
        dict(precond="auto"),
    ]:
        with pytest.raises(ValueError, match="Toeplitz"):
            mr.solve(task, **pin)
    b.requires_grad_()
    with pytest.raises(ValueError):
        mr.solve(task)
    with pytest.raises(MemoryError):
        mr.solve(task, implicit=True, memory=cap - 1)
    seen = []
    cg = ls._cg_normal

    def trace(*args, **kwargs):
        seen.append(args[0])
        return cg(*args, **kwargs)

    monkeypatch.setattr(ls, "_cg_normal", trace)
    for priority in ("latency", "memory"):
        seen.clear()
        out = mr.solve(task, implicit=True, memory=cap, method="cg", optimize=priority)
        assert out.peak_planned_bytes == cap
        torch.testing.assert_close(first.x, out.x, atol=1e-5, rtol=1e-4)
        (grad,) = torch.autograd.grad(out.x.real.sum(), b)
        assert torch.isfinite(grad).all() and grad.norm() > 0
        assert len(seen) == 2
        if priority == "latency":
            assert seen[0] is seen[1] and not isinstance(seen[0], ls._Pair)
        else:
            assert all(isinstance(g, ls._Pair) for g in seen)
