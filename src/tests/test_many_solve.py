"""Amortized CPU solves keep separate original equations and solver locks."""

import mrlang as mr
import pytest
import torch
from mrlang import _mix_solve


def example(adjoint=False):
    rng = torch.Generator().manual_seed(259)
    w = torch.randn(5, 3, 1, 4, dtype=torch.complex64, generator=rng).expand(5, 3, 2, 4)
    a = mr.Mix(w, (3, 2, 4))
    if adjoint:
        a = a.H
    b = torch.randn((*a.oshape, 4), generator=rng, dtype=w.dtype).movedim(-1, 0)
    b[0].zero_()
    b[1].mul_(1e-6)
    return mr.LeastSquares(a, b, 2), w


@pytest.mark.parametrize("adjoint", [False, True])
def test_shared(adjoint, monkeypatch):
    task, w = example(adjoint)
    calls = []
    original = torch.linalg.cholesky_ex

    def trace(gram):
        calls.append(len(gram))
        return original(gram)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", trace)
    outputs = mr.solve_many(task, precision="double")
    assert len(outputs) == 4 and calls == [4]
    m = w.movedim((0, 1), (-2, -1)).cdouble()
    if adjoint:
        m = m.mH
    for data, out in zip(task.data, outputs, strict=True):
        b = data.movedim(0, -1).unsqueeze(-1).cdouble()
        want = torch.linalg.solve(m.mH @ m + 4 * torch.eye(m.size(-1)), m.mH @ b)
        x = out.x.movedim(0, -1).unsqueeze(-1).cdouble()
        torch.testing.assert_close(x, want, atol=1e-14, rtol=3e-5)
        residual = m @ x - b
        result = out.result
        assert result.converged and result.method == "direct"
        assert "shared Mix" in result.reason
        assert result.residual == pytest.approx(float(residual.norm()), rel=1e-5)
        assert result.initial_normal_residual == pytest.approx(
            float((m.mH @ b).norm()), rel=1e-5
        )
        assert result.normal_residual <= 1e-5 * result.initial_normal_residual


@pytest.mark.parametrize("method", ["auto", "direct"])
def test_small_equation_cannot_hide(monkeypatch, method):
    task, _ = example()
    original = _mix_solve.shifted

    def corrupt(*args, **kwargs):
        x = original(*args, **kwargs)
        x[1].zero_()
        return x

    monkeypatch.setattr(_mix_solve, "shifted", corrupt)
    with pytest.raises(FloatingPointError, match="acquisition 1"):
        mr.solve_many(task, method=method)


def test_budget_and_pins():
    task, _ = example()
    size = task.data.shape[0]
    image = 3 * 2 * 4 * 8
    for method in ("cg", "lsqr", "lsmr"):
        one = mr.solve(
            mr.LeastSquares(task.encoding, task.data[2], 2), method=method, check=1
        )
        cap = one.peak_planned_bytes + (size - 1) * image
        out = mr.solve_many(task, method=method, check=1, memory=cap)
        assert all(
            r.result.method == method and r.peak_planned_bytes == cap for r in out
        )
        with pytest.raises(MemoryError):
            mr.solve_many(task, method=method, check=1, memory=cap - 1)
    # Enough for independent direct panels, short of the joint state.
    with mr.memory(budget=5000):
        out = mr.solve_many(task, precision="double", memory="4MiB")
    for item in out:
        assert item.peak_planned_bytes <= 5000 and "shared batch" in item.refusals[0]
        assert item.result.method == "direct"
    assert out[2].precision == "double"


def test_recheck_and_limits():
    task, w = example()
    x = mr.solve_many(task)[2].x
    # Change the compact storage actually bound to the operator.
    task.encoding._spread.compact.zero_()
    assert x.norm() > 0 and mr.solve_many(task)[2].x.norm() == 0
    for data in (task.data[:0], task.data[0], task.data.requires_grad_()):
        with pytest.raises(ValueError):
            mr.solve_many(mr.LeastSquares(task.encoding, data, 2))
    with pytest.raises(ValueError, match="fixed"):
        a = mr.Mix(w.clone().requires_grad_(), task.encoding.ishape)
        mr.solve_many(mr.LeastSquares(a, task.data.detach(), 2))
    with pytest.raises(TypeError, match="Mix"):
        mr.solve_many(mr.LeastSquares(mr.Diagonal(torch.ones(3)), torch.ones(2, 3), 1))


def test_forward_ad_rejected_under_no_grad():
    task, _ = example()
    ad = torch.autograd.forward_ad
    with torch.no_grad(), ad.dual_level():
        dual = ad.make_dual(task.data, torch.ones_like(task.data))
        with pytest.raises(ValueError, match="fixed"):
            mr.solve_many(mr.LeastSquares(task.encoding, dual, 2))
