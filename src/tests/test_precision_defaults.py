"""Lossy storage is opt-in. No large allocation or device required."""

import mrlang as mr
import pytest
import torch
from mrlang import _native


@pytest.mark.parametrize("value", [None, "", "0", "false", "typo", "1"])
def test_precision_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MRLANG_HALVES", raising=False)
    else:
        monkeypatch.setenv("MRLANG_HALVES", value)
    legacy = value == "1"
    assert _native.halves() == legacy
    model = mr.LookLocker(torch.tensor([0.13, 0.57, 0.82]), (4, 5))
    x = torch.ones(model.ishape, dtype=torch.complex64)
    _, j = model._solver_linearization(x, None)
    assert j._factors()[0].weights.dtype == (
        torch.bfloat16 if legacy else torch.complex64
    )
    if not legacy:
        torch.testing.assert_close(j(x), model.linearize(x)(x), rtol=0, atol=0)


def test_toeplitz_policy_is_part_of_plan_identity(monkeypatch):
    traj = torch.rand(3, 10, 2)
    basis = torch.eye(3)

    def make(**kwargs):
        return mr.NUFFT(traj, (3, 7, 7), basis=basis, **kwargs)

    monkeypatch.delenv("MRLANG_HALVES", raising=False)
    exact = make()
    key = exact._samples_key()
    assert key is not None
    monkeypatch.setenv("MRLANG_HALVES", "1")
    compact = make()
    assert compact._samples_key() != key
    assert compact._narrow(256**3) is torch.bfloat16
    assert exact._narrow(256**3) is None
    assert make(storage=torch.float32)._narrow(256**3) is None
    monkeypatch.delenv("MRLANG_HALVES")
    assert make(storage=torch.bfloat16)._narrow(256**3) is torch.bfloat16
    assert compact._narrow(256**3) is torch.bfloat16


def test_joint_real_coefficients_are_exact_unless_requested(monkeypatch):
    monkeypatch.delenv("MRLANG_HALVES", raising=False)
    jac = torch.full((2, 1, 5), 1.001)
    args = torch.ones(2, 5), torch.ones(1, 5)
    op = mr.Joint(jac, *args)
    assert op.jac.dtype == torch.complex64
    assert torch.equal(op.jac.real, jac)
    assert mr.Joint(jac.bfloat16(), *args).jac.dtype == torch.bfloat16
    monkeypatch.setenv("MRLANG_HALVES", "1")
    assert mr.Joint(jac, *args).jac.dtype == torch.bfloat16
    assert mr.Joint(jac.to(torch.complex64), *args).jac.dtype == torch.complex64


def test_fold_of_explicit_bf16_does_not_round_again(monkeypatch):
    from mrlang import _rewrite

    monkeypatch.delenv("MRLANG_HALVES", raising=False)
    a, b = (
        mr.Diagonal(torch.full((7,), t, dtype=torch.bfloat16)) for t in (1.0, 2**-10)
    )
    combined = _rewrite._joined([(1.0, a, (0, 1)), (1.0, b, (0, 1))])
    assert combined.weights.dtype == torch.float32
    assert torch.equal(combined.weights, torch.full((7,), 1.0 + 2**-10))


@pytest.mark.parametrize("real", [True, False])
def test_framed_image_keeps_exact_pass(monkeypatch, real):
    from mrlang.tools import _Image

    monkeypatch.delenv("MRLANG_HALVES", raising=False)
    model = _Image((5, 7), real, True)
    x = torch.randn(model.ishape, dtype=torch.complex64)
    y, jac = model._framed_linearization(x)
    assert torch.all(jac._factors()[0].weights == 1)
    torch.testing.assert_close(y, model._evaluate(x), rtol=0, atol=0)
    torch.testing.assert_close(jac(x), model.linearize(x)(x), rtol=0, atol=0)
