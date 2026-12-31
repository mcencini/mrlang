"""Fresh CPU recovery and derivative witnesses for #254.16."""

import mrlang as mr
import pytest
import torch
from mrlang import _adaptive_cg as adaptive
from mrlang import _runtime
from test_adaptive_cg import check, problem

pytestmark = pytest.mark.skipif(
    _runtime.solver_library("cpu") is None or _runtime.cpu_lines() is None,
    reason="needs CPU CG and passes",
)


@pytest.mark.parametrize(
    "event", ["diverging", "underflow", "overflow", "unavailable", "condition"]
)
def test_repeatable_recovery(monkeypatch, event):
    p, h, b = problem(5, 7, damp=1e-5 if event == "condition" else 0.5)
    cg = adaptive.cg

    def trial(normal, rhs, **kwargs):
        if rhs.dtype == torch.complex64:
            if event == "condition":
                pytest.fail("unsafe condition entered single precision")
            if event == "diverging":
                return -100 * rhs
            if event == "underflow":
                return rhs * torch.tensor(2.0**-151, dtype=torch.float64).float()
            if event == "overflow":
                return rhs * (torch.full((), torch.finfo(torch.float32).max) * 2)
        return cg(normal, rhs, **kwargs)

    monkeypatch.setattr(adaptive, "cg", trial)
    if event == "unavailable":
        monkeypatch.setattr(_runtime, "cpu_lines", lambda: None)

    def solve():
        result = mr.adaptive_cg(
            p,
            accuracy=1e-10 if event in ("condition", "unavailable") else 0.02,
            map_policy="compact",
        )
        check(result, h, b, 1e-10 if event in ("condition", "unavailable") else 0.02)
        assert result.corrections[-1].arithmetic == torch.float64
        if event in ("condition", "unavailable"):
            assert len(result.corrections) == 1 and event in result.decisions[0]
        else:
            assert [v.outcome for v in result.corrections[:-1]] == [
                "nonfinite" if event == "overflow" else "stagnation"
            ] * 2
        return result

    a, bis = solve(), solve()
    assert a.decisions == bis.decisions and a.corrections == bis.corrections
    assert torch.equal(a.x, bis.x)


def test_refuse_when_rescue_diverges(monkeypatch):
    p, _, _ = problem(5, 7)
    monkeypatch.setattr(adaptive, "cg", lambda op, rhs, **kw: -rhs)
    with pytest.raises(FloatingPointError, match="missed original target"):
        mr.adaptive_cg(p, accuracy=0.01)


@pytest.mark.parametrize("seed", [980, 981, 982])
def test_implicit_through_active_set(seed):
    # Fully sampled one-coil case. A unitary centered DFT gives the
    # closed form below. Differentiate real linear objectives on complex data.
    g = torch.Generator().manual_seed(seed)
    maps = torch.ones(1, 5, 7, dtype=torch.complex64) * (0.997 + 0.006j)
    data = torch.randn(maps.shape, generator=g, dtype=maps.dtype).requires_grad_()
    atoms = torch.randn(11, 7, generator=g, dtype=maps.dtype)
    atoms[1] = atoms[0]
    prior = mr.priors.InDictionary(mr.RefinedDictionary(atoms), axis=-1)
    v = torch.randn(5, 7, generator=g, dtype=maps.dtype)
    problem = mr.LeastSquares(mr.Sense(maps), data, damp=0.5)
    fit = mr.adaptive_cg(problem, accuracy=1e-9, implicit=True)
    actual = prior.prox(fit.x.cfloat(), 1)
    grad = torch.autograd.grad(actual, data, v)[0]
    k = data.cdouble()
    image = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k), norm="ortho"))[0]
    x = image * maps[0].cdouble().conj() / (maps[0].cdouble().abs().square() + 0.25)
    unit = atoms.cdouble() / atoms.cdouble().norm(dim=1, keepdim=True)
    scores = x @ unit.mH
    idx = scores.abs().argmax(1)
    rows = unit[idx]
    expected = rows * (rows.conj() * x).sum(1, keepdim=True)
    want = torch.autograd.grad(expected, data, v.cdouble())[0]
    assert not (idx == 1).any()
    torch.testing.assert_close(actual.cdouble(), expected, rtol=3e-6, atol=2e-6)
    torch.testing.assert_close(grad, want, rtol=3e-6, atol=2e-6)


def test_label_transition_is_not_a_smooth_derivative():
    atoms = torch.eye(2)
    d = mr.RefinedDictionary(atoms)
    x = torch.tensor([[1.0, 1.0 - 2**-18], [1.0, 1.0], [1.0, 1.0 + 2**-18]])
    assert d.match(x, 1).index.tolist() == [0, 0, 1]
    result = mr.priors.InDictionary(d, axis=-1).prox(x.clone(), 1)
    assert (result[0] - result[2]).norm() > 1
