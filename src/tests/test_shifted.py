"""Private shifted-solution contracts and independent original-equation checks."""

import mrlang as mr
import pytest
import torch
from mrlang import _shifted
from test_precond import disc, spokes


def pointwise():
    d = torch.tensor([1, 2, 0, -0.5])
    return mr.Diagonal(d), torch.tensor([1 + 2j, 2, -3, 0.25])


@pytest.mark.parametrize("kind", ["diagonal", "coils", "mix"])
def test_direct_selection_and_recomputed_residual(kind):
    a, b = pointwise()
    if kind == "coils":
        a = mr.Coils(torch.stack([a.weights, 1j * a.weights]), b.shape)
    elif kind == "mix":
        a = mr.Mix(torch.tensor([[1.0, 2.0, 3.0, 1.0], [-1.0, 2.0, 0.0, 1.0]]), b.shape)
    for method in ("direct", "auto"):
        result = _shifted.solve(a, b, method=method, lam=0.5, precond="auto")
        assert result.method == ("mix" if kind == "mix" else "diagonal")
        assert result.preconditioner == "none"
        r = a.H(a(result.x)) + 0.5 * result.x - b
        assert result.residual == pytest.approx(
            float(r.cdouble().norm() / b.cdouble().norm())
        )
        assert result.residual < 1e-5


@pytest.mark.parametrize("method", ["auto", "cg"])
def test_pinned_cg_inputs_reach_solver_unchanged(monkeypatch, method):
    a, b = pointwise()
    p = mr.Diagonal(torch.ones_like(b.real))
    start = b * 0.1
    settings = dict(iters=20, check=1, x0=start, tol=1e-5, lam=0.5, precond=p)
    seen = []
    cg = mr.cg

    def capture(normal, rhs, **kwargs):
        seen.append(kwargs)
        return cg(normal, rhs, **kwargs)

    monkeypatch.setattr(_shifted._solvers, "cg", capture)
    result = _shifted.solve(a, b, method=method, **settings)
    assert result.method == "cg" and result.preconditioner == "Diagonal"
    assert seen == [settings]
    assert seen[0]["x0"] is start and seen[0]["precond"] is p


def test_preconditioner_alone_pins_cg_and_conflicts_are_errors():
    a, b = pointwise()
    pre = mr.Identity(b.shape)
    answer = _shifted.solve(a, b, method="auto", lam=0.5, precond=pre)
    assert answer.method == "cg" and answer.preconditioner == "Identity"
    for item in (dict(precond=pre), dict(iters=3), dict(check=1), dict(x0=b)):
        with pytest.raises(ValueError, match="conflict"):
            _shifted.solve(a, b, method="direct", lam=0.5, **item)


def test_nufft_delegation_and_locks():
    a = mr.NUFFT(spokes(64, 24), (64, 64), toeplitz=False)
    b = a.H(a(disc(64)))
    top = float(mr.max_eig(a.N, b))
    for method, pre, expected in [("auto", None, "none"), ("cg", "auto", "Circulant")]:
        result = _shifted.solve(
            a, b, lam=top * 1e-3, method=method, iters=300, precond=pre, top=top
        )
        assert result.method == "cg" and result.preconditioner == expected
        assert result.residual <= 1e-5 + torch.finfo(torch.float32).eps
    plain = _shifted.solve(a, b, lam=top, method="auto", precond="auto")
    assert plain.preconditioner == "none" and "scale" in plain.reason
    with pytest.raises(ValueError, match="no verified"):
        _shifted.solve(a, b, method="direct", lam=top)


def test_no_retry_after_failed_original_residual():
    a, b = pointwise()
    with pytest.raises(FloatingPointError, match="cg .*original residual"):
        _shifted.solve(a, b, method="auto", lam=0.5, iters=1)


def test_unsupported_requests_are_not_reinterpreted():
    a, b = pointwise()
    for setting in (
        dict(method="automatic"),
        dict(precond="choose"),
        dict(lam=1e-40),
        dict(check=0),
        dict(tol=0.0),
        dict(precond=mr.Diagonal(-b.real.abs())),
    ):
        with pytest.raises(ValueError):
            _shifted.solve(a, b, **(dict(method="auto", lam=0.5) | setting))
    for rhs in (b.real, b[None], b.clone().requires_grad_(), b * 0):
        with pytest.raises(ValueError):
            _shifted.solve(a, rhs, method="auto", lam=0.5)
    with pytest.raises(ValueError, match="fixed"):
        _shifted.solve(
            mr.Diagonal(b.clone().requires_grad_()), b, method="auto", lam=0.5
        )
    with pytest.raises(ValueError, match="NUFFT"):
        _shifted.solve(
            mr.NUFFT(spokes(64, 24), (64, 64), toeplitz=True),
            disc(64),
            method="auto",
            lam=1.0,
        )


def test_pinned_cg_is_used_even_when_a_direct_solution_exists():
    a, b = pointwise()
    out = _shifted.solve(a, b, method="cg", lam=0.5)
    assert out.method == "cg" and out.preconditioner == "none"
    torch.testing.assert_close(out.x, b / (a.weights.square() + 0.5))


def test_false_success_checked_through_original_operator(monkeypatch):
    a, b = pointwise()
    monkeypatch.setattr(_shifted._diagonal, "shifted", lambda *args, **kwargs: 0 * b)
    with pytest.raises(FloatingPointError, match="diagonal .*original residual"):
        _shifted.solve(a, b, method="auto", lam=0.5)


@pytest.mark.parametrize(
    "method, transform",
    [(m, t) for m in ("auto", "direct", "cg") for t in (False, True)]
    + [("diagonal", False)],
)
def test_retained_coil_energy_after_write(method, transform):
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    energy = mr.Coils(w, (2,)).N
    a = energy @ mr.FFT((2,), (0,), centred=False) if transform else energy
    b = torch.tensor([1 + 2j, -2 + 1j])
    for scale in (2.0, 0.5):
        w.mul_(scale)
        if method == "diagonal":
            x = _shifted._diagonal.shifted(a, b, lam=0.25)
        else:
            x = _shifted.solve(a, b, lam=0.25, method=method).x
        rhs = torch.fft.fft(b, norm="ortho") if transform else b
        ref = rhs / (w.square().sum(0).square() + 0.25)
        if transform:
            ref = torch.fft.ifft(ref, norm="ortho")
        torch.testing.assert_close(x, ref, rtol=2e-5, atol=1e-7)


def test_retained_noncontiguous_mix_after_write():
    w = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 1.0]]).T
    a = mr.Mix(w, (2,))
    b = torch.tensor([1 + 2j, -2 + 1j])
    w.mul_(2)
    x = _shifted._mix_solve.shifted(a, b, lam=0.25)
    ref = torch.linalg.solve((w.T @ w + 0.25 * torch.eye(2)).cdouble(), b.cdouble())
    torch.testing.assert_close(x.cdouble(), ref, rtol=2e-5, atol=1e-7)
