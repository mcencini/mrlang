"""Independent checks for stationary sensitivities of compiled signal fits."""

import mrlang as mr
import pytest
import torch
from mrlang import _formula


@pytest.fixture(autouse=True)
def native():
    if _formula.formula_library("cpu") is None:
        pytest.skip("needs native CPU formula programs")


def _model(p):
    t = torch.tensor([0.25, 0.6, 1.5], dtype=p.dtype)
    a, r = p[..., :1], p[..., 1:]
    return torch.complex(a, a * r * t) * torch.exp(-r * t)


def _refit(x, y, x0, lam, encode=None):
    # Dense double-precision Newton on all unknowns, with derivatives
    # only from PyTorch reverse mode on the user equation.
    def objective(p):
        prediction = _model(p).movedim(-1, 0)
        if encode is not None:
            prediction = encode(prediction)
        return (prediction - y).abs().square().sum() + lam * (p - x0).square().sum()

    p = x.double().requires_grad_()
    for _ in range(5):
        (g,) = torch.autograd.grad(objective(p), p)
        if g.norm() < 1e-11:
            return p.detach()
        h = torch.autograd.functional.hessian(objective, p).reshape(p.numel(), -1)
        p = p - torch.linalg.solve(h, g.flatten()).view_as(p)
    pytest.fail("reference refit did not converge")


def test_against_refits(monkeypatch):
    x0 = torch.tensor([[0.7, 0.8], [0.6, 0.5], [1.1, 0.4]])
    gen = torch.Generator().manual_seed(294)
    dy = torch.randn(3, 3, generator=gen, dtype=torch.complex64).conj()
    dx0 = torch.randn(3, 2, generator=gen)
    lam, dlam = 2.0, -0.5
    m = mr.SignalModel(_model)
    y = m(x0) + 0.2 * dy
    x = mr.gauss_newton(m, y, x0, lam=lam, damping=0, iters=10, cg_iters=10)
    assert (m(x) - y).norm() > 0.1

    def no_matrix(*args):
        pytest.fail("unexpected dense Jacobian")

    monkeypatch.setattr(_formula.Formula, "matrix", no_matrix)
    result = m.stationary_jvp(y, x0, dy, solution=x, lam=lam, dx0=dx0, dlam=dlam)

    def refit(s):
        return _refit(
            x,
            y.cdouble() + s * dy.cdouble(),
            x0.double() + s * dx0.double(),
            lam + s * dlam,
        )

    h = 1e-4
    expected = (refit(h) - refit(-h)) / (2 * h)
    torch.testing.assert_close(result.double(), expected, rtol=5e-5, atol=4e-6)
    w = torch.randn(x.shape, generator=gen)
    gy, gp, gl = m.stationary_vjp(y, x0, w, solution=x, lam=lam)
    assert isinstance(gl, float)
    data = (gy.conj() * dy).real.sum()
    prior = (gp * dx0).sum()
    torch.testing.assert_close(
        (result * w).sum(), data + prior + gl * dlam, rtol=5e-5, atol=4e-6
    )

    # Refit along each input direction separately so signs or omitted
    # terms in the pullback cannot cancel in a joint perturbation.
    def loss(a=0.0, b=0.0, c=0.0):
        p = _refit(
            x, y.cdouble() + a * dy.cdouble(), x0.double() + b * dx0.double(), lam + c
        )
        return float((p * w.double()).sum())

    assert float(data) == pytest.approx(
        (loss(a=h) - loss(a=-h)) / (2 * h), rel=5e-5, abs=4e-6
    )
    assert float(prior) == pytest.approx(
        (loss(b=h) - loss(b=-h)) / (2 * h), rel=5e-5, abs=4e-6
    )
    assert gl == pytest.approx((loss(c=h) - loss(c=-h)) / (2 * h), rel=5e-5, abs=4e-6)
    with pytest.raises(RuntimeError, match="residual check"):
        m.stationary_vjp(y, x0, w, solution=x, lam=lam, iters=1)
    with pytest.raises(RuntimeError, match="residual check"):
        m.stationary_jvp(y, x0, dy, solution=x, lam=lam, iters=1)


def test_quadratic_and_guards():
    # r = x² - y = -0.1. Pick prior to make 2*x*r + lam*(x-prior) zero.
    x = torch.tensor([[0.2], [0.4], [0.6]])
    y = x.square().mT.cfloat() + 0.1
    prior = x - 0.1 * x
    dy = torch.tensor([[0.0, 1e-7, 1e3]], dtype=torch.complex64)
    m = mr.SignalModel(lambda p: p.square())
    result = m.stationary_jvp(y, prior, dy, solution=x, lam=2.0)
    expected = 2 * x * dy.mT.real / (4 * x.square() + 2 - 0.2)
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=0)
    gauss_newton = 2 * x * dy.mT.real / (4 * x.square() + 2)
    assert (result - gauss_newton).norm() > 0.05 * result.norm()
    assert not m.stationary_jvp(y, prior, dy * 0, solution=x, lam=2.0).any()

    gy, gp, gl = m.stationary_vjp(y, prior, x * 0, solution=x, lam=2.0)
    assert not gy.any() and not gp.any() and gl == 0.0
    with pytest.raises(ValueError, match="shape"):
        m.stationary_vjp(y, prior, x[:1], solution=x, lam=2.0)
    with pytest.raises(RuntimeError, match="stationarity"):
        m.stationary_vjp(y, x, x, solution=x, lam=2.0)
    with pytest.raises(ValueError, match="iters"):
        m.stationary_vjp(y, prior, x, solution=x, lam=2.0, iters=True)
    with pytest.raises(ValueError, match="positive lam"):
        m.stationary_vjp(y, prior, x, solution=x, lam=True)
    with pytest.raises(ValueError, match="finite real"):
        m.stationary_jvp(y, prior, dy, solution=x, lam=2.0, dlam=False)

    with pytest.raises(RuntimeError, match="stationarity"):
        m.stationary_jvp(y, x, dy, solution=x, lam=2.0)
    with pytest.raises(RuntimeError, match="diagonal dominance"):
        # Stationary local maximum at zero. Even the zero RHS must fail.
        m.stationary_jvp(y + 2, x * 0, dy * 0, solution=x * 0, lam=2.0)
    with pytest.raises(ValueError, match="shape"):
        m.stationary_jvp(y, prior, dy[..., :1], solution=x, lam=2.0)
    with pytest.raises(ValueError, match="positive lam"):
        m.stationary_jvp(y, prior, dy, solution=x, lam=0.0)
    with pytest.raises(ValueError, match="finite detached"):
        m.stationary_jvp(y * torch.nan, prior, dy, solution=x, lam=2.0)
    with pytest.raises(ValueError, match="finite detached"):
        m.stationary_jvp(y, prior.requires_grad_(), dy, solution=x, lam=2.0)


def test_encoded_against_refits(monkeypatch):
    # Three contrasts share the coils. Uneven sampling couples the voxels.
    gen = torch.Generator().manual_seed(875)
    x0 = 0.4 + 0.5 * torch.rand(3, 3, 2, generator=gen)
    maps = torch.randn(2, 3, 3, dtype=torch.complex64, generator=gen)
    mask = torch.tensor([[1.0, 0.0, 0.6], [0.4, 1.0, 0.0], [0.0, 1.0, 0.75]])
    encoding = mr.Sense(maps, image_shape=(3, 3, 3), mask=mask)
    axis = torch.arange(-1, 2, dtype=torch.double)
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / 3)
    dft = torch.kron(f, f) / 3

    def encode(images):
        coils = images[None] * maps.cdouble()[:, None]
        return (coils.flatten(-2) @ dft.T).view_as(coils) * mask

    m = mr.SignalModel(_model)
    dy = torch.randn(encoding.oshape, generator=gen, dtype=torch.complex64).conj()
    y = encode(_model(x0.double()).movedim(-1, 0)).cfloat() + 0.1 * dy
    lam = 2.0
    x = mr.gauss_newton(m, encoding, y, x0, lam=lam, damping=0, iters=12, cg_iters=20)
    assert (encoding(m(x)) - y).norm() > 0.1
    dx0 = torch.randn(x.shape, generator=gen)
    w = torch.randn(x.shape, generator=gen)
    dlam = -0.5

    def no_matrix(*args):
        pytest.fail("unexpected dense Jacobian")

    monkeypatch.setattr(_formula.Formula, "matrix", no_matrix)
    options = dict(encoding=encoding, solution=x, lam=lam)
    dx = m.stationary_jvp(y, x0, dy, dx0=dx0, dlam=dlam, **options)
    gy, gp, gl = m.stationary_vjp(y, x0, w, **options)

    def refit(a, b, c):
        return _refit(
            x,
            y.cdouble() + a * dy.cdouble(),
            x0.double() + b * dx0.double(),
            lam + c,
            encode,
        )

    h = 1e-4
    expected = (refit(h, h, h * dlam) - refit(-h, -h, -h * dlam)) / (2 * h)
    torch.testing.assert_close(dx.double(), expected, rtol=5e-5, atol=4e-6)
    data = (gy.conj() * dy).real.sum()
    prior = (gp * dx0).sum()
    torch.testing.assert_close(
        (dx * w).sum(), data + prior + gl * dlam, rtol=5e-5, atol=4e-6
    )
    for (a, b, c), actual in zip(
        [(h, 0, 0), (0, h, 0), (0, 0, h)], [data, prior, gl], strict=True
    ):
        expected = ((refit(a, b, c) - refit(-a, -b, -c)) * w.double()).sum() / (2 * h)
        assert float(actual) == pytest.approx(float(expected), rel=5e-5, abs=4e-6)
    with pytest.raises(RuntimeError, match="residual check"):
        m.stationary_jvp(y, x0, dy, iters=1, **options)
    with pytest.raises(RuntimeError, match="stationarity"):
        m.stationary_vjp(y, x, w, **options)
    with pytest.raises(ValueError, match="shape"):
        m.stationary_jvp(y[:1], x0, dy, **options)
    with pytest.raises(ValueError, match="encoding input"):
        m.stationary_jvp(y, x0, dy, solution=x, lam=lam, encoding=mr.Sense(maps))
    trainable = mr.Sense(maps.clone().requires_grad_(), image_shape=encoding.ishape)
    with pytest.raises(ValueError, match="fixed encoding"):
        m.stationary_jvp(y, x0, dy, solution=x, lam=lam, encoding=trainable)


def test_encoded_curvature_guard():
    # At x=1 with F(x)=x² and r=-2, the full Hessian is 4-4+3=3.
    # An explicit encoding uses the conservative lower bound -4+3=-1.
    m = mr.SignalModel(lambda p: p.square())
    x = torch.ones(3, 1)
    prior = -x / 3
    y = torch.full((1, 3), 3.0, dtype=torch.complex64)
    dy = torch.zeros_like(y)
    assert not m.stationary_jvp(y, prior, dy, solution=x, lam=3.0).any()
    with pytest.raises(RuntimeError, match="diagonal dominance"):
        m.stationary_jvp(
            y, prior, dy, solution=x, lam=3.0, encoding=mr.Identity(y.shape)
        )
    with pytest.raises(TypeError, match="LinearOperator"):
        m.stationary_jvp(y, prior, dy, solution=x, lam=3.0, encoding=lambda z: z)
