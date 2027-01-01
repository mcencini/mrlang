"""Independent checks for stationary sensitivities of compiled signal fits."""

import pytest
import torch

import mrlang as mr
from mrlang import _formula


@pytest.fixture(autouse=True)
def native():
    if _formula.formula_library("cpu") is None:
        pytest.skip("needs native CPU formula programs")


def _model(p):
    t = torch.tensor([0.25, 0.6, 1.5], dtype=p.dtype, device=p.device)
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


def _mixed_difference(refit, h):
    return (refit(h, h) - refit(h, -h) - refit(-h, h) + refit(-h, -h)) / (4 * h**2)


def test_stationary_mixed(monkeypatch, derivative_device):
    x0 = torch.tensor([[0.7, 0.8], [0.6, 0.5], [1.1, 0.4]])
    gen = torch.Generator().manual_seed(908)
    dy = torch.randn(3, 3, generator=gen, dtype=torch.complex64)
    dx0 = torch.randn(3, 2, generator=gen)
    m = mr.SignalModel(_model)
    y = m(x0) + 0.3 * dy
    x = _refit(x0, y.cdouble(), x0.double(), 2.0)
    originals = y, x0, dy, dx0
    y, x0, dy, dx0 = (t.to(derivative_device) for t in originals)
    opts = dict(solution=x.float().to(derivative_device), lam=2.0)
    a = dict(dy=dy, dlam=0.3)
    b = dict(dx0=dx0)

    def no_matrix(*args):
        pytest.fail("unexpected dense Jacobian")

    monkeypatch.setattr(_formula.Formula, "matrix", no_matrix)
    result = m.stationary_mixed(y, x0, a, b, **opts)

    def refit(s, t):
        y, x0, dy, dx0 = originals
        return _refit(
            x,
            y.cdouble() + s * dy.cdouble(),
            x0.double() + t * dx0.double(),
            2.0 + 0.3 * s,
        )

    torch.testing.assert_close(
        result.cpu().double(), _mixed_difference(refit, 2e-4), rtol=6e-5, atol=5e-6
    )
    assert not m.stationary_mixed(y, x0, a, {}, **opts).any()
    with pytest.raises(ValueError, match="shape"):
        m.stationary_mixed(y, x0, a, dict(dy=dy[0]), **opts)
    with pytest.raises(ValueError, match="detached"):
        m.stationary_mixed(y, x0, b, dict(dx0=dx0.clone().requires_grad_()), **opts)
    with pytest.raises(ValueError, match="finite"):
        m.stationary_mixed(y, x0, a, dict(dlam=float("nan")), **opts)
    with pytest.raises(RuntimeError, match="stationarity"):
        m.stationary_mixed(y, x0 + 0.2, a, b, **opts)
    with pytest.raises(RuntimeError, match="residual check"):
        m.stationary_mixed(y, x0, a, b, iters=1, **opts)


def test_linear_mixed_penalty():
    x = torch.tensor([[0.7], [0.2]])
    y = (2 * x.T).cfloat()
    dy = torch.ones_like(y)
    m = mr.SignalModel(lambda p: 2 * p)
    response = m.stationary_mixed(
        y, x, dict(dy=dy), dict(dlam=1.0), solution=x, lam=3.0
    )
    torch.testing.assert_close(response, -2 * dy.T.real / 7**2)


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


@pytest.mark.parametrize("masked", [False, True])
def test_map_response(masked):
    # A nonzero residual exercises both occurrences of the maps. A contrast-specific
    # mask checks the order of sampling and reduction.
    gen = torch.Generator().manual_seed(883)

    def z(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.complex64)

    x0 = 0.4 + 0.5 * torch.rand(3, 3, 2, generator=gen)
    maps = z(2, 3, 3).requires_grad_()
    mask = torch.rand(3, 3, 3, generator=gen) if masked else None
    if masked:
        mask[:, 0, 1] = 0
    encoding = mr.Sense(maps, image_shape=(3, 3, 3), mask=mask)
    axis = torch.arange(-1, 2, dtype=torch.double)
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / 3)
    dft = torch.kron(f, f) / 3

    def encode(images, weights):
        coils = images[None] * weights[:, None]
        out = (coils.flatten(-2) @ dft.T).view_as(coils)
        return out * mask if masked else out

    m = mr.SignalModel(_model)
    signal = _model(x0.double()).movedim(-1, 0)
    weights = maps.detach().cdouble()
    y = encode(signal, weights).cfloat() + 0.2 * z(*encoding.oshape)
    lam = 4.0
    fit = _refit(x0, y.cdouble(), x0.double(), lam, lambda a: encode(a, weights))
    opts = dict(encoding=encoding, solution=fit.float(), lam=lam)
    dmaps = z(*maps.shape).conj()
    w = torch.randn(x0.shape, generator=gen)
    gy, _, _, gm = m.stationary_vjp(y, x0, w, map_cotangent=True, **opts)
    assert gm.shape == maps.shape and not gm.requires_grad
    assert maps.grad is None
    for dy in (torch.zeros_like(y), z(*y.shape)):
        dx = m.stationary_jvp(y, x0, dy, dmaps=dmaps, **opts)

        def refit(s, dy=dy):
            return _refit(
                fit,
                y.cdouble() + s * dy.cdouble(),
                x0.double(),
                lam,
                lambda a: encode(a, weights + s * dmaps.cdouble()),
            )

        h = 1e-4
        expected = (refit(h) - refit(-h)) / (2 * h)
        torch.testing.assert_close(dx.double(), expected, rtol=5e-5, atol=4e-6)
        pair = (gy.conj() * dy).real.sum() + (gm.conj() * dmaps).real.sum()
        torch.testing.assert_close(
            pair.double(), (expected * w).sum(), rtol=5e-5, atol=5e-6
        )

    # Check every map cotangent against the double-precision mixed
    # derivative of the independently written objective.
    def objective(x, maps):
        error = encode(_model(x).movedim(-1, 0), maps) - y
        return error.abs().square().sum() + lam * (x - x0).square().sum()

    hessian = torch.autograd.functional.hessian(lambda x: objective(x, weights), fit)
    v = torch.linalg.solve(hessian.reshape(fit.numel(), -1), w.double().flatten())
    point = fit.requires_grad_()
    weights.requires_grad_()
    (g,) = torch.autograd.grad(objective(point, weights), point, create_graph=True)
    (want,) = torch.autograd.grad(-g.flatten().dot(v), weights)
    torch.testing.assert_close(gm.cdouble(), want, rtol=5e-5, atol=4e-6)


def test_map_response_guards_and_refresh():
    m = mr.SignalModel(_model)
    x = torch.full((3, 3, 2), 0.4)
    signal = m(x)
    maps = torch.ones((2, 3, 3), dtype=torch.complex64)
    encoding = mr.Sense(maps, image_shape=signal.shape)
    opts = dict(solution=x, lam=3.0)
    y = encoding(signal)
    dy = torch.zeros_like(y)
    dm = torch.full_like(maps, 0.1j)

    def jvp(delta, op=encoding):
        return m.stationary_jvp(y, x, dy, encoding=op, dmaps=delta, **opts)

    assert torch.isfinite(jvp(dm)).all()
    with pytest.raises(ValueError, match="shape"):
        jvp(dm[:, None])
    with pytest.raises(ValueError, match="finite detached"):
        jvp(dm * torch.nan)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(dm.clone().requires_grad_())
    with pytest.raises(TypeError, match="complex64"):
        jvp(dm.real)
    with pytest.raises(TypeError, match="tensor"):
        jvp(True)
    with pytest.raises(TypeError, match="map_cotangent"):
        m.stationary_vjp(y, x, x, encoding=encoding, map_cotangent=1, **opts)
    with pytest.raises(ValueError, match="Cartesian SENSE"):
        jvp(dm, None)
    with pytest.raises(ValueError, match="Cartesian SENSE"):
        jvp(dm, mr.Identity(signal.shape))
    with pytest.raises(ValueError, match="full-precision"):
        jvp(dm, mr.Sense(maps, image_shape=signal.shape, storage=torch.bfloat16))
    with pytest.raises(ValueError, match="fixed sampling"):
        jvp(
            dm,
            mr.Sense(
                maps,
                image_shape=signal.shape,
                mask=torch.ones(3, 3, requires_grad=True),
            ),
        )
    # Mutating the maps while retaining the encoding invalidates this fit.
    maps.mul_(1.5)
    with pytest.raises(RuntimeError, match="stationarity"):
        jvp(dm)


def test_map_response_volume():
    # Unitary transform and zero data residual leave a scalar solve per voxel.
    gen = torch.Generator().manual_seed(887)
    maps = torch.randn(2, 2, 2, 3, generator=gen, dtype=torch.complex64)
    dmaps = torch.randn(maps.shape, generator=gen, dtype=maps.dtype)
    x = torch.rand(2, 2, 3, 1, generator=gen)
    m = mr.SignalModel(lambda p: p.square())
    signal = m(x)
    encoding = mr.Sense(maps, image_shape=signal.shape)
    data = encoding(signal)
    opts = dict(encoding=encoding, solution=x, lam=3.0)
    dx = m.stationary_jvp(data, x, torch.zeros_like(data), dmaps=dmaps, **opts)
    _, _, _, gm = m.stationary_vjp(
        data, x, torch.ones_like(x), map_cotangent=True, **opts
    )
    p = x[..., 0]
    scale = -2 * p**3 / (4 * p**2 * maps.abs().square().sum(0) + 3)
    torch.testing.assert_close(gm, scale * maps, rtol=5e-5, atol=4e-6)
    expected = scale * (maps.conj() * dmaps).real.sum(0)
    torch.testing.assert_close(dx[..., 0], expected, rtol=5e-5, atol=4e-6)


@pytest.mark.parametrize("shape", [(3, 3), (1, 3, 3), (3, 1, 3), (2, 3, 3, 3)])
def test_sampling_response(shape):
    gen = torch.Generator().manual_seed(888)
    x0 = 0.4 + 0.5 * torch.rand(3, 3, 2, generator=gen)
    maps = torch.randn(2, 3, 3, dtype=torch.complex64, generator=gen)
    mask = torch.rand(shape, generator=gen)
    mask[..., 0] = 0
    dmask = torch.randn(shape, generator=gen)
    dmaps = torch.randn(maps.shape, dtype=maps.dtype, generator=gen)
    axis = torch.arange(-1, 2, dtype=torch.double)
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / 3)
    dft = torch.kron(f, f) / 3

    def encode(images, coils, pattern):
        z = images[None] * coils[:, None]
        return (z.flatten(-2) @ dft.T).view_as(z) * pattern

    weights, pattern = maps.cdouble(), mask.double()
    signal = _model(x0.double()).movedim(-1, 0)
    sampled = encode(signal, weights, pattern)
    y = sampled.cfloat() + 0.2 * torch.randn(
        sampled.shape, dtype=torch.complex64, generator=gen
    )
    lam = 4.0
    fit = _refit(
        x0, y.cdouble(), x0.double(), lam, lambda a: encode(a, weights, pattern)
    )
    m = mr.SignalModel(_model)
    w = torch.randn(x0.shape, generator=gen)
    opts = dict(solution=fit.float(), lam=lam)
    fixed = mr.Sense(maps, image_shape=signal.shape, mask=mask)
    _, _, _, gmask = m.stationary_vjp(
        y, x0, w, encoding=fixed, mask_cotangent=True, **opts
    )
    encoding = mr.Sense(
        maps.requires_grad_(), image_shape=signal.shape, mask=mask.requires_grad_()
    )
    _, _, _, gm, gw = m.stationary_vjp(
        y, x0, w, encoding=encoding, map_cotangent=True, mask_cotangent=True, **opts
    )
    assert gw.shape == shape and gw.dtype == torch.float32 and not gw.requires_grad
    assert maps.grad is None and mask.grad is None
    torch.testing.assert_close(gmask, gw)
    for change in (None, dmaps):
        dx = m.stationary_jvp(
            y,
            x0,
            torch.zeros_like(y),
            encoding=encoding,
            dmaps=change,
            dmask=dmask,
            **opts,
        )

        def refit(s, change=change):
            coils = weights if change is None else weights + s * change.cdouble()
            return _refit(
                fit,
                y.cdouble(),
                x0.double(),
                lam,
                lambda a: encode(a, coils, pattern + s * dmask.double()),
            )

        h = 1e-4
        expected = (refit(h) - refit(-h)) / (2 * h)
        torch.testing.assert_close(dx.double(), expected, rtol=5e-5, atol=4e-6)
        pair = (gw * dmask).sum()
        if change is not None:
            pair += (gm.conj() * change).real.sum()
        torch.testing.assert_close(
            pair.double(), (expected * w).sum(), rtol=5e-5, atol=5e-6
        )

    # Every sample, including zero-weight sites with nonzero residual.
    def objective(x, pattern):
        error = encode(_model(x).movedim(-1, 0), weights, pattern) - y
        return error.abs().square().sum() + lam * (x - x0).square().sum()

    hessian = torch.autograd.functional.hessian(lambda x: objective(x, pattern), fit)
    v = torch.linalg.solve(hessian.reshape(fit.numel(), -1), w.double().flatten())
    point = fit.requires_grad_()
    pattern.requires_grad_()
    (g,) = torch.autograd.grad(objective(point, pattern), point, create_graph=True)
    (want,) = torch.autograd.grad(-g.flatten().dot(v), pattern)
    assert want[..., 0].norm() > 1e-4
    torch.testing.assert_close(gw.double(), want, rtol=5e-5, atol=4e-6)


def test_sampling_guards_and_refresh():
    m = mr.SignalModel(_model)
    x = torch.full((3, 3, 2), 0.4)
    signal = m(x)
    maps = torch.ones((2, 3, 3), dtype=torch.complex64)
    mask = torch.ones((3, 1, 3), requires_grad=True)
    op = mr.Sense(maps, image_shape=signal.shape, mask=mask)
    y = op(signal).detach()
    dm = torch.ones_like(mask)
    opts = dict(solution=x, lam=3.0)

    def jvp(delta, encoding=op):
        return m.stationary_jvp(
            y, x, torch.zeros_like(y), encoding=encoding, dmask=delta, **opts
        )

    assert torch.isfinite(jvp(dm)).all()
    with pytest.raises(ValueError, match="shape"):
        jvp(dm.expand(3, 3, 3))
    with pytest.raises(ValueError, match="finite detached"):
        jvp(dm * torch.nan)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(mask)
    with pytest.raises(TypeError, match="float32"):
        jvp(dm.cfloat())
    with pytest.raises(TypeError, match="tensor"):
        jvp(True)
    with pytest.raises(TypeError, match="mask_cotangent"):
        m.stationary_vjp(y, x, x, encoding=op, mask_cotangent=1, **opts)
    with pytest.raises(ValueError, match="explicit mask"):
        jvp(dm, mr.Sense(maps, image_shape=signal.shape))
    with pytest.raises(ValueError, match="real sampling"):
        jvp(dm, mr.Sense(maps, image_shape=signal.shape, mask=dm.bfloat16()))
    with torch.no_grad():
        mask.mul_(1.5)
    with pytest.raises(RuntimeError, match="stationarity"):
        jvp(dm)


def test_sampling_volume():
    # A single scalar multiplier on a unitary FFT leaves independent
    # per-voxel solves, but one weight cotangent for the whole volume.
    gen = torch.Generator().manual_seed(889)
    maps = torch.randn(2, 2, 2, 3, generator=gen, dtype=torch.complex64)
    x = torch.rand(2, 2, 3, 1, generator=gen)
    mask = torch.tensor([0.75])
    m = mr.SignalModel(lambda p: p.square())
    signal = m(x)
    encoding = mr.Sense(maps, image_shape=signal.shape, mask=mask)
    y = encoding(signal)
    opts = dict(encoding=encoding, solution=x, lam=3.0)
    dx = m.stationary_jvp(
        y, x, torch.zeros_like(y), dmask=torch.ones_like(mask), **opts
    )
    _, _, _, gw = m.stationary_vjp(
        y, x, torch.ones_like(x), mask_cotangent=True, **opts
    )
    power = maps.abs().square().sum(0)[..., None]
    expected = -2 * x**3 * mask * power / (4 * x.square() * mask.square() * power + 3)
    torch.testing.assert_close(dx, expected, rtol=5e-5, atol=4e-6)
    torch.testing.assert_close(gw, expected.sum().view_as(mask), rtol=5e-5, atol=4e-6)


@pytest.mark.parametrize(
    "dtype,masked", [(torch.float32, False), (torch.complex64, True)]
)
def test_basis_response(dtype, masked):
    gen = torch.Generator().manual_seed(893)
    x0 = 0.4 + 0.5 * torch.rand(3, 3, 2, generator=gen)
    maps = torch.randn(2, 3, 3, dtype=torch.complex64, generator=gen)
    mask = torch.rand(4, 1, 3, generator=gen) if masked else None
    basis = 0.4 * torch.randn(3, 4, dtype=dtype, generator=gen)
    basis[:, -1] = 0
    db = torch.randn(3, 4, dtype=dtype, generator=gen)
    dm = torch.randn(maps.shape, dtype=maps.dtype, generator=gen)
    dp = torch.randn(mask.shape, generator=gen) if masked else None
    axis = torch.arange(-1, 2, dtype=torch.double)
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / 3)
    dft = torch.kron(f, f) / 3
    weights = maps.cdouble()
    pattern = mask.double() if masked else 1.0
    b = basis.cdouble() if basis.is_complex() else basis.double()

    def encode(images, matrix, coils=weights, sampling=pattern):
        z = images[None] * coils[:, None]
        freq = (z.flatten(-2) @ dft.T).view_as(z)
        return torch.einsum("ckij,kf->cfij", freq, matrix.cdouble()) * sampling

    signal = _model(x0.double()).movedim(-1, 0)
    sampled = encode(signal, b)
    y = sampled.cfloat() + 0.2 * torch.randn(
        sampled.shape, dtype=torch.complex64, generator=gen
    )
    lam = 5.0
    fit = _refit(x0, y.cdouble(), x0.double(), lam, lambda a: encode(a, b))
    m = mr.SignalModel(_model)
    w = torch.randn(x0.shape, generator=gen)
    opts = dict(solution=fit.float(), lam=lam)
    fixed = mr.Sense(maps, basis=basis, mask=mask)
    _, _, _, gb = m.stationary_vjp(
        y, x0, w, encoding=fixed, basis_cotangent=True, **opts
    )
    assert gb.shape == basis.shape and gb.dtype == dtype
    if masked:
        mask.requires_grad_()
    encoding = mr.Sense(maps.requires_grad_(), basis=basis.requires_grad_(), mask=mask)
    _, _, _, gm, *sampling, grad = m.stationary_vjp(
        y,
        x0,
        w,
        encoding=encoding,
        map_cotangent=True,
        mask_cotangent=masked,
        basis_cotangent=True,
        **opts,
    )
    torch.testing.assert_close(gb, grad)
    assert not grad.requires_grad and basis.grad is None
    for joint in (False, True):
        dx = m.stationary_jvp(
            y,
            x0,
            torch.zeros_like(y),
            encoding=encoding if joint else fixed,
            dmaps=dm if joint else None,
            dmask=dp if joint else None,
            dbasis=db,
            **opts,
        )

        def refit(s, joint=joint):
            coils = weights + s * dm.cdouble() if joint else weights
            p = pattern + s * dp.double() if joint and masked else pattern
            matrix = b + s * db.to(b.dtype)
            return _refit(
                fit,
                y.cdouble(),
                x0.double(),
                lam,
                lambda a: encode(a, matrix, coils, p),
            )

        h = 1e-4
        expected = (refit(h) - refit(-h)) / (2 * h)
        torch.testing.assert_close(dx.double(), expected, rtol=5e-5, atol=4e-6)
        pair = (grad.conj() * db).real.sum()
        if joint:
            pair += (gm.conj() * dm).real.sum()
            if masked:
                pair += (sampling[0] * dp).sum()
        torch.testing.assert_close(
            pair.double(), (expected * w).sum(), rtol=5e-5, atol=5e-6
        )

    mixed = m.stationary_mixed(
        y, x0, dict(dbasis=db), dict(dmaps=dm, dmask=dp), encoding=encoding, **opts
    )

    def both(s, t):
        p = pattern + t * dp.double() if masked else pattern
        matrix = b + s * db.to(b.dtype)
        coils = weights + t * dm.cdouble()
        return _refit(
            fit, y.cdouble(), x0.double(), lam, lambda a: encode(a, matrix, coils, p)
        )

    torch.testing.assert_close(
        mixed.double(), _mixed_difference(both, 2e-4), rtol=8e-5, atol=6e-6
    )

    def objective(x, matrix):
        error = encode(_model(x).movedim(-1, 0), matrix) - y
        return error.abs().square().sum() + lam * (x - x0).square().sum()

    hessian = torch.autograd.functional.hessian(lambda x: objective(x, b), fit)
    v = torch.linalg.solve(hessian.reshape(fit.numel(), -1), w.double().flatten())
    point = fit.requires_grad_()
    b.requires_grad_()
    (g,) = torch.autograd.grad(objective(point, b), point, create_graph=True)
    (want,) = torch.autograd.grad(-g.flatten().dot(v), b)
    # Zero last frame leaves only the derivative of the adjoint acting on error.
    assert want[:, -1].norm() > 1e-4
    torch.testing.assert_close(gb.to(b.dtype), want, rtol=5e-5, atol=4e-6)


def test_basis_guards_and_refresh():
    m = mr.SignalModel(_model)
    x = torch.full((3, 3, 2), 0.4)
    signal = m(x)
    maps = torch.ones((2, 3, 3), dtype=torch.complex64)
    basis = torch.eye(3, 4, requires_grad=True)
    op = mr.Sense(maps, basis=basis)
    y = op(signal).detach()
    db = torch.ones_like(basis)
    opts = dict(solution=x, lam=3.0)

    def jvp(delta, encoding=op):
        return m.stationary_jvp(
            y, x, torch.zeros_like(y), encoding=encoding, dbasis=delta, **opts
        )

    assert torch.isfinite(jvp(db)).all()
    with pytest.raises(ValueError, match="shape"):
        jvp(db.T)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(db * torch.nan)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(basis)
    with pytest.raises(TypeError, match="float32"):
        jvp(db.cfloat())
    with pytest.raises(TypeError, match="tensor"):
        jvp(True)
    with pytest.raises(TypeError, match="basis_cotangent"):
        m.stationary_vjp(y, x, x, encoding=op, basis_cotangent=1, **opts)
    with pytest.raises(ValueError, match="explicit temporal basis"):
        jvp(db, mr.Sense(maps, image_shape=signal.shape))
    with pytest.raises(ValueError, match="full-precision temporal basis"):
        jvp(db, mr.Sense(maps, basis=db.bfloat16()))
    with pytest.raises(ValueError, match="trainable basis"):
        m.stationary_vjp(y, x, x, encoding=op, map_cotangent=True, **opts)
    with torch.no_grad():
        basis.mul_(1.5)
    with pytest.raises(RuntimeError, match="stationarity"):
        jvp(db)


@pytest.mark.parametrize(
    "shape,weight_shape,basis_shape,dtype",
    [
        ((3, 4), (4, 1), None, torch.complex64),
        ((2, 3, 2), (4, 1), (3, 4), torch.complex64),
        ((3, 4), (3,), (3, 4, 3), torch.float32),
        ((3, 4), (), (3, 4), torch.float32),
    ],
)
def test_trajectory_response(shape, weight_shape, basis_shape, dtype):
    gen = torch.Generator().manual_seed(898)
    x0 = 0.4 + 0.5 * torch.rand(*shape, 2, generator=gen)
    maps = torch.randn(2, *shape, dtype=torch.complex64, generator=gen)
    traj = torch.rand(4, 3, len(shape), generator=gen) * 1.6 - 0.8
    weights = torch.randn(weight_shape, dtype=dtype, generator=gen) * 0.7
    if weight_shape:
        weights[0] = 0
    basis = None
    if basis_shape:
        basis = torch.randn(basis_shape, dtype=dtype, generator=gen)
        basis[:, -1] = 0

    def double(x):
        return x.cdouble() if x.is_complex() else x.double()

    domains = [
        (maps, "dmaps", "map_cotangent"),
        (weights, "dweights", "weight_cotangent"),
    ]
    if basis is not None:
        domains.append((basis, "dbasis", "basis_cotangent"))
    domains.append((traj, "dtraj", "traj_cotangent"))
    values, names, flags = zip(*domains, strict=True)
    params = [double(v) for v in values]
    changes = [torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in values]
    axes = [(torch.arange(n, dtype=torch.double) - n // 2) / n for n in shape]
    grid = torch.cartesian_prod(*axes).flip(-1)

    def encode(images, args):
        # Independent direct sum in grid units. kx is the last spatial axis.
        sens, scale, *rows, points = args
        phase = torch.exp(-2j * torch.pi * (points @ grid.T))
        z = (sens[:, None] * images[None]).flatten(2)
        samples = torch.einsum("ckn,ftn->ckft", z, phase) / len(grid) ** 0.5
        if rows:
            samples = (samples * rows[0].reshape(3, 4, -1)).sum(1)
        return samples * scale

    y0 = encode(_model(x0.double()).movedim(-1, 0), params)
    y = y0.cfloat() + 0.2 * torch.randn(y0.shape, dtype=torch.complex64, generator=gen)
    lam = 6.0
    fit = _refit(x0, y.cdouble(), x0.double(), lam, lambda a: encode(a, params))
    m = mr.SignalModel(_model)
    w = torch.randn(x0.shape, generator=gen)
    opts = dict(solution=fit.float(), lam=lam)
    args = dict(image_shape=(3, *shape), tolerance=1e-6, upsampling=2, toeplitz=True)
    fixed = mr.Sense(maps, traj=traj, weights=weights, basis=basis, **args)
    individual = [
        m.stationary_vjp(y, x0, w, encoding=fixed, **{flag: True}, **opts)[-1]
        for flag in flags
    ]
    trained = [v.detach().requires_grad_() for v in values]
    op = mr.Sense(
        trained[0],
        traj=trained[-1],
        weights=trained[1],
        basis=trained[2] if basis_shape else None,
        **args,
    )
    _, _, _, *grads = m.stationary_vjp(
        y, x0, w, encoding=op, **dict.fromkeys(flags, True), **opts
    )
    for v, grad, single in zip(trained, grads, individual, strict=True):
        assert grad.shape == v.shape and grad.dtype == v.dtype
        assert not grad.requires_grad and v.grad is None
        torch.testing.assert_close(grad, single)

    # Each isolated direction, as well as a joint acquisition perturbation.
    for index in [*range(len(params)), None]:
        active = [i for i in range(len(params)) if index is None or i == index]
        directions = {names[i]: changes[i] for i in active}
        dx = m.stationary_jvp(
            y,
            x0,
            torch.zeros_like(y),
            encoding=op if index is None else fixed,
            **directions,
            **opts,
        )

        def refit(s, active=active):
            varied = list(params)
            for i in active:
                varied[i] = params[i] + s * double(changes[i])
            return _refit(
                fit, y.cdouble(), x0.double(), lam, lambda a: encode(a, varied)
            )

        h = 1e-4
        expected = (refit(h) - refit(-h)) / (2 * h)
        torch.testing.assert_close(dx.double(), expected, rtol=1e-4, atol=5e-6)
        pair = sum((grads[i].conj() * changes[i]).real.sum() for i in active)
        torch.testing.assert_close(
            pair.double(), (expected * w).sum(), rtol=1e-4, atol=5e-6
        )

    # Two distinct acquisition directions exercise the mixed transform
    # (including the two ramps) as well as derivatives of both residuals.
    other = [torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in values]
    first = dict(zip(names, changes, strict=True))
    second = dict(zip(names, other, strict=True))
    dy = torch.randn(y.shape, generator=gen, dtype=y.dtype).conj()
    first.update(dy=dy, dlam=0.25)
    second.update(dx0=w, dlam=-0.5)
    mixed = m.stationary_mixed(y, x0, first, second, encoding=op, **opts)
    swapped = m.stationary_mixed(y, x0, second, first, encoding=fixed, **opts)
    assert not mixed.requires_grad and all(v.grad is None for v in trained)
    torch.testing.assert_close(mixed, swapped, rtol=2e-5, atol=3e-6)

    def both(s, t):
        varied = [
            p + s * double(u) + t * double(v)
            for p, u, v in zip(params, changes, other, strict=True)
        ]
        return _refit(
            fit,
            y.cdouble() + s * dy.cdouble(),
            x0.double() + t * w.double(),
            lam + 0.25 * s - 0.5 * t,
            lambda a: encode(a, varied),
        )

    for h in (5e-4, 2.5e-4):
        expected = _mixed_difference(both, h)
        torch.testing.assert_close(mixed.double(), expected, rtol=2e-4, atol=3e-5)

    def objective(x):
        error = encode(_model(x).movedim(-1, 0), params) - y
        return error.abs().square().sum() + lam * (x - x0).square().sum()

    hessian = torch.autograd.functional.hessian(objective, fit)
    v = torch.linalg.solve(hessian.reshape(fit.numel(), -1), w.double().flatten())
    point = fit.requires_grad_()
    for parameter in params:
        parameter.requires_grad_()
    (g,) = torch.autograd.grad(objective(point), point, create_graph=True)
    want = torch.autograd.grad(-g.flatten().dot(v), params)
    if weight_shape:
        assert want[1][0].norm() > 1e-5
    if basis_shape:
        assert want[2][:, -1].norm() > 1e-5
    for actual, expected in zip(grads, want, strict=True):
        torch.testing.assert_close(double(actual), expected, rtol=1e-4, atol=5e-6)


def test_trajectory_guards_and_refresh():
    gen = torch.Generator().manual_seed(899)
    m = mr.SignalModel(_model)
    x = torch.rand(3, 4, 2, generator=gen)
    signal = m(x)
    maps = torch.randn(2, 3, 4, dtype=torch.complex64, generator=gen)
    k = torch.rand(6, 2, generator=gen, requires_grad=True)
    args = dict(
        image_shape=signal.shape, traj=k, tolerance=1e-6, upsampling=2, toeplitz=False
    )
    op = mr.Sense(maps, **args)
    y = op(signal).detach()
    dk = torch.ones_like(k)
    opts = dict(solution=x, lam=8.0)

    def jvp(delta, encoding=op):
        return m.stationary_jvp(
            y, x, torch.zeros_like(y), encoding=encoding, dtraj=delta, **opts
        )

    assert torch.isfinite(jvp(dk)).all()
    with pytest.raises(ValueError, match="shape"):
        jvp(dk.T)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(dk * torch.nan)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(k)
    with pytest.raises(TypeError, match="float32"):
        jvp(dk.double())
    with pytest.raises(TypeError, match="tensor"):
        jvp(True)
    with pytest.raises(TypeError, match="traj_cotangent"):
        m.stationary_vjp(y, x, x, encoding=op, traj_cotangent=1, **opts)
    with pytest.raises(ValueError, match="non-Cartesian SENSE"):
        jvp(dk, mr.Sense(maps, image_shape=signal.shape))
    with pytest.raises(ValueError, match="fixed NUFFT"):
        jvp(dk, mr.Sense(maps, **args, weights=torch.ones(6, requires_grad=True)))
    with pytest.raises(ValueError, match="weight_cotangent"):
        m.stationary_vjp(y, x, x, encoding=op, mask_cotangent=True, **opts)
    with torch.no_grad():
        k.mul_(0.85)
    with pytest.raises(RuntimeError, match="stationarity"):
        jvp(dk)
    fresh = mr.Sense(maps, **dict(args, traj=k.detach()))
    y = fresh(signal)
    torch.testing.assert_close(jvp(dk), jvp(dk, fresh))


def test_nufft_weight_and_basis_guards_and_refresh():
    gen = torch.Generator().manual_seed(903)
    m = mr.SignalModel(_model)
    x = torch.rand(3, 4, 2, generator=gen)
    signal = m(x)
    maps = torch.randn(2, 3, 4, dtype=torch.complex64, generator=gen)
    k = torch.rand(4, 3, 2, generator=gen)
    args = dict(
        image_shape=signal.shape, traj=k, tolerance=1e-6, upsampling=2, toeplitz=False
    )
    weights = torch.rand(4, 1, generator=gen, requires_grad=True)
    basis = torch.randn(3, 4, dtype=torch.complex64, generator=gen, requires_grad=True)
    op = mr.Sense(maps, weights=weights, basis=basis, **args)
    y = op(signal).detach()
    dw, db = torch.ones_like(weights), torch.ones_like(basis)
    opts = dict(solution=x, lam=8.0)

    def jvp(w=dw, b=db, encoding=op):
        return m.stationary_jvp(
            y, x, torch.zeros_like(y), encoding=encoding, dweights=w, dbasis=b, **opts
        )

    assert torch.isfinite(jvp()).all()
    with pytest.raises(ValueError, match="shape"):
        jvp(dw.expand(4, 3))
    with pytest.raises(ValueError, match="shape"):
        jvp(b=db.T)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(w=weights)
    with pytest.raises(ValueError, match="finite detached"):
        jvp(b=db * torch.nan)
    with pytest.raises(TypeError, match="float32"):
        jvp(w=dw.cfloat())
    with pytest.raises(TypeError, match="complex64"):
        jvp(b=db.real)
    with pytest.raises(TypeError, match="tensor"):
        jvp(w=True)
    with pytest.raises(TypeError, match="weight_cotangent"):
        m.stationary_vjp(y, x, x, encoding=op, weight_cotangent=1, **opts)
    with pytest.raises(ValueError, match="explicit NUFFT sample weights"):
        jvp(encoding=mr.Sense(maps, basis=basis, **args))
    with pytest.raises(ValueError, match="explicit NUFFT basis"):
        jvp(encoding=mr.Sense(maps, weights=weights, **args))
    with pytest.raises(ValueError, match="full-precision NUFFT sample weights"):
        jvp(encoding=mr.Sense(maps, weights=dw.bfloat16(), basis=db, **args))
    with pytest.raises(ValueError, match="full-precision NUFFT basis"):
        jvp(encoding=mr.Sense(maps, weights=dw, basis=db.real.bfloat16(), **args))
    with pytest.raises(ValueError, match="non-Cartesian SENSE"):
        jvp(encoding=mr.Sense(maps, basis=db))
    for value in (weights, basis):
        with torch.no_grad():
            value.mul_(0.85)
        with pytest.raises(RuntimeError, match="stationarity"):
            jvp()
        fresh = mr.Sense(maps, weights=weights.detach(), basis=basis.detach(), **args)
        y = fresh(signal)
        torch.testing.assert_close(jvp(), jvp(encoding=fresh))
