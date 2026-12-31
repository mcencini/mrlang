"""Finite and converged mixed products for one trainable non-Cartesian fit."""

import mrlang as mr
import pytest
import torch
from mrlang import _formula
from test_stationary_signal import _mixed_difference, _model, _refit


def _two_updates(prior, data, encode, lam):
    # Independent reference: materialize the real Jacobian in float64,
    # then project onto span(b, A b) instead of running the CG recurrence.
    def prediction(x):
        return torch.view_as_real(encode(_model(x).movedim(-1, 0))).flatten()

    point = prior
    for _ in range(2):
        j = torch.autograd.functional.jacobian(prediction, point).flatten(1)
        error = torch.view_as_real(data).flatten() - prediction(point)
        b = j.T @ error - lam * (point - prior).flatten()
        normal = j.T @ j + lam * torch.eye(b.numel(), dtype=b.dtype)
        basis = torch.stack((b, normal @ b), 1)
        step = basis @ torch.linalg.solve(basis.T @ normal @ basis, basis.T @ b)
        assert (normal @ step - b).norm() > 1e-4 * b.norm()
        point = point + step.view_as(prior)
    return point


def test_nufft_mixed_targets():
    if _formula.formula_library("cpu") is None:
        pytest.skip("needs native CPU formula programs")
    shape = (3, 3)
    gen = torch.Generator().manual_seed(913)

    def noise(*size):
        return torch.randn(*size, dtype=torch.complex64, generator=gen)

    prior = 0.4 + 0.5 * torch.rand(*shape, 2, generator=gen)
    maps = noise(2, *shape)
    weights = noise(4, 1) * 0.6
    weights[0] = 0
    basis = noise(3, 4)
    trajectory = 1.6 * torch.rand(4, 3, 2, generator=gen) - 0.8
    dm, dw, db = noise(*maps.shape), noise(*weights.shape), noise(*basis.shape)
    dk = 0.3 * torch.randn(trajectory.shape, generator=gen)
    probe = torch.randn(prior.shape, generator=gen)
    lam = 6.0
    axis = torch.arange(-1, 2, dtype=torch.double) / 3
    grid = torch.cartesian_prod(axis, axis).flip(-1)

    def encoding(s, t):
        k = trajectory.double() + t * dk.double()
        phase = torch.exp(-2j * torch.pi * (k @ grid.T))
        m = maps.cdouble() + s * dm.cdouble()
        w = weights.cdouble() + t * dw.cdouble()
        b = basis.cdouble() + s * db.cdouble()

        def apply(images):
            z = (m[:, None] * images[None]).flatten(2)
            return w * torch.einsum("ckn,ftn,kf->cft", z, phase, b) / 3

        return apply

    truth = encoding(0, 0)(_model(prior.double()).movedim(-1, 0))
    y = truth.cfloat() + 0.15 * noise(*truth.shape)

    def fit(s, t, finite):
        encode = encoding(s, t)
        if finite:
            return _two_updates(prior.double(), y.cdouble(), encode, lam)
        return _refit(prior, y.cdouble(), prior.double(), lam, encode)

    def target(finite):
        def ref(s, t):
            return (fit(s, t, finite) * probe).sum()

        values = torch.stack(
            [_mixed_difference(ref, h) for h in (0.002, 0.001, 0.0005, 0.00025)]
        )
        changes = values.diff().abs()
        assert torch.all(changes[1:] < 0.3 * changes[:-1])
        return (4 * values[-1] - values[-2]) / 3

    model = mr.SignalModel(_model)

    def acquisition(s, t):
        return mr.Sense(
            maps + s * dm,
            weights=weights + t * dw,
            basis=basis + s * db,
            traj=trajectory + t * dk,
            tolerance=1e-6,
            upsampling=2,
            toeplitz=False,
        )

    def steps(iters, checkpoint):
        s, t = torch.zeros(2, requires_grad=True).unbind()
        x = mr.gauss_newton_steps(
            model,
            y,
            prior,
            encoding=acquisition(s, t),
            lam=lam,
            iters=iters,
            cg_iters=2,
            checkpoint_every=checkpoint,
        )
        ds, dt = torch.autograd.grad((x * probe).sum(), (s, t), create_graph=True)
        st = torch.autograd.grad(ds, t, retain_graph=True)[0]
        ts = torch.autograd.grad(dt, s)[0]
        return x.detach().double(), torch.stack((st, ts)).double()

    point, result = steps(2, None)
    replay, replay_mixed = steps(2, 1)
    root = fit(0, 0, False)
    late, late_result = steps(6, None)
    first, second = dict(dmaps=dm, dbasis=db), dict(dweights=dw, dtraj=dk)
    implicit = model.stationary_mixed(
        y,
        prior,
        first,
        second,
        encoding=acquisition(0, 0),
        lam=lam,
        solution=late.float(),
    )
    # The second iterate is already close in value, but its derivative
    # still remembers both incomplete inner solves.
    assert 1e-6 < (point - root).norm() < 1e-4
    torch.testing.assert_close(late, root, rtol=2e-6, atol=1e-7)
    finite, stationary = target(True), target(False)
    assert (finite - stationary).abs() > 0.01
    torch.testing.assert_close(late_result, stationary.expand(2), rtol=2e-4, atol=1e-6)
    torch.testing.assert_close(point, fit(0, 0, True), rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(replay, point)
    torch.testing.assert_close(replay_mixed, result)
    torch.testing.assert_close(result, finite.expand(2), rtol=2e-4, atol=1e-6)
    torch.testing.assert_close(
        (implicit.double() * probe).sum(), stationary, rtol=2e-4, atol=1e-6
    )


def test_real_start_and_penalty():
    prior = torch.tensor([[0.7], [0.2]], requires_grad=True)
    data = torch.tensor([[1.1 + 0.5j, 0.8 - 0.1j]], requires_grad=True)
    lam = torch.tensor(0.7, requires_grad=True)
    model = mr.SignalModel(lambda p: 2 * p)
    fit = mr.gauss_newton_steps(model, data, prior, iters=1, cg_iters=1, lam=lam)
    expected = (2 * data.real.T + lam * prior) / (4 + lam)
    torch.testing.assert_close(fit, expected)
    for result in (fit, expected):
        a, b = torch.autograd.grad(result.sum(), (prior, data), create_graph=True)
        mixed = torch.autograd.grad(a.sum() + b.real.sum(), lam)[0]
        torch.testing.assert_close(mixed, 4 / (4 + lam) ** 2)


def test_voxel_refusals():
    model = mr.SignalModel(_model)
    prior = torch.ones(3, 3, 2)
    y = torch.zeros(3, 3, 3, dtype=torch.complex64)
    options = dict(lam=3.0, iters=1, cg_iters=1)
    with pytest.raises(TypeError, match="float32"):
        mr.gauss_newton_steps(model, y, prior.cfloat(), **options)
    with pytest.raises(ValueError, match="contrast-last"):
        mr.gauss_newton_steps(model, y[:2], prior, **options)
    with pytest.raises(NotImplementedError, match="reverse mode"):
        torch.func.jvp(
            lambda z: mr.gauss_newton_steps(model, y, z, **options), (prior,), (prior,)
        )
    maps = torch.ones(2, 3, 3, dtype=torch.complex64)
    traj = torch.zeros(4, 3, 2)
    op = mr.Sense(maps, traj=traj, image_shape=y.shape)
    with pytest.raises(ValueError, match="data of shape"):
        mr.gauss_newton_steps(model, y, prior, encoding=op, **options)
    op = mr.Sense(
        maps,
        traj=traj,
        weights=torch.ones(4, 1, dtype=torch.float64),
        image_shape=y.shape,
    )
    with pytest.raises(TypeError, match="single-precision"):
        mr.gauss_newton_steps(model, y, prior, encoding=op, **options)
    with pytest.raises(NotImplementedError, match="non-Cartesian"):
        mr.gauss_newton_steps(model, y, prior, encoding=mr.Sense(maps), **options)
    weights = torch.full((4, 1), float("nan"))
    op = mr.Sense(maps, traj=traj, weights=weights, image_shape=y.shape)
    with pytest.raises(ValueError, match="finite encoding"):
        mr.gauss_newton_steps(model, y, prior, encoding=op, **options)
