"""Public CPU circulant selection on direct nonuniform Fourier operators."""

import json
from dataclasses import replace

import mrlang as mr
import pytest
import torch
from mrlang import _least_squares, _precond
from test_precond import disc, smooth_maps, spokes


def weighted():
    # Flatten the grid to test image and sample arrays of different ranks.
    # This integer-trajectory case has an independent exact Fourier solution.
    n = 64
    i = torch.arange(n, dtype=torch.float32) - n // 2
    k = torch.stack(torch.meshgrid(i, i, indexing="ij"), -1).flip(-1)
    g = torch.Generator().manual_seed(259)
    w = 0.1 + torch.rand(n, n, generator=g)
    a = mr.NUFFT(
        k.reshape(-1, 2),
        (n, n),
        weights=w.flatten(),
        toeplitz=False,
        tolerance=1e-6,
        upsampling=2,
    )
    b = torch.randn(n, n, dtype=torch.complex64, generator=g)
    damp = 0.06
    coefficients = b.cdouble() * w / (w.double().square() + damp**2)
    ref = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(coefficients), norm="ortho")
    )
    return mr.LeastSquares(a, b.flatten(), damp), ref


def test_off_grid_volume_reference():
    # A constant fractional offset makes the Fourier operator F D, with
    # known phase D on voxels. It preserves the independent reference.
    n = 16
    i = torch.arange(n, dtype=torch.float32) - n // 2
    z, y, x = torch.meshgrid(i, i, i, indexing="ij")
    k = torch.stack([x + 0.125, y - 0.25, z + 0.375], -1)
    g = torch.Generator().manual_seed(259)
    w = 0.1 + torch.rand(x.shape, generator=g)
    b = torch.randn(x.shape, dtype=torch.complex64, generator=g)
    op = mr.NUFFT(
        k.reshape(-1, 3),
        x.shape,
        weights=w.flatten(),
        toeplitz=False,
        tolerance=1e-6,
        upsampling=2,
    )
    problem = mr.LeastSquares(op, b.flatten(), 0.06)
    coeff = b.cdouble() * w / (w.double().square() + problem.damp**2)
    phase = (0.125 * x - 0.25 * y + 0.375 * z).double() * (2j * torch.pi / n)
    reference = phase.exp() * torch.fft.fftshift(
        torch.fft.ifftn(torch.fft.ifftshift(coeff), norm="ortho")
    )
    # Require enough normal accuracy for this separate image-error test.
    d = mr.solve(problem, method="cg", precond="auto", accuracy=2e-6, check=2)
    assert d.preconditioner == "circulant"
    assert d.result.normal_residual <= 2e-6 * d.result.initial_normal_residual
    assert (d.x - reference).norm() < 1e-5 * reference.norm()


def radial(coils=True):
    k = spokes(64, 24)
    if coils:
        a = mr.Sense(smooth_maps(4, 64, 64), traj=k, toeplitz=False)
    else:
        a = mr.NUFFT(k, (64, 64), toeplitz=False)
    return mr.LeastSquares(a, a(disc(64)), 0.15)


@pytest.mark.parametrize("method", ["cg", "lsqr", "lsmr"])
def test_weighted_solution_and_lock(method):
    problem, ref = weighted()
    plain = mr.solve(problem, method=method, check=2)
    assert plain.preconditioner is None
    scaled = mr.solve(problem, method=method, precond="auto", check=2)
    assert scaled.result.method == method and scaled.preconditioner == "circulant"
    assert "directional ratio" in scaled.result.reason
    assert scaled.result.iterations < plain.result.iterations
    assert scaled.result.forward_calls >= scaled.result.iterations + 2
    assert scaled.result.normal_residual <= 1e-5 * scaled.result.initial_normal_residual
    assert (scaled.x - ref).norm() < 5e-6 * ref.norm()
    pin = mr.solve(problem, method=method, precond="circulant", check=2)
    torch.testing.assert_close(pin.x, scaled.x)


def test_radial_sense_budget_and_original_equation(monkeypatch):
    problem = radial()
    a, b = problem.encoding, problem.data
    d = mr.solve(problem, precond="auto", iters=200, check=2)
    assert d.result.method == "cg" and d.preconditioner == "circulant"
    normal = a.H(a(d.x) - b) + problem.damp**2 * d.x
    assert normal.cdouble().norm() <= 1e-5 * a.H(b).cdouble().norm()
    opts = dict(method="cg", iters=200, check=2)
    cap = d.peak_planned_bytes
    pinned = mr.solve(problem, memory=cap, precond="circulant", **opts)
    # Threads add up in another order each time, and the steps carry the rounding on:
    # the same call twice differs by up to 1e-4 in norm at the same residual.
    assert (d.x - pinned.x).norm() < 1e-3 * d.x.norm()
    assert pinned.result.iterations == d.result.iterations
    limit = 1e-5 * pinned.result.initial_normal_residual
    assert pinned.result.normal_residual <= limit

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected setup")

    monkeypatch.setattr(_precond, "chosen", forbidden)
    with mr.memory(budget=cap - 1):
        with pytest.raises(MemoryError, match="circulant needs"):
            mr.solve(problem, precond="circulant", memory=cap, **opts)
        low = mr.solve(problem, precond="auto", **opts)
        assert low.preconditioner is None and low.peak_planned_bytes < cap
        assert "circulant needs" in low.refusals[0]
    plain = mr.solve(problem, precond=None, **opts)
    assert (low.x - plain.x).norm() < 1e-3 * plain.x.norm()  # as above
    assert low.result.iterations > d.result.iterations
    high = mr.solve(replace(problem, damp=5), precond="auto", **opts)
    assert high.preconditioner is None and "spread" in high.refusals[0]
    assert high.result.forward_calls == high.result.iterations + 2
    assert high.result.adjoint_calls == high.result.iterations + 3
    thin = mr.solve(radial(False), precond="auto", **opts)
    assert thin.preconditioner is None and "calibration" in thin.refusals[0]


def test_refuse_preconditioner_and_bad_residual(monkeypatch):
    problem, _ = weighted()
    for opts in (dict(), dict(method="direct"), dict(method="cg", implicit=True)):
        with pytest.raises(ValueError):
            mr.solve(problem, precond="circulant", **opts)
    wrong = mr.LeastSquares(mr.Diagonal(torch.ones_like(problem.data)), problem.data, 1)
    with pytest.raises(ValueError, match="NUFFT"):
        mr.solve(wrong, method="cg", precond="circulant")
    with pytest.raises(ValueError, match="nonzero"):
        mr.solve(
            replace(problem, data=problem.data * 0), method="cg", precond="circulant"
        )
    monkeypatch.setattr(
        _least_squares, "_cg", lambda a, b, *args: (torch.zeros_like(b), 1)
    )
    with pytest.raises(FloatingPointError, match="original normal"):
        mr.solve(problem, method="cg", precond="auto")


def test_tuned_choice_replay_and_refusal():
    problem, ref = weighted()
    options = dict(method="cg", rounds=3, check=2)
    plan = mr.tune_solve(problem, references=[ref], max_image_error=1e-4, **options)
    trial = next(t for t in plan.trials if t.precond == "circulant")
    assert trial.rejection is None
    assert max(t.relative_image_error for t in trial.samples) < 5e-6
    frozen = replace(plan, selected=trial)
    policy = json.loads(json.dumps(frozen.export()))
    replay = mr.load_solve_plan(problem.encoding, policy)
    out = replay.solve(problem.data * 1j)
    assert out.preconditioner == "circulant"
    assert (out.x - 1j * ref).norm() < 5e-6 * ref.norm()
    bounded = mr.tune_solve(problem, memory=trial.peak_planned_bytes - 1, **options)
    assert bounded.selected.precond is None
    assert any("circulant needs" in (t.rejection or "") for t in bounded.trials)
    problem.encoding.traj.add_(0.1)
    with pytest.raises(RuntimeError, match="retune|replaced"):
        replay.solve(problem.data)


def test_flat_or_unsafe_spectrum_never_enters_recurrence(monkeypatch):
    problem, _ = weighted()
    proposal = _precond.chosen(
        problem.encoding.N,
        torch.ones_like(problem.data).view(64, 64),
        torch.device("cpu"),
        100,
    )
    assert proposal is not None
    monkeypatch.setattr(_precond, "chosen", lambda *args: proposal)

    def forbidden(*args):
        pytest.fail("unsafe preconditioned solve")

    monkeypatch.setattr(_least_squares, "_cg", forbidden)
    for value, reason in [(1.0, "spread"), (float("nan"), "unsafe")]:
        proposal.spectrum.fill_(value)
        proposal.largest = value
        with pytest.raises(ValueError, match=reason):
            mr.solve(problem, method="cg", precond="circulant")
