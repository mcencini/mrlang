"""Small independent dense references for sampled multi-field CPU systems."""

import json
from dataclasses import replace

import mrlang as mr
import pytest
import torch
from mrlang import _field_split, _least_squares
from mrlang._linop import as_given


def problem(n=4, complex_sampling=False):
    gen = torch.Generator().manual_seed(923)
    w = torch.randn(6, 3, n, n, dtype=torch.complex64, generator=gen)
    w[:, 1] = 0.85j * w[:, 0] + 0.2 * w[:, 1]
    mix = mr.Mix(w, (3, n, n), axis=0)
    fourier = mr.FFT(mix.oshape, axes=(1, 2))
    if complex_sampling:
        scale = torch.rand(6, 1, n, generator=gen) * (1 + 0.25j)
        scale[:, :, 0] = 0
        mask = mr.Diagonal(scale, mix.oshape)
    else:
        mask = mr.Sampling(0.5 + torch.rand(mix.oshape, generator=gen), mix.oshape)
    data = torch.randn(mix.oshape, dtype=torch.complex64, generator=gen)
    return mr.LeastSquares(mask @ fourier @ mix, data, damp=0.2)


def dense(task):
    # Apply an independent centered DFT to unit images. Neither the system
    # nor its principal blocks use an MRLang normal or preconditioner.
    mask, _, mix = task.encoding._factors()
    fields, n, _ = mix.ishape
    count = fields * n * n
    eye = torch.eye(count, dtype=torch.complex128)
    signals = torch.einsum(
        "rkyx,bkyx->bryx", as_given(mix).cdouble(), eye.view(count, *mix.ishape)
    )
    axis = torch.arange(n, dtype=torch.float64) - n // 2
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / n) / n**0.5
    samples = (f @ signals @ f.T) * as_given(mask).cdouble()
    a = samples.flatten(1).T
    h = a.mH @ a + task.damp**2 * eye
    rhs = a.mH @ task.data.flatten().cdouble()
    return h, rhs


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("schur", [False, True])
def test_local_inverse_and_fine_recovery(weighted, schur):
    task = problem(complex_sampling=weighted)
    h, rhs = dense(task)
    a = task.encoding
    sites = torch.arange(len(h)).reshape(3, -1).T
    blocks = h[sites[:, :, None], sites[:, None, :]]
    assert blocks[:, 0, 1:].norm() > 0.1
    if not schur:
        blocks[:, 0, 1:] = 0
        blocks[:, 1:, 0] = 0
    expected = torch.linalg.solve(blocks, rhs[sites])
    inverse = mr.field_split(a, damp=task.damp, schur=schur)
    z = inverse(rhs.reshape(a.ishape).cfloat())
    torch.testing.assert_close(
        z.flatten()[sites], expected.cfloat(), rtol=2e-5, atol=3e-6
    )
    assert torch.vdot(rhs, z.flatten().cdouble()).real > 0
    # One voxel-local application must not be used as the fit.
    assert (h @ z.flatten().cdouble() - rhs).norm() > 0.05 * rhs.norm()
    method = "schur" if schur else "field_split"
    d = mr.solve(task, method="cg", precond=method, check=1, iters=250)
    r = d.result
    assert r.method == "cg" and ("Schur" in r.reason) == schur
    assert r.forward_calls == r.iterations + 1 and r.adjoint_calls == r.iterations + 2
    assert (h @ d.x.flatten().cdouble() - rhs).norm() < 1e-5 * rhs.norm()
    expected = torch.linalg.solve(h, rhs)
    assert (d.x.flatten().cdouble() - expected).norm() < 1e-4 * expected.norm()
    # The same inverse is independently composable with ordinary PCG.
    cg = mr.cg(
        a.N,
        a.H(task.data),
        lam=task.damp**2,
        precond=inverse,
        iters=250,
        check=1,
        tol=1e-6,
    )
    assert (h @ cg.flatten().cdouble() - rhs).norm() < 1e-5 * rhs.norm()


def test_selection_and_memory(monkeypatch):
    task = problem(8)
    plain = mr.solve(task, method="cg", check=1, iters=200)
    auto = mr.solve(task, precond="auto", check=1, iters=200)
    assert "Schur" in auto.result.reason
    assert auto.result.iterations < plain.result.iterations
    cap = auto.result.state_bytes
    opts = dict(method="cg", precond="schur", iters=200, check=1)
    small = mr.solve(task, memory=cap, **opts)
    assert 0 < small.tile < auto.tile
    assert small.peak_planned_bytes <= cap
    assert small.peak_gram_bytes == small.tile * 3**2 * 16
    torch.testing.assert_close(small.x, auto.x)

    def forbidden(*args, **kwargs):
        pytest.fail("over-budget setup")

    monkeypatch.setattr(_field_split, "_build", forbidden)
    with mr.memory(budget=cap - 1):
        with pytest.raises(MemoryError, match="field split"):
            mr.solve(task, memory=2 * cap, **opts)
        declined = mr.solve(task, method="cg", precond="auto", check=1, iters=200)
    assert "field split" in declined.refusals[0]
    torch.testing.assert_close(declined.x, plain.x)


def test_pins_and_bad_coupling(monkeypatch):
    task = problem()
    for method in ("direct", "lsmr", "lsqr", "auto"):
        with pytest.raises(ValueError):
            mr.solve(task, method=method, precond="schur")
    with pytest.raises(ValueError, match="preconditioning"):
        mr.solve(task, method="cg", precond="schur", implicit=True)
    with pytest.raises(ValueError, match="spatial FFT"):
        mr.field_split(mr.Identity((3, 4, 4)), damp=task.damp)
    with pytest.raises(ValueError, match="damping"):
        mr.field_split(task.encoding, damp=0)
    mask, _, mix = task.encoding._factors()
    bad = mask @ mr.FFT(mix.oshape, axes=(0, 2)) @ mix
    with pytest.raises(ValueError, match="spatial FFT"):
        mr.solve(replace(task, encoding=bad), method="cg", precond="schur")
    w = as_given(mix)
    w[:, 1] = w[:, 0]
    with pytest.raises(ValueError, match="Schur|unsafe"):
        mr.field_split(task.encoding, damp=1e-12, schur=True)
    w[0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        mr.field_split(task.encoding, damp=0.2, schur=True)

    def wrong(a, rhs, *args):
        return torch.zeros_like(rhs), 1

    monkeypatch.setattr(_least_squares, "_cg", wrong)
    with pytest.raises(FloatingPointError, match="original normal"):
        mr.solve(problem(), method="cg", precond="schur")


def test_tuning_and_replay():
    task = problem()
    plan = mr.tune_solve(task, method="cg", rounds=3, check=1, iters=200)
    trials = {trial.precond: trial for trial in plan.trials}
    for choice in ("field_split", "schur"):
        trial = trials[choice]
        assert not trial.rejection
        assert trial.samples[0].method == "cg"
        entry = replace(plan, selected=trial).export()
        policy = mr.load_solve_plan(task.encoding, json.loads(json.dumps(entry)))
        result = policy.solve(-task.data)
        assert ("Schur" in result.result.reason) == (choice == "schur")
        assert result.result.iterations == trial.samples[0].iterations


def test_broadcast_volume_decline_and_rebuild():
    w = torch.eye(2)
    mix = mr.Mix(w, (2, 3, 4, 5), axis=0)
    fft = mr.FFT(mix.oshape, axes=(1, 2, 3))
    mask = mr.Sampling(torch.linspace(0.8, 1, 5), mix.oshape)
    data = torch.randn(
        mix.oshape, generator=torch.Generator().manual_seed(290), dtype=torch.complex64
    )
    task = mr.LeastSquares(mask @ fft @ mix, data, damp=0.25)
    options = dict(method="cg", precond="auto", check=1)
    first = mr.solve(task, **options)
    assert "spread" in first.refusals[0]
    snapshot = mr.field_split(task.encoding, damp=task.damp, schur=True)
    old = snapshot(data)
    as_given(mix)[0, 1] = 2.0
    updated = mr.solve(task, **options)
    assert "Schur" in updated.result.reason
    torch.testing.assert_close(snapshot(data), old)
    assert not torch.allclose(updated.x, first.x)
    zero = mr.solve(replace(task, data=0 * data), method="cg", precond="schur")
    assert zero.result.iterations == 0 and not zero.x.any()
