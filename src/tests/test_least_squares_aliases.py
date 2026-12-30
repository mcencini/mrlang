"""Regular undersampling as independent shifted SENSE blocks."""

import mrlang as mr
import pytest
import torch


def problem(r, axis, centered, inverse=False, coils=4):
    g = torch.Generator().manual_seed(259)
    shape = [4, 4]
    n = shape[axis] = 3 * r
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    b = torch.randn(maps.shape, dtype=maps.dtype, generator=g)
    origin = n // 2 if centered else 0
    line = (torch.arange(n) - origin) % r == 0
    w = line.view(n, 1) if axis == 0 else line.view(1, n)
    fft = mr.FFT(maps.shape, (1, 2), centred=centered, inverse=inverse)
    a = mr.Sampling(w, maps.shape) @ fft @ mr.Coils(maps, shape)
    return a, b, maps, w


@pytest.mark.parametrize("r,axis", [(2, 0), (3, 1)])
@pytest.mark.parametrize(
    "centered,inverse", [(False, False), (True, False), (True, True)]
)
def test_alias_solve_and_derivative(r, axis, centered, inverse):
    a, b, maps, w = problem(r, axis, centered, inverse)
    n = maps[0].numel()
    eye = torch.eye(n, dtype=torch.complex128)
    basis = eye.view(n, 1, *a.ishape) * maps
    if centered:
        basis = torch.fft.ifftshift(basis, dim=(-2, -1))
    transform = torch.fft.ifft2 if inverse else torch.fft.fft2
    y = transform(basis, norm="ortho")
    if centered:
        y = torch.fft.fftshift(y, dim=(-2, -1))
    matrix = (w * y).flatten(1).T
    solution = torch.linalg.solve(matrix.mH @ matrix + 0.25 * eye, matrix.mH)
    ref = solution @ b.cdouble().flatten()
    b.requires_grad_()
    out = mr.least_squares(
        a, b, method="auto", damp=0.5, implicit=True, allow_normal=True
    )
    assert out.method == "direct" and out.converged and out.iterations == 0
    assert f"alias groups of {r}" in out.reason
    torch.testing.assert_close(out.x.flatten().cdouble(), ref, atol=2e-6, rtol=2e-5)
    gradient = torch.autograd.grad(out.x.abs().square().sum(), b, create_graph=True)[0]
    hessian = torch.autograd.grad(gradient, b, b.detach())[0]
    for v in (gradient, hessian):
        torch.testing.assert_close(
            v.flatten().cdouble(), solution.mH @ (2 * ref), atol=5e-6, rtol=3e-5
        )


@pytest.mark.parametrize(
    "change", ["offset", "missing", "extra", "one_coil", "weighted", "few_coils"]
)
def test_alias_refusal(change):
    a, b, _, w = problem(3, 0, False, coils=2 if change == "few_coils" else 4)
    _, fft, coils = a._factors()
    w = w.expand_as(b).float().clone()
    if change == "offset":
        w = w.roll(1, 1)
    if change == "missing":
        w[:, 3] = 0
    if change == "extra":
        w[:, 2] = 1
    if change == "one_coil":
        w[-1, -1, -1] = 1
    if change == "weighted":
        w[:, 0] = 0.9
    op = mr.Diagonal(w) @ fft @ coils
    with pytest.raises(ValueError, match="no verified"):
        mr.least_squares(op, b, method="direct", damp=0.5)


def test_alias_tune_and_limits():
    a, b, _, _ = problem(2, 0, False)
    plan = mr.tune_least_squares(
        a, b, cotangent=b[0], allow_normal=True, damp=0.5, rounds=3
    )
    direct = next(t for t in plan.trials if t.method == "direct")
    assert direct.rejection is None and direct.adjoint_iterations == (0, 0, 0)
    for opts in (dict(iters=1), dict(max_state_bytes=100000)):
        out = mr.least_squares(a, b, method="auto", damp=0.5, allow_normal=True, **opts)
        assert out.method != "direct"
    with pytest.raises(ValueError, match="workspace"):
        mr.least_squares(a, b, method="direct", damp=0.5, max_state_bytes=100000)
    assert mr.least_squares(a, b, method="cg", damp=0.5).method == "cg"


@pytest.mark.parametrize("target", ["expanded", "compact"])
def test_alias_mask_replay(target):
    a, b, _, _ = problem(2, 0, False)
    plan = mr.tune_least_squares(a, b, allow_normal=True, damp=0.5, rounds=3)
    fresh, _, _, _ = problem(2, 0, False)
    replay = mr.load_least_squares_plan(fresh, plan.export())
    assert replay.solve(b).converged
    assert replay.solve(b).converged
    mask = fresh._factors()[0]
    w = mask.weights if target == "expanded" else mask._spread.compact
    w.zero_()
    with pytest.raises(RuntimeError, match="encoding weights"):
        replay.solve(b)


def test_alias_spectral_shift_and_null_direction():
    # The two aliased columns coincide even though maps vary along the axis.
    # The thin SVD must preserve the equal-share minimizer at weak damping.
    _, b, maps, w = problem(2, 0, False)
    maps[:, 3:] = maps[:, :3]
    a = (
        mr.Sampling(w, maps.shape)
        @ mr.FFT(maps.shape, (1, 2), centred=False)
        @ mr.Coils(maps, (6, 4))
    )
    out = mr.least_squares(
        a, b.requires_grad_(), method="direct", damp=1e-6, implicit=True
    )
    assert "alias groups" in out.reason
    v = torch.fft.ifft2(w * b.cdouble(), norm="ortho")
    c = maps.cdouble()
    ref = (c.conj() * v).sum(0) / (c.abs().square().sum(0) + 1e-12)
    torch.testing.assert_close(out.x.cdouble(), ref, atol=2e-6, rtol=2e-5)
    grad = torch.autograd.grad(out.x.abs().square().sum(), b)[0]
    want = torch.autograd.grad(ref.abs().square().sum(), b)[0]
    torch.testing.assert_close(grad, want, atol=3e-6, rtol=3e-5)
