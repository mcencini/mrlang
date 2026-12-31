"""Regular undersampling as independent shifted SENSE blocks."""

import mrlang as mr
import pytest
import torch
from mrlang import _mix_solve


def problem(r, axis, centered, inverse=False, coils=4, offset=0):
    g = torch.Generator().manual_seed(259)
    shape = [4, 4]
    n = shape[axis] = 3 * r
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    b = torch.randn(maps.shape, dtype=maps.dtype, generator=g)
    origin = n // 2 if centered else 0
    line = (torch.arange(n) - origin) % r == offset
    w = line.view(n, 1) if axis == 0 else line.view(1, n)
    fft = mr.FFT(maps.shape, (1, 2), centred=centered, inverse=inverse)
    a = mr.Sampling(w, maps.shape) @ fft @ mr.Coils(maps, shape)
    return a, b, maps, w


@pytest.mark.parametrize(
    "r,axis,offset",
    [
        (2, 0, 0),
        (3, 1, 0),
        (2, 0, 1),
        (3, 1, 1),
        (3, 0, 2),
        (4, 1, 3),
        (5, 1, 2),
        (8, 0, 5),
    ],
)
@pytest.mark.parametrize(
    "centered,inverse", [(False, False), (False, True), (True, False), (True, True)]
)
def test_alias_solve_and_derivative(r, axis, centered, inverse, offset):
    a, b, maps, w = problem(r, axis, centered, inverse, coils=max(r, 4), offset=offset)
    check_dense(a, b, maps, w, centered, inverse, r, bool(offset))


def check_dense(a, b, maps, w, centered, inverse, r, shifted):
    n = maps[0].numel()
    dims = tuple(range(-len(a.ishape), 0))
    eye = torch.eye(n, dtype=torch.complex128)
    basis = eye.view(n, 1, *a.ishape) * maps
    if centered:
        basis = torch.fft.ifftshift(basis, dim=dims)
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    y = transform(basis, dim=dims, norm="ortho")
    if centered:
        y = torch.fft.fftshift(y, dim=dims)
    matrix = (w * y).flatten(1).T
    solution = torch.linalg.solve(matrix.mH @ matrix + 0.25 * eye, matrix.mH)
    ref = solution @ b.cdouble().flatten()
    b.requires_grad_()
    out = mr.least_squares(
        a, b, method="auto", damp=0.5, implicit=True, allow_normal=True
    )
    assert out.method == "direct" and out.converged and out.iterations == 0
    assert f"alias groups of {r}" in out.reason
    assert ("phase correction" in out.reason) == shifted
    torch.testing.assert_close(out.x.flatten().cdouble(), ref, atol=2e-6, rtol=2e-5)
    cotangent = maps[0]
    reverse = torch.autograd.grad(out.x, b, cotangent, retain_graph=True)[0]
    torch.testing.assert_close(
        reverse.flatten().cdouble(),
        solution.mH @ cotangent.cdouble().flatten(),
        atol=3e-6,
        rtol=2e-5,
    )
    gradient = torch.autograd.grad(out.x.abs().square().sum(), b, create_graph=True)[0]
    hessian = torch.autograd.grad(gradient, b, b.detach())[0]
    for v in (gradient, hessian):
        torch.testing.assert_close(
            v.flatten().cdouble(), solution.mH @ (2 * ref), atol=5e-6, rtol=3e-5
        )


@pytest.mark.parametrize(
    "change", ["mixed_offsets", "missing", "extra", "one_coil", "weighted", "few_coils"]
)
def test_alias_refusal(change):
    a, b, _, w = problem(3, 0, False, coils=2 if change == "few_coils" else 4)
    _, fft, coils = a._factors()
    w = w.expand_as(b).float().clone()
    if change == "mixed_offsets":
        w[0] = w[0].roll(1, 0)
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


@pytest.mark.parametrize("offset", [0, 1])
def test_alias_tune_and_limits(offset):
    a, b, _, _ = problem(2, 0, False, offset=offset)
    plan = mr.tune_least_squares(
        a, b, cotangent=b[0], allow_normal=True, damp=0.5, rounds=3
    )
    direct = next(t for t in plan.trials if t.method == "direct")
    assert direct.rejection is None and direct.adjoint_iterations == (0, 0, 0)
    other = problem(2, 0, False, offset=1 - offset)[0]
    with pytest.raises(ValueError, match="encoding differs"):
        mr.load_least_squares_plan(other, plan.export())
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


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("weighted", [False, True])
def test_alias_spectral_shift_and_null_direction(offset, weighted):
    # The two aliased columns coincide even though maps vary along the axis.
    # Equal-share in phase-adjusted coordinates, even at weak damping.
    _, b, maps, w = problem(2, 0, False, offset=offset)
    maps[:, 3:] = maps[:, :3]
    gain = torch.ones(4, 1, 1)
    if weighted:
        gain = torch.tensor([0.25, 0.5, 1, 2]).view(4, 1, 1)
        w = w * gain * torch.tensor([1, 1j, -1, -1j])
    a = (
        (mr.Diagonal(w) if weighted else mr.Sampling(w, maps.shape))
        @ mr.FFT(maps.shape, (1, 2), centred=False)
        @ mr.Coils(maps, (6, 4))
    )
    out = mr.least_squares(
        a, b.requires_grad_(), method="direct", damp=1e-6, implicit=True
    )
    assert "alias groups" in out.reason
    v = torch.fft.ifft2(w.conj() * b.cdouble(), norm="ortho")
    c = maps.cdouble()
    ref = (c.conj() * v).sum(0) / ((gain * c).abs().square().sum(0) + 1e-12)
    torch.testing.assert_close(out.x.cdouble(), ref, atol=2e-6, rtol=2e-5)
    grad = torch.autograd.grad(out.x.abs().square().sum(), b)[0]
    want = torch.autograd.grad(ref.abs().square().sum(), b)[0]
    torch.testing.assert_close(grad, want, atol=3e-6, rtol=3e-5)


def grid(shape, strides, offsets, centered=True, inverse=False, coils=8):
    g = torch.Generator().manual_seed(290)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    b = torch.randn(maps.shape, dtype=maps.dtype, generator=g)
    mask = torch.ones(shape, dtype=torch.bool)
    for axis, (n, r, s) in enumerate(zip(shape, strides, offsets, strict=True)):
        line = (torch.arange(n) - (n // 2 if centered else 0)) % r == s
        mask.movedim(axis, -1).logical_and_(line)
    fft = mr.FFT(
        maps.shape, tuple(range(1, maps.ndim)), inverse=inverse, centred=centered
    )
    a = mr.Sampling(mask, maps.shape) @ fft @ mr.Coils(maps, shape)
    return a, b, maps, mask


@pytest.mark.parametrize(
    "centered,inverse", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "shape,strides,offsets,r",
    [
        ((6, 8), (2, 2), (0, 0), 4),
        ((6, 9), (2, 3), (1, 2), 6),
        ((8, 6), (4, 2), (3, 0), 8),
        ((4, 3, 6), (2, 1, 3), (1, 0, 1), 6),
        ((4, 4, 4), (2, 2, 2), (1, 1, 1), 8),
    ],
)
def test_product_grid(shape, strides, offsets, r, centered, inverse):
    a, b, maps, mask = grid(shape, strides, offsets, centered, inverse)
    check_dense(a, b, maps, mask, centered, inverse, r, any(offsets))


def test_product_grid_tune_and_limits():
    a, b, _, _ = grid((6, 9), (2, 3), (1, 2))
    settings = dict(damp=0.5, allow_normal=True)
    for opts, expected in [
        (dict(iters=6), True),
        (dict(iters=5), False),
        (dict(max_state_bytes=100000), False),
    ]:
        out = mr.least_squares(a, b, method="auto", **settings, **opts)
        assert (out.method == "direct") == expected
    with pytest.raises(ValueError, match="workspace"):
        mr.least_squares(a, b, method="direct", damp=0.5, max_state_bytes=100000)
    plan = mr.tune_least_squares(a, b, cotangent=b[0], rounds=3, **settings)
    direct = next(t for t in plan.trials if t.method == "direct")
    assert direct.rejection is None and direct.adjoint_iterations == (0, 0, 0)
    assert mr.load_least_squares_plan(a, plan.export()).solve(b).converged
    other = grid((6, 9), (2, 3), (1, 0))[0]
    with pytest.raises(ValueError, match="encoding differs"):
        mr.load_least_squares_plan(other, plan.export())
    limited = mr.tune_least_squares(a, b, rounds=3, max_state_bytes=100000, **settings)
    direct = next(t for t in limited.trials if t.method == "direct")
    assert "factor storage" in direct.rejection and not direct.times_ns


@pytest.mark.parametrize(
    "case",
    [
        "hole",
        "extra",
        "one_coil",
        "unequal_power",
        "shear",
        "few_coils",
        "too_many",
        "wrong_axes",
    ],
)
def test_product_grid_refusals(case):
    strides = (3, 3) if case == "too_many" else (2, 3)
    a, b, _, w = grid((12, 9), strides, (1, 2), coils=5 if case == "few_coils" else 9)
    _, fft, coils = a._factors()
    w = w.expand_as(b).to(b.dtype).clone()
    if case == "hole":
        w[:, 1, 0] = 0
    if case == "extra":
        w[:, 0, 0] = 1
    if case == "one_coil":
        w[-1] = w[-1].roll(1, 1)
    if case == "unequal_power":
        # The powers differ even though both magnitudes round to one in double.
        w[:, 1, 0] = complex(1, 2**-40)
        assert w[0, 1, 0].cdouble().abs() == 1
    if case == "shear":
        w[:, 1::4] = w[:, 1::4].roll(1, -1)
    if case == "wrong_axes":
        fft = mr.FFT(b.shape, 1)
    op = mr.Diagonal(w) @ fft @ coils
    with pytest.raises(ValueError, match="no verified"):
        mr.least_squares(op, b, method="direct", damp=0.5)


def test_product_grid_shared_maps():
    a, b, maps, mask = grid((6, 9), (2, 3), (1, 2))
    coils = mr.Coils(maps, (2, 6, 9))
    fft = mr.FFT(coils.oshape, (2, 3))
    batch = mr.Sampling(mask, coils.oshape) @ fft @ coils
    data = torch.stack((b, b.flip(-1)), dim=1)
    opts = dict(method="direct", damp=0.5)
    together = mr.least_squares(batch, data, **opts)
    assert together.converged
    separate = torch.stack([mr.least_squares(a, x, **opts).x for x in data.unbind(1)])
    torch.testing.assert_close(together.x, separate, atol=2e-6, rtol=2e-5)


def weighted_grid(kind, centered=True, inverse=False):
    a, b, maps, mask = grid((6, 9), (2, 3), (1, 2), centered, inverse)
    _, fft, coils = a._factors()
    line = torch.arange(9)
    gains = torch.arange(1, 9).view(-1, 1, 1) / 8
    if kind == "real":
        w = mask * gains * (1 - 2 * (line % 2))
    elif kind == "phase":
        w = mask * torch.tensor([1j, 1, -1j, -1])[line % 4]
    else:
        w = mask * gains * torch.tensor([3 + 4j, -5j, -4 + 3j, 5])[line % 4]
    op = mr.Diagonal(w, maps.shape) @ fft @ coils
    return op, b, maps, w


@pytest.mark.parametrize("kind", ["real", "phase", "complex"])
@pytest.mark.parametrize(
    "centered,inverse", [(False, False), (False, True), (True, False), (True, True)]
)
def test_weighted_alias_solve(kind, centered, inverse):
    a, b, maps, w = weighted_grid(kind, centered, inverse)
    check_dense(a, b, maps, w, centered, inverse, 6, True)


def test_weighted_alias_tune_and_replay():
    a, b, _, w = weighted_grid("complex")
    settings = dict(damp=0.5, allow_normal=True)
    direct = mr.least_squares(a, b, method="auto", **settings)
    assert direct.converged and "sample weights" in direct.reason
    plan = mr.tune_least_squares(a, b, rounds=3, cotangent=b[0], **settings)
    trial = next(t for t in plan.trials if t.method == "direct")
    assert trial.rejection is None and trial.adjoint_iterations == (0, 0, 0)
    _, f, c = a._factors()
    with pytest.raises(ValueError, match="encoding differs"):
        mr.load_least_squares_plan(mr.Diagonal(-w) @ f @ c, plan.export())
    with pytest.raises(ValueError, match="workspace"):
        mr.least_squares(a, b, method="direct", max_state_bytes=100000, **settings)
    w.neg_()
    with pytest.raises(RuntimeError, match="encoding weights"):
        plan.solve(b)


@pytest.mark.parametrize("damp,again", [(0.3, False), (1e-3, True)])
def test_alias_starts_from_the_right_side(monkeypatch, damp, again):
    """The coil images are made only where a shift is weak."""
    a, b, *_ = problem(3, 1, True, offset=1)
    asked, run = [], _mix_solve._run

    def seen(small, *args):
        asked.append(small.asked)
        return run(small, *args)

    monkeypatch.setattr(_mix_solve, "_run", seen)
    out = mr.least_squares(a, b, method="direct", damp=damp, tol=1e-6)
    assert out.converged
    assert asked == [_mix_solve.ROUNDED, _mix_solve.RHS][: 1 + again]
