"""Ready-made encodings and priors: against their definitions."""

import math

import mrlang as mr
import pytest
import torch

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def rel(a, b):
    return float((a - b).norm() / b.norm())


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def fftc(x, dims):
    x = torch.fft.ifftshift(x, dim=dims)
    return torch.fft.fftshift(torch.fft.fftn(x, dim=dims, norm="ortho"), dim=dims)


def adjoint_gap(A, device, seed=5):
    u = cplx(*A.ishape, seed=seed).to(device)
    v = cplx(*A.oshape, seed=seed + 1).to(device)
    left = torch.vdot(A(u).flatten(), v.flatten())
    right = torch.vdot(u.flatten(), A.H(v).flatten())
    return float((left - right).abs() / (A(u).norm() * v.norm()))


# --- encodings ----------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(12, 10), (6, 8, 10), (9, 7)])
def test_cartesian_sense(device, spatial):
    maps = cplx(3, *spatial).to(device)
    mask = (torch.rand(spatial, generator=torch.Generator().manual_seed(1)) < 0.5).to(
        device
    )
    x = cplx(*spatial, seed=2).to(device)
    dims = tuple(range(-len(spatial), 0))
    A = mr.Sense(maps, mask=mask)
    assert rel(A(x), mask * fftc(maps * x, dims)) < 1e-6
    assert adjoint_gap(A, device) < 1e-6
    assert rel(A.N(x), A.H(A(x))) < 2e-6
    assert "1 fused kernel" in A.N.plan(device)
    assert rel(mr.Sense(maps)(x), fftc(maps * x, dims)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("real", [True, False])
def test_cartesian_sense_with_a_basis(device, real):
    K, T, spatial = 3, 7, (8, 10)
    basis = cplx(K, T, seed=3).to(device)
    basis = basis.real.contiguous() if real else basis
    maps, x = cplx(4, *spatial).to(device), cplx(K, *spatial, seed=2).to(device)
    g = torch.Generator().manual_seed(4)
    mask = (torch.rand((T, *spatial), generator=g) < 0.4).float().to(device)
    A = mr.Sense(maps, mask=mask, basis=basis)
    images = torch.einsum("at,ayx->tyx", basis.to(x.dtype), x)
    want = mask * fftc(maps[:, None] * images, (-2, -1))
    assert A.oshape == (4, T, *spatial) and rel(A(x), want) < 1e-6
    assert adjoint_gap(A, device) < 1e-6
    # The same mask for every frame collapses with the basis as well.
    same = mr.Sense(maps, mask=mask[0], basis=basis)
    for E in (A, same):
        assert rel(E.N(x), E.H(E(x))) < 2e-6
        assert "1 fused kernel" in E.N.plan(device)


@pytest.mark.parametrize("device", DEVICES)
def test_maps_shared_by_a_series_are_stored_once(device):
    maps = cplx(4, 8, 10).to(device)
    A = mr.Sense(maps, (5, 8, 10))
    C = A._factors()[-1]
    assert C.weights.numel() == maps.numel()
    x = cplx(5, 8, 10, seed=2).to(device)
    assert rel(A(x), fftc(maps[:, None] * x, (-2, -1))) < 1e-6
    assert "1 fused kernel" in A.N.plan(device)
    half = mr.Coils(maps, (5, 8, 10), storage=torch.bfloat16)
    assert rel(half(x), maps[:, None] * x) < 5e-3
    with mr.memory(slab=2):  # the maps are sliced along the coils
        assert rel(A.N(x), A.H(A(x))) < 2e-6


def radial(spokes, readout, n, ndim=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(spokes, ndim, generator=g)
    d = d / d.norm(dim=1, keepdim=True)
    r = torch.linspace(-n / 2, n / 2 - 1, readout)
    return r[None, :, None] * d[:, None]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("ndim", [2, 3])
def test_non_cartesian_sense_with_a_basis(device, real, ndim):
    K, T, n = 3, 4, 8
    spatial = (n,) * ndim
    traj = torch.stack([radial(3, 12, n, ndim, seed=t) for t in range(T)]).to(device)
    basis = cplx(K, T, seed=3).to(device)
    basis = basis.real.contiguous() if real else basis
    maps, x = cplx(2, *spatial).to(device), cplx(K, *spatial, seed=2).to(device)
    w = torch.rand(T, 3, 12, generator=torch.Generator().manual_seed(9)).to(device)
    A = mr.Sense(
        maps, traj=traj, weights=w, basis=basis, tolerance=1e-6, upsampling=2.0
    )
    assert A.oshape == (2, T, 3, 12)
    # Against the discrete transform, frame by frame.
    grid = torch.stack(
        torch.meshgrid(*[torch.arange(n) - n // 2] * ndim, indexing="ij")[::-1], -1
    ).reshape(-1, ndim)
    grid = grid.to(device, torch.float32)
    images = torch.einsum("at,a...->t...", basis.to(x.dtype), x)
    want = torch.empty(A.oshape, dtype=x.dtype, device=device)
    for t in range(T):
        phase = -2 * math.pi / n * (traj[t].reshape(-1, ndim) @ grid.T)
        E = torch.polar(torch.ones_like(phase), phase) / n ** (ndim / 2)
        y = E @ (maps * images[t]).reshape(2, -1).T
        want[:, t] = w[t] * y.T.reshape(2, 3, 12)
    assert rel(A(x), want) < 1e-5
    assert adjoint_gap(A, device) < 1e-5
    # The normal operator has no frames and no gridding.
    assert rel(A.N(x), A.H(A(x))) < 1e-5
    assert "1 fused kernel" in A.N.plan(device)
    with mr.memory(slab=1):
        assert rel(A(x), want) < 1e-5
        assert rel(A.H(want), A.N(x)) < 1e-5


def test_non_cartesian_sense_is_the_product_and_mistakes_are_named():
    maps, traj = cplx(2, 8, 8), radial(5, 16, 8)
    x = cplx(8, 8, seed=3)
    A = mr.Sense(maps, traj=traj)
    assert rel(A(x), mr.NUFFT(traj, (2, 8, 8))(maps * x)) < 1e-6
    basis = torch.ones(2, 3)
    for bad, match in [
        (dict(traj=traj, mask=torch.ones(8, 8)), "not a mask"),
        (dict(weights=torch.ones(5, 16)), "only for a trajectory"),
        (dict(tolerance=1e-4), "only for a trajectory"),
        (dict(image_shape=(8, 9)), "do not cover"),
        (dict(basis=basis, image_shape=(3, 8, 8)), "2 coefficients"),
        (dict(basis=basis, traj=traj), "basis"),  # five spokes are not three frames
        (dict(traj=torch.zeros(5, 16, 3)), "3 coordinates"),
    ]:
        with pytest.raises(ValueError, match=match):
            mr.Sense(maps, **bad)


# --- priors -------------------------------------------------------------------

PRIORS = {
    "l1": (mr.priors.L1(0.3), (6, 16, 16)),
    "joint l1": (mr.priors.L1(0.3, joint_axes=0), (6, 16, 16)),
    "l2": (mr.priors.L2(0.3), (6, 16, 16)),
    "wavelet": (
        mr.priors.Wavelet((-2, -1), 0.3, randshift=False, edges="periodic"),
        (6, 16, 16),
    ),
    "joint wavelet": (
        mr.priors.Wavelet((-2, -1), 0.3, 0, family="haar", randshift=False),
        (6, 16, 16),
    ),
    "low rank": (
        mr.priors.LocallyLowRank((-2, -1), 0.3, randshift=False),
        (6, 16, 16),
    ),
    "low rank per slice": (
        mr.priors.LocallyLowRank((2, 3), 0.3, joint_axes=0, block=4, randshift=False),
        (6, 2, 16, 16),
    ),
    "low rank, tall": (
        mr.priors.LocallyLowRank((-1,), 0.3, block=2, randshift=False),
        (6, 16),
    ),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", PRIORS)
def test_prox_minimises_its_objective(device, name):
    """The prox is the minimiser of a strongly convex function: no small
    move away from it may lower the value."""
    prior, shape = PRIORS[name]
    v, step = cplx(*shape).to(device), 0.7

    def objective(z):
        gap = (z - v).to(torch.complex128)
        return float(prior(z)) + float(gap.norm() ** 2) / (2 * step)

    z = prior.prox(v.clone(), step)
    best = objective(z)
    assert best < objective(v) and best < objective(torch.zeros_like(v))
    for seed in range(6):
        d = cplx(*shape, seed=20 + seed).to(device)
        for size in (1e-1, -1e-1):
            assert objective(z + size * d) > best
    for towards in (v, torch.zeros_like(v)):
        assert objective(z + 0.05 * (towards - z)) > best * (1 - 1e-6)


def test_low_rank_threshold_matches_the_singular_value_decomposition():
    x = cplx(5, 8, 8)
    out = mr.low_rank_threshold(x, 1.5, block=8)
    u, s, vh = torch.linalg.svd(x.reshape(5, 64), full_matrices=False)
    want = (u * (s - 1.5).clamp(min=0)) @ vh
    assert rel(out.reshape(5, 64), want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_low_rank_threshold_in_groups_of_blocks(device, monkeypatch):
    x = cplx(5, 32, 24).to(device)
    before = x.clone()
    monkeypatch.setattr("mrlang._priors._COMPILED_UP_TO", {})
    whole = mr.low_rank_threshold(x, 1.5, block=8)
    monkeypatch.setattr("mrlang._priors._BLOCKS_AT_ONCE", 5)  # 12 blocks: 5, 5, 2
    assert rel(mr.low_rank_threshold(x, 1.5, block=8), whole) < 1e-6
    one = cplx(5, 64).to(device)  # a single block, cut without a copy
    kept = one.clone()
    mr.low_rank_threshold(one, 1.5, block=64, axes=(-1,))
    assert torch.equal(x, before) and torch.equal(one, kept)
    y = x.clone().requires_grad_()
    mr.low_rank_threshold(y, 1.5, block=8).abs().sum().backward()
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape, axes, joint, block",
    [
        ((5, 32, 24), (-2, -1), None, 8),
        ((1, 16, 16), (-2, -1), None, 8),
        ((2, 3, 8, 12, 4), (-3, -2, -1), (1,), 4),  # one axis independent
        ((16, 24, 7), (0, 1), None, 4),  # the joint axis last
        ((60, 8, 12), (-2, -1), None, 2),  # more frames than voxels
        ((47, 16, 24), (-2, -1), None, 8),  # odd, near the largest
        ((3, 4, 8, 8), (-2, -1), (0, 1), 8),  # two joint axes
        ((6, 40), (-1,), None, 8),
    ],
)
def test_compiled_low_rank_matches_eigh(device, shape, axes, joint, block, monkeypatch):
    from mrlang import _priors

    if _priors.low_rank_library(device) is None:
        pytest.skip("the module is not built: tools/build_modules.py")
    monkeypatch.setattr(_priors, "_COMPILED_UP_TO", {"cpu": 48, "cuda": 48})
    x = cplx(*shape).to(device)
    x[..., : shape[-1] // 2] *= 30  # singular values far apart
    shifts = [3, 1, 2][: len(axes)]
    back = [-s for s in shifts]
    for t in (0.0001, 2.0, 60.0, 1e4):
        rolled = torch.roll(x, back, axes).to(torch.complex128)
        want = mr.low_rank_threshold(rolled, t, block, axes, joint)
        want = torch.roll(want, shifts, axes)
        out = x.clone()
        assert _priors._shrink_in_place(out, t, block, axes, joint, shifts)
        assert float((out - want).norm() / x.norm()) < 5e-6
    shared = x[:1].expand(16, *shape[1:])  # entries share memory: refused
    assert not _priors._shrink_in_place(shared, 1.0, block, axes, joint)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [1, 2, 3, 7, 16, 31, 48])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e8])
def test_low_rank_of_hard_matrices(device, k, scale, monkeypatch):
    """Equal and zero singular values, one entry, and units of any size."""
    from mrlang import _priors

    if _priors.low_rank_library(device) is None:
        pytest.skip("the module is not built: tools/build_modules.py")
    monkeypatch.setattr(_priors, "_COMPILED_UP_TO", {"cpu": 48, "cuda": 48})
    x = torch.zeros(k, 8, 32, dtype=torch.complex64)
    x[:, :, :8] = torch.linalg.qr(cplx(64, k))[0].mT.reshape(k, 8, 8)  # all equal
    x[0, :, 8:16] = 1  # one, the others zero
    x[:, 0, 16] = 1  # a single voxel
    x[:, :, 24:] = cplx(k, 1, 1) * cplx(1, 8, 8) + 1e-3 * cplx(k, 8, 8)
    x = scale * x.to(device)
    want = mr.low_rank_threshold(x.to(torch.complex128), 0.3 * scale, 8, (-2, -1))
    out = x.clone()
    assert _priors._shrink_in_place(out, 0.3 * scale, 8, (-2, -1), None)
    assert float((out - want).abs().max() / x.abs().max()) < 5e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape, axes, block",
    [
        ((3, 14, 11), (1, 2), (5, 4)),
        ((3, 14, 11), (1, 2), (8, 8)),
        ((2, 9, 11, 7), (1, 2, 3), (4, 3, 2)),
        ((20, 7, 5), (1, 2), (2, 2)),  # more frames than voxels
        ((4, 23), (1,), (5,)),
        ((3, 7, 6), (1, 2), (5, 5)),  # two blocks an axis
        ((3, 200, 13), (1, 2), (8, 8)),
    ],
)
def test_low_rank_blocks_that_do_not_divide_the_image(device, shape, axes, block):
    """In place, against a copy that goes on from its beginning, for every shift."""
    from mrlang import _priors

    prior = mr.priors.LocallyLowRank(axes, 1.0, block=block, scaled=False)
    x, g = cplx(*shape).to(device), cplx(*shape, seed=1).to(device)
    sizes = [-(-shape[a] // b) * b for a, b in zip(axes, block, strict=True)]
    t = 0.4 * (shape[0] ** 0.5 + math.prod(block) ** 0.5)
    meets_itself = block in ((8, 8), (5, 5)) and shape != (3, 200, 13)
    assert (prior._table(shape, device) is None) == meets_itself
    for shift in range(0, max(block)):
        shifts = [(shift + d) % b for d, b in enumerate(block)]
        prior._shifts = lambda *_, shifts=shifts: shifts
        leaf = x.to(torch.complex128).requires_grad_()
        moved = torch.roll(prior._extended(leaf, sizes), shifts, axes)
        want = _priors.low_rank_threshold(moved, t, block, axes)
        want = torch.roll(want, [-s for s in shifts], axes)
        want = want[tuple(slice(n) for n in shape)]
        slope = torch.autograd.grad(want, leaf, g.to(want))[0]
        out = prior.prox(x.clone(), t)
        assert 0.05 < float(out.norm() / x.norm()) < 0.95
        assert rel(out, want.detach()) < 2e-6
        leaf = x.clone().requires_grad_()
        out = prior.prox(leaf, t)
        assert rel(out.detach(), want.detach()) < 2e-6
        assert rel(torch.autograd.grad(out, leaf, g)[0], slope) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_overlapping_low_rank_blocks(device, monkeypatch):
    """The compiled mean over all grids, the same in PyTorch, and in a solver."""
    make = dict(block=4, overlapping=True)
    for shape in ((5, 16, 24), (2, 3, 13, 9)):
        prior = mr.priors.LocallyLowRank((-2, -1), 0.4, (-3,), **make)
        x = cplx(*shape).to(device)
        out = prior.prox(x.clone(), 0.5)
        with torch.enable_grad():
            leaf = x.clone().requires_grad_()
            want = prior.prox(leaf, 0.5)
        assert rel(out, want.detach()) < 5e-6
        assert 0.05 < float(out.norm() / x.norm()) < 0.95
    prior = mr.priors.LocallyLowRank((-2, -1), 0.1, **make)
    A = mr.Sense(cplx(4, 16, 24).to(device), (5, 16, 24))
    b = A.H(A(cplx(5, 16, 24, seed=1).to(device)))
    a = mr.fista(A.N, b, prior, iters=8), mr.admm(A.N, b, prior, iters=5)
    assert "calls Python" not in mr.solver_plan(A.N, [prior], b)
    monkeypatch.setattr("mrlang._native.library", lambda *_: None)
    c = mr.fista(A.N, b, prior, iters=8), mr.admm(A.N, b, prior, iters=5)
    assert rel(a[0], c[0]) < 1e-5 and rel(a[1], c[1]) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape, axes, joint, block",
    [
        ((4, 12, 10, 14), (1, 2, 3), None, (4, 5, 7)),
        ((2, 3, 12, 16), (2, 3), (1,), (4, 8)),  # an independent axis goes in between
        ((2, 5, 6, 8, 3, 3), (1, 2, 3), (0, 4), (5, 3, 2)),
        ((3, 7, 2, 24), (3,), (0,), 6),
        ((12, 10, 3, 2), (0, 1), (2,), (3, 5)),  # the joint axis inside
        ((20, 16, 16), (1, 2), None, 4),  # more frames than voxels: grid by grid
        ((2, 128, 48), (1, 2), None, 8),  # more planes than are held at once
    ],
)
def test_all_blocks_of_a_voxel_together(device, shape, axes, joint, block):
    """Against one grid after another, by `eigh` in double precision."""
    x = cplx(*shape).to(device)
    x[..., : shape[-1] // 2] *= 5
    options = dict(block=block, overlapping=True, scaled=False)
    prior = mr.priors.LocallyLowRank(axes, 1.0, joint, **options)
    assert prior._table(shape, device) is not None
    for t in (0.01, 3.0, 30.0):
        want = prior.prox(x.to(torch.complex128), t)
        assert float((prior.prox(x.clone(), t) - want).norm() / x.norm()) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape, axes, joint, options",
    [
        ((3, 16, 24), (1, 2), None, dict(block=4)),
        ((20, 8, 8), (1, 2), None, dict(block=4)),  # more frames than voxels
        ((1, 16, 8), (1, 2), None, dict(block=4)),
        ((12, 16, 16), (1, 2), None, dict(block=8)),
        ((3, 16, 24), (1, 2), None, dict(block=4, overlapping=True)),
        ((2, 3, 12, 8, 6), (2, 3, 4), (1,), dict(block=(4, 2, 3), overlapping=True)),
        ((9, 12, 40), (1, 2), None, dict(block=(4, 5), overlapping=True)),
        # rows long enough for the card's wider blocks
        ((3, 6, 400), (1, 2), None, dict(block=(4, 5), overlapping=True)),
        ((20, 8, 8), (1, 2), None, dict(block=2, overlapping=True)),
    ],
)
def test_compiled_low_rank_gradients(device, shape, axes, joint, options):
    """Against the formula with `eigh` in double precision, also where singular
    values vanish or are equal."""
    g = cplx(*shape, seed=1).to(device)
    alike = torch.zeros(shape, dtype=torch.complex64, device=device)
    for i in range(shape[-1]):  # orthogonal rows of one length
        alike[i % shape[0], ..., i] = 2.0
    for x in (cplx(*shape).to(device), alike):
        x[..., : shape[-1] // 2] = 0.0
        for t in (0.5, 2.0):
            found = []
            for dtype in (torch.complex64, torch.complex128):
                make = dict(scaled=False, seed=3, **options)
                prior = mr.priors.LocallyLowRank(axes, 1.0, joint, **make)
                leaf = x.to(dtype).requires_grad_()
                step = torch.tensor(t, dtype=torch.float64, requires_grad=True)
                out = prior.prox(leaf, step)
                compiled = type(out.grad_fn).__name__.startswith("_LowRankStep")
                assert compiled == (dtype == torch.complex64)
                found.append((out.detach(), *torch.autograd.grad(out, (leaf, step), g.to(dtype))))  # fmt: skip # noqa: E501
            (out, slope, along), (want, slope_, along_) = found
            assert float(((out - want).norm() / x.norm()).detach()) < 1e-6
            assert float((slope - slope_).norm() / g.norm()) < 2e-6
            assert abs(float(along - along_)) < 1e-5 * (1 + abs(float(along_)))


@pytest.mark.parametrize("device", DEVICES)
def test_low_rank_windows(device):
    """Each voxel from the block that has it in its window, as in riesling."""
    x = cplx(3, 12, 9).to(device)
    b, w, t = 5, 3, 1.5
    make = dict(block=b, window=w, scaled=False)
    want = torch.zeros_like(x)
    for i in range(0, 12, w):
        for j in range(0, 9, w):
            rows = (torch.arange(b, device=device) + i - 1) % 12
            columns = (torch.arange(b, device=device) + j - 1) % 9
            u, s, vh = torch.linalg.svd(
                x[:, rows][:, :, columns].reshape(3, -1), full_matrices=False
            )
            out = ((u * (s - t).clamp(min=0)) @ vh).reshape(3, b, b)
            want[:, i : i + w, j : j + w] = out[:, 1 : 1 + w, 1 : 1 + w]
    prior = mr.priors.LocallyLowRank((1, 2), 1.0, randshift=False, **make)
    assert rel(prior.prox(x.clone(), t), want) < 1e-6
    leaf = x.clone().requires_grad_()
    assert rel(prior.prox(leaf, t).detach(), want) < 1e-6  # by eigh
    # Random shifts, in Python and in a compiled solver.
    make["randshift"] = True
    a, c = (mr.priors.LocallyLowRank((1, 2), 0.2, seed=4, **make) for _ in range(2))
    A = mr.Sense(cplx(4, 12, 9).to(device), (3, 12, 9))
    y = A.H(A(x))
    assert "calls Python" not in mr.solver_plan(A.N, [a], y)
    out = mr.fista(A.N, y, a, iters=6)
    again = mr.fista(A.N, y.to(torch.complex64), mr.priors.Successive(c), iters=6)
    assert rel(out, again) < 1e-5
    with pytest.raises(ValueError):
        mr.priors.LocallyLowRank((1, 2), 1.0, window=3, overlapping=True)
    with pytest.raises(ValueError):
        mr.priors.LocallyLowRank((1, 2), 1.0, block=(4, 4, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_low_rank_threshold_workspace_does_not_grow_with_the_image(monkeypatch):
    monkeypatch.setattr("mrlang._priors._COMPILED_UP_TO", {})

    def extra(n):
        x = torch.randn(5, n, n, dtype=torch.complex64, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        mr.low_rank_threshold(x, 1.5, block=8)
        peak = torch.cuda.max_memory_allocated() - start
        return peak - 3 * x.numel() * 8  # beyond a few images

    assert extra(512) < 1.2 * extra(128)  # 4096 blocks, and 256


def test_random_shifts_change_the_grid_and_keep_the_image_in_place():
    x = cplx(4, 16, 16)
    for prior in (
        mr.priors.Wavelet((-2, -1), 1e-6),
        mr.priors.LocallyLowRank((-2, -1), 1e-6),
    ):
        assert rel(prior.prox(x.clone(), 1.0), x) < 1e-4
    strong = mr.priors.Wavelet((-2, -1), 0.5)
    outs = [strong.prox(x.clone(), 1.0) for _ in range(4)]
    assert any(rel(o, outs[0]) > 1e-2 for o in outs[1:])


@pytest.mark.parametrize("device", DEVICES)
def test_solvers_take_priors(device):
    g = torch.Generator().manual_seed(71)
    truth = torch.zeros(32, 32)
    truth[6:20, 8:26] = 1.0
    truth[12:28, 4:14] += 0.5
    truth = truth.to(torch.complex64).to(device)
    mask = (torch.rand(32, 32, generator=g) < 0.4).float()
    mask[12:20, 12:20] = 1.0
    A = mr.Sense(cplx(1, 32, 32).to(device) * 0 + 1, mask=mask.to(device))
    b = A.H(A(truth))
    start = rel(b, truth)
    W = mr.priors.Wavelet((-2, -1), 0.02, family="haar")
    TV = mr.priors.TotalVariation((-2, -1), 0.01)
    assert rel(mr.fista(A.N, b, W, step=1.0, iters=100), truth) < 0.6 * start
    assert rel(mr.admm(A.N, b, TV, rho=0.5, iters=80), truth) < 0.05
    both = mr.admm(A.N, b, [TV, mr.priors.NonNegative()], rho=0.5, iters=80)
    assert rel(both, truth) < 0.05
    with pytest.raises(ValueError, match="mr.admm"):
        mr.fista(A.N, b, TV)
    # An L2 prior is Tikhonov regularisation, which CG solves too.
    ridge = mr.admm(A.N, b, mr.priors.L2(0.1), rho=0.1, iters=150, cg_tol=1e-5)
    assert rel(ridge, mr.cg(A.N, b, lam=0.1, iters=60)) < 1e-3
    # A denoiser in place of a prox, and a prior of one's own.
    calls = []

    def denoiser(x, sigma):
        calls.append(sigma)
        return mr.soft_threshold(x, 0.0)

    with torch.no_grad():
        mr.fista(A.N, b, mr.priors.ImplicitPrior(denoiser, 0.05), step=1.0, iters=3)
    assert calls == [0.05] * 3


def test_admm_agrees_with_fista_on_the_same_problem():
    A = mr.Sense(cplx(3, 16, 16), mask=torch.ones(16, 16))
    b = A.H(A(cplx(16, 16, seed=4)))
    W = mr.priors.Wavelet((-2, -1), 0.5, randshift=False, edges="periodic")
    x1 = mr.fista(A.N, b, W, iters=400)
    x2 = mr.admm(A.N, b, W, rho=2.0, iters=150, cg_tol=1e-5)
    assert rel(x1, x2) < 1e-3


def test_priors_print_what_they_are():
    text = repr(mr.priors.Wavelet((-2, -1), 0.01))
    assert text.startswith("Wavelet(axes=(-2, -1), weight=0.01") and "_" not in text


def test_solver_options():
    A = mr.Sense(cplx(3, 16, 16), mask=torch.ones(16, 16))
    b = A.H(A(cplx(16, 16, seed=4)))
    seen, steps = [], []

    def prox(v, step):
        steps.append(step)
        return mr.soft_threshold(v, 0.0)

    # The tolerance ends the run early, at an image that satisfies it.
    x = mr.fista(A.N, b, prox, iters=500, tol=1e-3, monitor=lambda i, x: seen.append(i))
    assert 5 <= len(seen) < 400
    assert rel(A.N(x), b) < 2e-3
    # Continuation: BART's exp(log(c) i / n), and the last factor used twice.
    steps.clear()
    with torch.no_grad():  # with gradients, once more: does it depend on something?
        mr.fista(A.N, b, prox, step=0.5, iters=4, continuation=0.1)
    want = [0.5 * 0.1 ** (i / 4) for i in (1, 2, 3, 3)]
    assert steps == pytest.approx(want)
    # Nothing to solve, and nothing that can be solved.
    zero, L1 = torch.zeros_like(b), mr.priors.L1(0.1)
    for solve in (mr.fista, mr.admm):
        assert solve(A.N, zero, L1).norm() == 0
        with pytest.raises(ValueError, match="infinite or undefined"):
            solve(A.N, b * float("nan"), L1)
    for bad in (
        {"rho": 0.0},
        {"hogwild": True, "dynamic_rho": True},
        {"rho": (1.0, 2.0), "hogwild": True},
        {"dynamic_tau": True},
    ):
        with pytest.raises(ValueError):
            mr.admm(A.N, b, L1, **bad)
    with pytest.raises(ValueError, match="continuation"):
        mr.fista(A.N, b, L1, continuation=0.0)


@pytest.mark.parametrize("n", [16, 38])
@pytest.mark.parametrize(
    "case", ["plain", "basis", "sets", "phase", "stack", "sparse stack"]
)
def test_frequency_sets_and_zero_filling_agree_in_two_dimensions(case, n):
    """What the cost model takes by itself on the CPU, against the frequency
    sets, also at a length with a large prime factor (38 = 2 * 19)."""
    g = torch.Generator().manual_seed(4)
    c = torch.complex64
    traj = (torch.rand(6, 700, 2, generator=g) - 0.5) * n
    maps, more, image = torch.randn(3, n, n, dtype=c, generator=g), {}, None
    if case == "basis":
        more["basis"] = torch.randn(3, 6, generator=g)
    elif case in ("sets", "phase"):
        maps = torch.randn(2, 3, n, n, dtype=c, generator=g)
        turns = torch.rand(2, 6, generator=g) * 6
        if case == "phase":
            more["slice_phase"] = torch.polar(torch.ones(2, 6), turns)
        else:
            more["sets"] = True
    elif "stack" in case:
        maps = torch.randn(3, 8, n, n, dtype=c, generator=g)
        kz = torch.arange(-4, 4, 2 if case == "sparse stack" else 1).float()
        flat = traj.reshape(-1, 2)
        traj = torch.cat(
            [
                flat.expand(len(kz), -1, -1),
                kz[:, None, None].expand(-1, len(flat), 1),
            ],
            -1,
        )
    N = mr.Sense(maps, image, traj=traj, tolerance=1e-6, **more).N
    sets = mr.Sense(maps, image, traj=traj, tolerance=1e-6, toeplitz="sets", **more).N
    x = torch.randn(N.ishape, dtype=c, generator=g)
    want = sets(x)
    assert (N(x) - want).norm() < 2e-5 * want.norm()
    assert "FFTs by" in N.plan()


def test_segments_of_a_wave_go_a_coil_at_a_time(tmp_path):
    """The segments end at the samples, the coils go all the way: slabs are
    of coils, each through the kernel of the whole operator."""
    from mrlang import _stream

    nz, ny, nx, readout, coils = 8, 12, 16, 48, 3
    psf = mr.wave_psf(readout, (nz, ny), 4.0, 18000.0, 8, 5.0, 0.1)
    E = mr.Wave(cplx(coils, nz, ny, nx), readout, psf)
    fields = cplx(4, readout), cplx(4, nz, ny, nx)
    E = mr.Segmented(E, *fields, form="basis")
    split = _stream.find_split(E.N)
    assert (split.count, split.pre, split.post, split.summed) == (coils, [], [], True)
    x = cplx(nz, ny, nx)
    whole = E.N(x)
    with mr.memory(slab=1):
        parts = E.N(x)
    assert (parts - whole).norm() < 1e-6 * whole.norm()


@pytest.mark.parametrize(
    "what", ["sets", "phase", "basis", "trajectory", "frames", "model"]
)
def test_a_matrix_across_the_coils_goes_a_coil_at_a_time(what):
    """Slices excited together have (coils, slices) maps, a matrix that makes
    the coils' axis: a slab of coils is some of its rows, so that this fits
    where all coils at once do not."""
    from mrlang import _stream

    torch.manual_seed(0)
    slices, coils, frames, n = 3, 6, 5, (8, 10)
    maps = cplx(slices, coils, *n)
    if what == "sets":
        A, count = mr.Sense(maps, mask=torch.rand(*n).round(), sets=True), coils
    elif what == "phase":  # one coil axis from the slices to the samples
        phase = torch.polar(torch.ones(slices, 8, 1), torch.rand(slices, 8, 1))
        given = {"mask": torch.rand(*n).round(), "slice_phase": phase}
        A, count = mr.Sense(maps, **given), coils
    elif what == "basis":
        given = {"mask": torch.rand(frames, *n).round(), "basis": cplx(2, frames)}
        A, count = mr.Sense(maps, sets=True, **given), coils
    elif what == "trajectory":
        traj = 8 * torch.rand(200, 2) - 4
        A, count = mr.Sense(maps, traj=traj, sets=True), coils
    elif what == "frames":  # a signal model before a transform of each frame
        F = mr.FFT((frames, *n), axes=(1, 2))
        S = mr.Sampling(torch.rand(frames, *n).round())
        A, count = S @ F @ mr.Mix(cplx(frames, 2, *n), (2, *n), axis=0), frames
    else:  # and before the coils, whose slabs it stays out of
        E = mr.Sense(maps[0], (frames, *n), mask=torch.rand(frames, *n).round())
        A, count = E @ mr.Mix(cplx(frames, 2, *n), (2, *n), axis=0), coils
    split = _stream.find_split(A.N)
    assert (split.count, split.summed) == (count, True)
    assert len(split.pre) == len(split.post) == int(what == "model")
    assert _stream.find_split(A.H).count == _stream.find_split(A).count == count
    for op in (A, A.H, A.N):
        x = cplx(*op.ishape)
        whole = op(x)
        for slab in (1, 4):
            with mr.memory(slab=slab):
                parts = op(x)
            assert (parts - whole).norm() < 2e-6 * whole.norm()


@pytest.mark.parametrize("what", ["mask", "trajectory", "kernels", "sum"])
def test_a_sum_over_the_coils_goes_a_coil_at_a_time(what):
    """Segments one by one are a sum whose terms all make the coils' axis: a
    slab of it is the sum of the terms' slabs, so that the samples of all
    coils are never there between ``A`` and ``A.H``."""
    from mrlang import _stream

    torch.manual_seed(0)
    coils, n = 6, (8, 10)
    maps, mask = cplx(coils, *n), torch.rand(*n).round()
    readout = n[-1]
    if what == "trajectory":
        readout = 200
        E = mr.Sense(maps, traj=8 * torch.rand(readout, 2) - 4)
    elif what == "kernels":
        E = mr.Sense(cplx(coils, 4, 4), n, mask=mask, kernels=True)
    else:
        E = mr.Sense(maps, mask=mask)
    if what == "sum":
        A = 2j * E + 0.5 * E @ mr.Diagonal(cplx(*n)) + E
    else:
        A = mr.Segmented(E, cplx(3, readout), cplx(3, *n), form="chains")
    for op in (A, A.H, A.N):
        split = _stream.find_split(op)
        assert split.count == coils and not split.pre and not split.post
        x = cplx(*op.ishape)
        with mr.memory(slab=coils):
            whole = op(x)
        for slab in (1, 4):
            with mr.memory(slab=slab):
                parts = op(x)
            assert (parts - whole).norm() < 2e-6 * whole.norm()
    # Sums that keep the axis, or make it, sum it and make it again, do not.
    assert _stream.find_split(A.N + 0.1 * mr.Identity(n)) is None
    assert _stream.find_split(E @ E.H @ E + E) is None


@pytest.mark.parametrize("device", DEVICES)
def test_the_function_stays_exact_where_asked(device):
    """A function this large is rounded to bfloat16 by itself.  The operators have
    the same samples, so they would share one function if its type did not count."""
    n, frames = 48, 6
    traj = (
        torch.rand(frames, 500, 3, generator=torch.Generator().manual_seed(1)) - 0.5
    ) * n
    basis = torch.linalg.qr(torch.randn(frames, 4))[0].T.contiguous().to(device)
    maps, held = cplx(2, n, n, n).to(device), []  # shared as long as it is held

    def function(**how):
        A = mr.Sense(maps, traj=traj.to(device), basis=basis, toeplitz=True, **how)
        held.append(A.N)
        (w,) = (f.weights for f in held[-1]._factors() if type(f) is mr.Mix)
        return w

    rounded = function()
    exact = function(toeplitz_storage=torch.float32)
    assert (rounded.dtype, exact.dtype) == (torch.bfloat16, torch.float32)
    assert 1e-4 < rel(rounded.float(), exact) < 4e-3  # one rounding, 2^-9 at most
    assert function(toeplitz_storage=torch.bfloat16).dtype == torch.bfloat16

    x = cplx(4, n, n, n, seed=2).to(device)
    given = dict(traj=traj.to(device), basis=basis, toeplitz=True)
    whole = mr.Sense(maps, **given, toeplitz_storage=torch.float32)
    phased = mr.Sense(
        maps, **given, toeplitz_storage=torch.float32, phase=torch.ones_like(x)
    )
    real = x.real.contiguous()
    assert rel(phased.N(real), whole.N(real.to(x.dtype)).real) < 1e-6


def test_the_type_of_the_function_is_checked():
    maps, traj = cplx(2, 8, 8), torch.zeros(5, 2)
    with pytest.raises(ValueError, match="only for a trajectory"):
        mr.Sense(maps, toeplitz_storage=torch.float32)
    with pytest.raises(ValueError, match="float32 or torch.bfloat16"):
        mr.Sense(maps, traj=traj, toeplitz_storage=torch.float16)
