"""``tools.nlinv``: the coils as k-space kernels from the data alone."""

import math
import subprocess
import sys

import mrlang as mr
import pytest
import torch
from mrlang import tools

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


def _measured(n, coils, seed=1):
    """An object, smooth maps with their root sum of squares, and k-space."""
    g = torch.Generator().manual_seed(seed)
    small = torch.randn(coils, *(3,) * len(n), dtype=torch.complex64, generator=g)
    small *= 0.3
    small[(slice(None), *(1,) * len(n))] += 2
    maps = mr.kernels_to_maps(small, n, oversampling=2.0)
    maps = maps / maps.abs().square().sum(0).max().sqrt()
    r = torch.stack(
        torch.meshgrid(*[torch.linspace(-1, 1, m) for m in n], indexing="ij")
    )
    image = (r.square().sum(0) < 0.8).float() + (r.square().sum(0) < 0.2)
    axes = tuple(range(1, 1 + len(n)))
    k = mr.FFT((coils, *n), axes=axes)(maps * image)
    return image, maps, k


def _exact(y, forward, n, coils, a, oversampling, iters):
    """The same steps in double precision with dense matrices: the unknowns
    are the image and all of the coils' weighted samples on the wide grid.
    The linear solves stop where BART's do, which is part of the answer: exact
    ones would take the image and the coils to zero in turns."""
    wide = [round(oversampling * m) for m in n]
    grids = [(torch.arange(w).double() - w // 2) for w in wide]
    k = torch.stack(torch.meshgrid(*grids, indexing="ij")).flatten(1)
    # BART scales the frequencies to the grid: |k|^2 of cycles per pixel.
    size = torch.tensor(wide).double()[:, None]
    w = (1 + a * (k / size).square().sum(0)) ** -16.0
    r = torch.stack(
        torch.meshgrid(*[torch.arange(m).double() - m // 2 for m in n], indexing="ij")
    ).flatten(1)
    W = torch.exp(2j * math.pi * (r.T @ (k / size))) / math.sqrt(math.prod(wide)) * w
    keep = w > 1e-8
    W, voxels, unknowns = W[:, keep], r.shape[1], int(keep.sum())
    rho = torch.ones(voxels, dtype=torch.complex128)
    c = torch.zeros(coils, unknowns, dtype=torch.complex128)
    alpha = 1.0
    for _ in range(iters):
        S = c @ W.T
        rows, left = [], []
        for i in range(coils):
            J = torch.zeros(voxels, voxels + coils * unknowns, dtype=torch.complex128)
            J[:, :voxels] = torch.diag(S[i])
            J[:, voxels + i * unknowns : voxels + (i + 1) * unknowns] = rho[:, None] * W
            rows.append(forward @ J)
            left.append(y[i] - forward @ (rho * S[i]))
        J, res = torch.cat(rows), torch.cat(left)
        x = torch.cat([rho, c.flatten()])
        N, b = J.mH @ J, J.mH @ res - alpha * x
        d, r, p = torch.zeros_like(b), b.clone(), b.clone()
        while r.norm() > 0.1 * b.norm() or not d.any():
            q, size = N @ p + alpha * p, r.norm() ** 2
            step = size / torch.vdot(p, q).real
            d, r = d + step * p, r - step * q
            p = r + r.norm() ** 2 / size * p
        x = x + d
        rho, c, alpha = x[:voxels], x[voxels:].reshape(coils, -1), alpha / 2
    S = c @ W.T
    return rho.reshape(n), S.reshape(coils, *n)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("radial", [False, True])
def test_against_dense_steps(radial, device):
    """The same numbers as exact Gauss-Newton steps on dense matrices."""
    n, coils = (10, 12), 3
    image, maps, _ = _measured(n, coils)
    grid = torch.meshgrid(*[torch.arange(m) - m // 2 for m in n], indexing="ij")
    k = torch.stack(grid, -1).reshape(-1, 2).float()
    if radial:
        g = torch.Generator().manual_seed(2)
        k = (torch.rand(150, 2, generator=g) - 0.5) * torch.tensor(n)
    E = torch.exp(
        -2j
        * math.pi
        * (
            (k.double() / torch.tensor(n))
            @ torch.stack([x.flatten().double() for x in grid])
        )
    ) / math.sqrt(math.prod(n))
    data = (maps * image).to(torch.complex128).reshape(coils, -1) @ E.T
    seen = (data @ E.conj()).norm() if radial else data.norm()
    over = 2.0 if radial else 1.0
    want, S = _exact(data * 100 / seen, E, n, coils, 220.0, over, 8)
    rss = S.abs().square().sum(0).sqrt()
    # A trajectory names the last axis of the image first, as BART's.
    given = {"traj": k.flip(-1).to(device)} if radial else {}
    data = data.to(torch.complex64).reshape(coils, *([-1] if radial else n))
    whole = dict(size=None, radius=None)
    f = tools.nlinv(data.to(device), n, **given, **whole)
    assert f.oversampling == over
    limit = 3e-3 if radial else 2e-4
    got = f.maps().cpu()
    assert (got - S / rss).norm() <= limit * got.norm()
    want = want * rss * seen / 100
    # 150 samples for 120 voxels: the transform's 1e-3 shows in the image.
    limit = 2e-2 if radial else 2e-4
    assert (f.image.cpu() - want).norm() <= limit * want.norm()


@pytest.mark.parametrize("n", [(48, 40), (32, 36, 30)])
def test_the_kernels_go_to_sense(n):
    """From the middle of k-space to maps of the whole image: the truth's,
    and in ``Sense`` the kernels do what their maps written out do."""
    image, maps, y = _measured(n, 6)
    f = tools.nlinv(y, n, size=16, iters=20)
    assert f.kernels.numel() < f.maps().numel() / 4
    inside = image > 0
    found, true = f.maps()[:, inside], maps[:, inside]
    true = true / true.norm(dim=0)
    turn = (found.conj() * true).sum(0)  # a phase the data cannot tell
    assert (found * turn / turn.abs() - true).norm() <= (
        0.05 if len(n) == 2 else 0.2
    ) * true.norm()
    mask = (torch.rand(n, generator=torch.Generator().manual_seed(4)) < 0.6).float()
    A, B = mr.Sense(f.coils(), mask=mask), mr.Sense(f.maps(), mask=mask)
    x = torch.randn(n, dtype=torch.complex64)
    z = B(x)
    assert (A(x) - z).norm() <= 1e-5 * z.norm()
    assert (A.H(z) - B.H(z)).norm() <= 1e-5 * B.H(z).norm()
    assert (A.N(x) - B.N(x)).norm() <= 1e-5 * B.N(x).norm()
    rss = f.maps(normalized=False).abs().square().sum(0).sqrt()
    assert (f.rss() - rss).norm() <= 1e-5 * rss.norm()


@pytest.mark.parametrize("device", DEVICES)
def test_gridding_does_not_show(device, monkeypatch):
    """After as many steps as volumes take, the answer is that of a better
    transform, also where there is no object."""
    n, coils, rng = (16, 16, 16), 6, torch.Generator().manual_seed(3)
    image, maps, _ = _measured(n, coils)
    way = torch.nn.functional.normalize(torch.randn(500, 3, generator=rng), dim=-1)
    k = (way[:, None] * (torch.arange(32) / 2 - 8)[:, None]).reshape(-1, 3)
    best = dict(tolerance=1e-6, upsampling=2.0)
    y = mr.NUFFT(k, (coils, *n), **best)(maps * image)
    noise = torch.randn(y.shape, dtype=y.dtype, generator=rng)
    y += 0.01 * y.abs().square().mean().sqrt() * noise
    how = dict(size=None, radius=None, iters=14)
    got = tools.nlinv(y.to(device), n, k.to(device), **how)
    make = tools.DynamicNUFFT
    monkeypatch.setattr(tools, "DynamicNUFFT", lambda k, s, **_: make(k, s, **best))
    want = tools.nlinv(y, n, k, **how)
    off = (got.image.cpu() - want.image).norm() / want.image.norm()
    assert off < 0.01


def test_nothing_measured_is_an_error():
    with pytest.raises(ValueError, match="no data"):
        tools.nlinv(torch.zeros(2, 16, 16, dtype=torch.complex64), (16, 16))


def test_hard_systems_keep_their_digits():
    """Four steps of conjugate gradients on eigenvalues from 1 to 1e4: with the
    scalars summed in single precision over thousands of entries they were 15 %
    off, and coils on a full 3-D grid 20 %."""
    n = 1 << 17
    d = 10.0 ** (torch.arange(n) * 5 // n)
    b = torch.full((n,), 0.1, dtype=torch.complex64)
    got = mr.cg(mr.Diagonal(d, (n,)), b, iters=4, tol=0.0)
    x, r = torch.zeros(n, dtype=torch.complex128), b.to(torch.complex128)
    p, rs = r.clone(), r.abs().square().sum()
    for _ in range(4):
        q = d.double() * p
        step = rs / torch.vdot(p, q).real
        x, r = x + step * p, r - step * q
        new = r.abs().square().sum()
        p, rs = r + new / rs * p, new
    assert (got - x).norm() <= 1e-3 * x.norm()


def test_the_library_does_not_need_its_tools():
    code = "import sys, mrlang; m = sys.modules\n"
    code += "sys.exit('mrlang.tools' in m or 'mrlang._igrog' in m)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def _slices(n, coils, count=3):
    """Images and maps of slices excited together, equally bright."""
    each = [_measured(n, coils, seed=s + 1)[:2] for s in range(count)]
    images = torch.stack([m.roll(2 * s, -1) for s, (m, _) in enumerate(each)])
    maps = torch.stack([S for _, S in each], 1)  # (coils, slices, ny, nx)
    size = (maps * images).flatten(2).norm(dim=2).norm(dim=0)
    return images * (size[0] / size)[:, None, None], maps


def _phases(slices, partitions):
    turns = torch.arange(slices)[:, None] * torch.arange(partitions) / partitions
    return torch.polar(torch.ones(turns.shape), -2 * math.pi * turns)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("radial", [False, True])
def test_slices_told_apart_by_their_phases_are_fits_of_their_own(radial, device):
    """With every partition of the phases measured the slices do not meet, and the
    fit is that of one: for slices that are alike in the same steps, as in BART's
    tests (tests/nlinv.mk, test-nlinv-sms)."""
    n, coils, S = (24, 20), 4, 3
    image, maps, _ = _measured(n, coils)
    seen = (maps * image)[:, None].repeat(1, S, 1, 1)
    phase = _phases(S, S) / math.sqrt(S)  # as much data as of one slice
    how = dict(iters=8)
    if radial:
        angles = torch.arange(20)[:, None] * 2.399963
        r = torch.linspace(-0.5, 0.5, 48) * 20
        k = torch.stack([r * angles.cos(), r * angles.sin()], -1)
        each = [mr.NUFFT(k, (coils, *n))(seen[:, s].contiguous()) for s in range(S)]
        # All spokes under every partition of the phases.
        y = torch.einsum("sckr,sp->cpkr", torch.stack(each), phase)
        whole = k.expand(S, *k.shape).contiguous().to(device)
        given, more = {"traj": k.to(device)}, {"traj": whole}
    else:
        F = mr.FFT(seen.shape, axes=(2, 3))
        each = F(seen).unbind(1)
        y = torch.einsum("sckr,sp->cpkr", torch.stack(each), phase)
        given, more = {}, {}
        phase = phase[..., None, None]
    f = tools.nlinv(y.to(device), (S, *n), **more, slice_phase=phase, **how)
    assert f.image.shape == (S, *n) and f.maps().shape == (S, coils, *n)
    for s in range(S):
        one = tools.nlinv(each[s].contiguous().to(device), n, **given, **how)
        limit = 2e-2 if radial else 2e-3
        assert (f.maps()[s] - one.maps()).norm() <= limit * one.maps().norm()
        assert (f.image[s] - one.image).norm() <= limit * one.image.norm()
        assert torch.equal(f.of_slice(s).maps(), f.maps()[s])
    with pytest.raises(ValueError, match="sets=True"):
        f.coils()


def test_maps_of_slices_from_their_sum():
    """Three slices at once, each spoke under one of the phases: the maps go to
    ``Sense`` as its sets."""
    n, coils, S, spokes = (40, 36), 8, 3, 39
    images, maps = _slices(n, coils)
    angles = torch.arange(spokes)[:, None] * 2.399963
    r = torch.linspace(-0.5, 0.5, 80) * 40
    k = torch.stack([r * angles.cos(), r * angles.sin()], -1)
    phase = _phases(S, S)[:, torch.arange(spokes) % S]
    A = mr.Sense(maps.transpose(0, 1).contiguous(), traj=k, slice_phase=phase)
    f = tools.nlinv(A(images + 0j), (S, *n), k, slice_phase=phase, iters=12)
    found = f.maps()
    for s in range(S):
        inside = images[s] > 0
        got, true = found[s][:, inside], maps[:, s][:, inside]
        true = true / true.norm(dim=0)
        turn = (got.conj() * true).sum(0)
        assert (got * turn / turn.abs() - true).norm() <= 0.1 * true.norm(), s
    B = mr.Sense(found, traj=k, slice_phase=phase)
    x = mr.cg(B.N, B.H(A(images + 0j)), iters=30, lam=1e-3)
    rss = maps.abs().square().sum(0).sqrt()
    assert (x.abs() - images * rss).norm() <= 0.1 * (images * rss).norm()
    with pytest.raises(ValueError, match="slice_phase"):
        tools.nlinv(A(images + 0j), n, k, slice_phase=phase)
