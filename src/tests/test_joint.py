"""The Look-Locker model, coil maps estimated with it, and sparse maps."""

import mrlang as mr
import pytest
import torch

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
SPATIAL, COILS = (40, 36), 4
TIMES = 0.05 + 0.1 * torch.arange(16)


def cplx(*shape, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(device)


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def rel(a, b):
    return float((a - b).detach().norm() / b.norm())


def basis(size: int) -> torch.Tensor:
    rates = torch.logspace(-1.5, 1.5, 300)
    curves = torch.exp(-rates[:, None] * TIMES)
    curves = torch.cat([torch.ones(1, len(TIMES)), curves])
    return torch.linalg.svd(curves, full_matrices=False)[2][:size].contiguous()


def tissue(device="cpu") -> torch.Tensor:
    """R1*, Mss and M0 of a disc of two tissues."""
    ny, nx = SPATIAL
    y, x = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
    r = ((y - ny / 2) ** 2 + (x - nx / 2) ** 2).sqrt()
    inside, core = (r < 14).float(), (r < 6).float()
    maps = torch.stack([1.0 + core, 0.6 - 0.2 * core, 1.0 - 0.2 * core]) * inside
    return maps.to(torch.complex64).to(device)


def coil_maps(device="cpu") -> torch.Tensor:
    ny, nx = SPATIAL
    y, x = torch.linspace(-1, 1, ny)[:, None], torch.linspace(-1, 1, nx)
    places = [(-1.5, 0), (1.5, 0), (0, -1.5), (0, 1.5)]
    maps = [
        torch.exp(-((y - a) ** 2 + (x - b) ** 2) / 4 + 1j * (a * y + b * x) / 3)
        for a, b in places
    ]
    return torch.stack(maps).to(torch.complex64).to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [None, 4])
def test_look_locker(size, device):
    B = None if size is None else basis(size).to(device)
    M = mr.LookLocker(TIMES.to(device), SPATIAL, basis=B)
    x = cplx(3, *SPATIAL, device=device)
    x[0] = x[0].abs() + 0.2
    t = TIMES.to(device)[:, None, None]
    want = x[1] - (x[1] + x[2]) * torch.exp(-t * x[0].real)
    want = want if B is None else torch.einsum("kt,t...->k...", B.to(want.dtype), want)
    y, J = M._evaluate_and_linearize(x)
    assert rel(M(x), want) < 1e-6 and rel(y, want) < 1e-6
    d, h = cplx(3, *SPATIAL, seed=1, device=device), 1e-2
    assert rel(J(d), (M(x + h * d) - M(x - h * d)) / (2 * h)) < 1e-3
    v = cplx(*y.shape, seed=2, device=device)
    a, b = (J(d).conj() * v).sum().real, (d.conj() * J.H(v)).sum().real
    assert abs(float(a - b)) < 1e-4 * float(J(d).norm() * v.norm())


def test_t1_of_look_locker():
    maps = torch.tensor([2.0, 0.5, 1.0]).reshape(3, 1, 1).to(torch.complex64)
    M = mr.LookLocker(TIMES, (1, 1))
    assert float(M.T1(maps, delay=0.01)) == pytest.approx(1.02)
    assert float(M.T1(maps, threshold=0.6)) == 0


def test_smooth_maps_follow_bart():
    """The weights of ``noir/utils.c`` written out in double precision."""
    W = mr.SmoothMaps(2, SPATIAL, 220.0, 16.0)
    c = cplx(*W.ishape)
    ny, nx = (2 * n for n in SPATIAL)
    wide = torch.zeros(2, ny, nx, dtype=torch.complex128)
    ky, kx = torch.arange(ny) - ny // 2, torch.arange(nx) - nx // 2
    k = (ky[:, None] / ny) ** 2 + (kx / nx) ** 2
    part = (..., slice(20, 60), slice(18, 54))
    m = W.ishape[1:]
    places = [
        slice(n - w // 2, n - w // 2 + w) for n, w in zip(SPATIAL, m, strict=True)
    ]
    wide[(..., *places)] = c.to(torch.complex128)
    wide = wide * (1 + 220 * k.double()) ** -8.0
    axes = (-2, -1)
    wide = torch.fft.ifftn(torch.fft.ifftshift(wide, axes), dim=axes, norm="ortho")
    assert rel(W(c), torch.fft.fftshift(wide, axes)[part].to(torch.complex64)) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_joint_coils(device):
    F = mr.JointCoils(mr.LookLocker(TIMES.to(device), SPATIAL), COILS)
    x = cplx(*F.ishape, device=device)
    x[0] = x[0].abs() + 0.2
    maps, S = F.split(x)
    assert rel(F(x), S[:, None] * F.model(maps)) < 1e-6
    J, d, h = F.linearize(x), cplx(*x.shape, seed=1, device=device), 1e-2
    assert rel(J(d), (F(x + h * d) - F(x - h * d)) / (2 * h)) < 1e-3
    v = cplx(*F.oshape, seed=2, device=device)
    a, b = (J(d).conj() * v).sum().real, (d.conj() * J.H(v)).sum().real
    assert abs(float(a - b)) < 1e-4 * float(J(d).norm() * v.norm())
    with pytest.raises(ValueError, match="coil maps are"):
        mr.JointCoils(F.model, COILS, mr.SmoothMaps(COILS + 1, SPATIAL))


def test_priors_of_parts():
    P, x = mr.priors, cplx(5, 16, 16)
    wavelet = P.Wavelet((-2, -1), 0.5, joint_axes=0, randshift=False)
    bounded = P.Parts((1, P.RealAbove(0.3)), (2, None))
    prior = P.Parts((3, P.Successive(wavelet, bounded)), (2, None))
    got = prior.prox(x.clone(), 0.7)
    want = wavelet.prox(x[:3].clone(), 0.7)
    assert torch.equal(got[3:], x[3:]) and torch.equal(got[1:3], want[1:])
    assert torch.equal(got[0], want[0].real.clamp(min=0.3) + 0j)
    assert float(prior(got)) == pytest.approx(float(wavelet(got[:3])), rel=1e-5)
    assert float(prior(x)) == float("inf")
    tracked = x.clone().requires_grad_()
    out = prior.prox(tracked, 0.7)
    assert rel(out, got) < 1e-6
    out.real.sum().backward()
    assert torch.equal(tracked.grad[3:].real, torch.ones(2, 16, 16))
    with pytest.raises(ValueError, match="do not make up"):
        prior.prox(x[:4].clone(), 1.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [None, 5])
def test_maps_and_coils_from_radial_data(size, device):
    """BART's ``moba -L -l1`` on noiseless spokes, a few of them per time."""
    spokes, samples, times = 8, 2 * max(SPATIAL), len(TIMES)
    angles = torch.arange(times * spokes).reshape(times, spokes) * 1.9416
    k = (torch.arange(samples) - samples // 2) * 0.5 * min(SPATIAL) / max(SPATIAL)
    ways = torch.stack([angles.cos(), angles.sin()], -1)
    traj = (k[:, None] * ways[..., None, :]).contiguous().to(device)
    truth, t = tissue(device), TIMES.to(device)
    images = coil_maps(device)[:, None] * mr.LookLocker(t, SPATIAL)(truth)
    one = torch.eye(times).to(device)
    y = 100 * mr.NUFFT(traj, images.shape, basis=one)(images)

    B = None if size is None else basis(size).to(device).contiguous()
    M = mr.LookLocker(t, SPATIAL, basis=B)
    G = mr.JointCoils(M, COILS)
    P = mr.priors
    sparse = P.Wavelet((-2, -1), 1.0, joint_axes=0)
    maps = P.Successive(sparse, P.Parts((1, P.RealAbove()), (2, None)))
    ridge = torch.tensor([0.0] * 3 + [1.0] * G.pages).reshape(-1, 1, 1)
    if B is None:  # every image an unknown: nothing makes a basis
        E = mr.DynamicNUFFT(traj, G.oshape)
    else:
        E = mr.NUFFT(traj, G.oshape, basis=B)
    x = mr.irgnm(
        E @ G,
        *(y, G.initial(1.0, device=device)),
        iters=9,
        alpha_min=1e-3,
        cg_iters=100,
        cg_tol=1e-3,
        prior=P.Parts((3, maps), (G.pages, None)),
        ridge=ridge,
    )
    inside = truth[1].abs() > 0
    got, want = M.T1(x)[inside], M.T1(truth)[inside]
    error = ((got - want).abs() / want).median()
    assert float(error) < 0.03


def test_a_prior_goes_alone():
    prior = mr.priors.L1(1.0)
    with pytest.raises(ValueError, match="no inner"):
        mr.IRGNMBlock(prior=prior, inner=lambda N, b: b)
    with pytest.raises(ValueError, match="ridge goes"):
        mr.IRGNMBlock(ridge=torch.ones(1))
    M = mr.LookLocker(TIMES, SPATIAL)
    x = torch.zeros(M.ishape, dtype=torch.complex64)
    y = torch.zeros(M.oshape, dtype=torch.complex64)
    with pytest.raises(ValueError, match="centred on zero"):
        mr.irgnm(M, y, x, x, prior=prior)


def test_relaxation_times_solved_for_as_rates():
    s = mr.MRF(60 * torch.rand(40, generator=gen(1)), 12.0, TI=20.0)
    T1 = 300 + 2000 * torch.rand(3, 2, generator=gen(2))
    T2 = 20 + 200 * torch.rand(3, 2, generator=gen(3))
    M = s.operator((3, 2), "T1", "T2", rates=("T1", "T2"), scale={"T2": 30.0})
    x = M.initial(1 + 0.5j, T1=T1, T2=T2)
    assert rel(x[0].real, 1e3 / T1) < 1e-6 and rel(x[1].real, 1e3 / T2 / 30) < 1e-6
    assert rel(M.split(x)["T2"], T2) < 1e-6
    plain = s.operator((3, 2), "T1", "T2")
    assert rel(M(x), plain(plain.initial(1 + 0.5j, T1=T1, T2=T2))) < 1e-6
    d = torch.randn(x.shape, dtype=torch.complex64, generator=gen(4))
    d[:2] *= x[:2].real
    ahead, back = M(x + 0.05 * d), M(x - 0.05 * d)
    assert rel(M.linearize(x)(d), (ahead - back) / 0.1) < 2e-3
    with pytest.raises(ValueError, match="not both"):
        s.operator((2,), "T1", "T2", rates=("T1",), bounds={"T1": (1, 9)})
    with pytest.raises(ValueError, match="no relaxation time"):
        s.operator((2,), "T1", "T2", rates=("B1",))


def test_a_prior_on_normalized_maps():
    x = torch.randn(2, 8, 8, dtype=torch.complex64, generator=gen(5))
    x[1] *= 1e3
    n = x.flatten(1).norm(dim=1)[:, None, None]
    prior = mr.priors.L1(0.5)
    want = prior.prox((x / n).clone(), 0.1) * n
    assert rel(mr.priors.Normalized(prior).prox(x.clone(), 0.1), want) < 1e-6
    x[0] = 0  # and a map of zeros stays one
    assert not mr.priors.Normalized(prior).prox(x.clone(), 0.1)[0].any()


def test_first_steps_that_go_part_of_the_way():
    M = mr.LookLocker(torch.linspace(0.1, 3.0, 12), (4, 4))
    x0 = torch.ones(M.ishape, dtype=torch.complex64)
    y = M(x0 * torch.tensor([1.5, 0.7, 1.2]).reshape(3, 1, 1))
    whole = mr.irgnm(M, y, x0, iters=1, alpha=0.1)
    half = mr.irgnm(M, y, x0, iters=1, alpha=0.1, relax=(1, 0.5))
    assert rel(half, 0.5 * (whole + x0)) < 1e-6


def test_a_scaled_model_keeps_its_encoding_in_sight():
    from mrlang._model import _Problem

    M = mr.LookLocker(torch.linspace(0.1, 3.0, 6), (8, 8))
    E = mr.FFT(M.oshape, axes=(1, 2))
    x = torch.ones(M.ishape, dtype=torch.complex64)
    F = 3.0 * (E @ M)
    assert rel(F(x), 3.0 * E(M(x))) < 1e-6
    assert _Problem(F, F(x)).inner is M


def spokes(frames: int, each: int, device="cpu") -> torch.Tensor:
    angles = torch.arange(frames * each).reshape(frames, each, 1) * 2.399963
    r = torch.linspace(-0.5, 0.5, 2 * SPATIAL[0]) * SPATIAL[0]
    return torch.stack([r * angles.cos(), r * angles.sin()], -1).to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_an_encoding_per_image(device):
    k = spokes(len(TIMES), 3, device)
    w = (0.1 + torch.rand(len(TIMES), 3, 1, generator=gen(3))).to(device)
    shape = (COILS, len(TIMES), *SPATIAL)
    E = mr.DynamicNUFFT(k, shape, weights=w)
    x = cplx(*shape, device=device)
    y = E(x)
    assert tuple(y.shape) == (COILS, *k.shape[:-1])
    # The same samples through NUFFT with a basis that keeps every image.
    whole = mr.NUFFT(k, shape, weights=w, basis=torch.eye(len(TIMES), device=device))
    assert rel(y, whole(x)) < 1e-3
    assert rel(E.H(y), whole.H(y)) < 1e-3
    assert rel(E.N(x), E.H(y)) < 5e-3
    with pytest.raises(ValueError, match="16 frames"):
        mr.DynamicNUFFT(k, (COILS, 5, *SPATIAL))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("together", [1, 5])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("fused", [False, True])
def test_some_images_at_a_time(together, storage, device, fused, monkeypatch):
    """The step that never holds the series of every coil is the same step."""
    from mrlang._joint import FrameByFrame
    from mrlang._model import _Problem
    from mrlang._runtime import series_library

    if series_library(device) is None:
        pytest.skip("the module is not built here")
    room = {device: together * 8 * COILS * SPATIAL[0] * SPATIAL[1]}
    monkeypatch.setattr(FrameByFrame, "TOGETHER", room)
    monkeypatch.setattr(FrameByFrame, "FUSED", (device,) if fused else ())
    M = mr.LookLocker(TIMES.to(device), SPATIAL)
    G = mr.JointCoils(M, COILS)
    k = spokes(len(TIMES), 3, device)
    if fused and together == 1:
        k[0] = k[0, :1]  # along an axis alone: on the grid across it
    F = 0.3 * (mr.DynamicNUFFT(k, G.oshape, storage=storage) @ G)
    x = cplx(*G.ishape, seed=4, device=device)
    x[0] = x[0].abs()
    x[3:] *= 1000  # far from the centre the coefficients hardly count
    problem = _Problem(F, cplx(*F.oshape, seed=5, device=device))
    gradient, normal, J = problem.step(x)
    assert J is None  # some images at a time
    assert (normal.fused is not None) == fused  # all of them in one kernel
    # Images whose own normal operators are of a form that joins go together.  On
    # a card those of this size may be pair kernels, and go one by one.
    counts = [n for _, n, _, _ in problem.framed.groups()]
    alone = [1] * 16
    assert counts == (alone if together == 1 else [5, 5, 5, 1]) or (
        device == "cuda" and counts == alone
    )
    expected, whole, J = problem.step(x, whole=True)
    assert J is not None
    # In bfloat16 the functions of the two grids are rounded each on its own.
    close = 2e-3 if fused and storage is not None else 1e-4
    assert rel(gradient, expected) < close
    d = cplx(*G.ishape, seed=6, device=device)
    assert rel(normal(d), whole(d)) < close
    # And as steps of a loop in C++.
    solved = [mr.cg(N, gradient, iters=4, lam=0.1) for N in (normal, whole)]
    assert rel(*solved) < 10 * close


@pytest.mark.parametrize("real", [True, False])
def test_the_pass_of_a_card_on_the_host(real, tmp_path):
    """runtime/cuda/series.cu against PyTorch, and the host's module with it."""
    import ctypes

    import card_on_host
    from mrlang._joint import _Seen
    from mrlang._runtime import series_library

    runs = []
    if (host := series_library("cpu")) is not None:
        runs.append((host.mrlang_cpu_series, ()))
    if card_on_host.COMPILER is not None and card_on_host.RUNTIME.is_dir():
        runs.append((card_on_host.build("series", tmp_path), (None,)))
    if not runs:
        pytest.skip("neither the module nor its sources and a compiler")
    maps, frames, voxels = 3, 5, 700  # not a whole number of blocks
    S, s = cplx(COILS, voxels, seed=1), cplx(frames, voxels, seed=2)
    w = cplx(frames, maps, voxels, seed=3)
    w = w.real.to(torch.bfloat16).contiguous() if real else w
    z = cplx(maps + COILS, voxels, seed=4)
    full = w.to(torch.complex64)
    images = S[:, None] * torch.einsum("tmv,mv->tv", full, z[:maps])
    images += s * z[maps:, None]
    v = cplx(COILS, frames, voxels, seed=5)
    back = torch.einsum("tmv,cv,ctv->mv", full.conj(), S.conj(), v)
    back = z + 0.5 * torch.cat([back, (s.conj() * v).sum(1)])
    for run, stream in runs:
        run.argtypes = [ctypes.c_void_p] * (5 + len(stream))
        for gather, given, want in ((0, z, images), (1, v, back)):
            out = z.clone() if gather else torch.empty(images.shape) + 0j
            at = [t.data_ptr() for t in (S, s, w)]
            p = _Seen(*at, 0.5, maps, COILS, frames, voxels, real, gather)
            arrays = (given.data_ptr(), None, out.data_ptr(), None)
            assert run(*arrays, ctypes.byref(p), *stream) == 0
            assert rel(out, want) < 1e-5
