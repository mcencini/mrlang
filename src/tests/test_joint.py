"""The Look-Locker model, coil maps estimated with it, and sparse maps."""

import math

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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [None, 4])
def test_look_locker_in_t1_and_flip_angle(size, device):
    B = None if size is None else basis(size).to(device)
    given = {"tr": 4.1e-3, "flip": math.radians(6.0), "scale": 0.2, "basis": B}
    M = mr.LookLockerT1(TIMES.to(device), SPATIAL, **given)
    x = cplx(3, *SPATIAL, device=device)
    x[1] = 0.3 + x[1].abs()
    added = -math.log(math.cos(math.radians(6.0))) / 4.1e-3 + 0.2 * x[0].real
    # The other model at the same tissue: R1*, Mss = M0 R1 / R1*, M0.
    same = torch.stack([x[1] + added, x[2] * x[1] / (x[1] + added), x[2]])
    want = mr.LookLocker(TIMES.to(device), SPATIAL, basis=B)(same)
    y, J = M._evaluate_and_linearize(x)
    assert rel(M(x), want) < 1e-6 and rel(y, want) < 1e-6
    d, h = cplx(3, *SPATIAL, seed=1, device=device), 1e-2
    want = (M(x + h * d) - M(x - h * d)) / (2 * h)
    assert rel(J(d), want) < 1e-3
    kept, half = M._approximate(x, None)
    assert rel(kept, y) < 1e-6 and rel(half(d), want) < 5e-3
    assert rel(M.T1(x), 1 / x[1].real) < 1e-6
    turned = (added.clamp_min(0) * -4.1e-3).exp()
    assert rel(torch.cos(M.flip(x)), turned) < 1e-6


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


def slices_together(device="cpu", kinds=3, count=3):
    """Images of ``count`` slices, spokes and phases of ``kinds`` partitions."""
    phase = torch.polar(
        torch.ones(count, kinds),
        -2 * math.pi * torch.arange(count)[:, None] * torch.arange(kinds) / kinds,
    )
    phase = phase[:, torch.arange(6) % kinds].to(device)
    x = cplx(COILS, len(TIMES), count, *SPATIAL, seed=1, device=device)
    return x, spokes(len(TIMES), 6, device), phase


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kinds", [3, 2, 4])  # 4 are more than the slices
def test_slices_excited_together(device, kinds):
    x, k, phase = slices_together(device, kinds)
    w = (0.1 + torch.rand(len(TIMES), 6, 1, generator=gen(3))).to(device)
    E = mr.DynamicNUFFT(k, x.shape, weights=w, slice_phase=phase)
    one = mr.DynamicNUFFT(k, (COILS, len(TIMES), *SPATIAL), weights=w)
    want = sum(one(x[:, :, s].contiguous()) * phase[s][:, None] for s in range(3))
    y = E(x)
    assert rel(y, want) < 1e-5
    back = torch.stack([one.H(y * p.conj()[:, None]) for p in phase], 2)
    assert rel(E.H(y), back) < 1e-5
    assert rel(E.N(x), E.H(y)) < 5e-3
    # A function for each kind of phase, real, and not one for each pair of slices.
    assert ("_partitions" in vars(E.terms[0][1])) == (kinds <= 3)
    each = phase.expand(len(TIMES), *phase.shape)
    assert rel(mr.DynamicNUFFT(k, x.shape, weights=w, slice_phase=each)(x), y) < 1e-6
    for wrong in (phase[:2], phase[:, :5], each[:4]):
        with pytest.raises(ValueError, match="phase per slice"):
            mr.DynamicNUFFT(k, x.shape, slice_phase=wrong)


@pytest.mark.parametrize("device", DEVICES)
def test_smooth_maps_of_slices_that_do_not_meet(device):
    one, a = mr.SmoothMaps(COILS, SPATIAL, device=device), (None, 880.0, 880.0)
    W = mr.SmoothMaps(COILS, (3, *SPATIAL), a, device=device)
    c = cplx(*W.ishape, device=device)
    want = torch.stack([one(c[:, s].contiguous()) for s in range(3)], 1)
    assert rel(W(c), want) < 1e-6
    v = cplx(*W.oshape, seed=1, device=device)
    want = torch.stack([one.H(v[:, s].contiguous()) for s in range(3)], 1)
    assert rel(W.H(v), want) < 1e-6
    half = W.on_grid((3, *(n // 2 for n in SPATIAL)))
    assert half.ishape[:2] == (COILS, 3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("together", [1, 5])
@pytest.mark.parametrize("by_coil", [False, True])
def test_a_step_for_slices_excited_together(device, together, by_coil, monkeypatch):
    from mrlang._joint import FrameByFrame

    images, k, phase = slices_together(device)
    size = 8 * COILS * 3 * math.prod(SPATIAL)
    monkeypatch.setattr(FrameByFrame, "TOGETHER", {device: together * size})
    monkeypatch.setattr(FrameByFrame, "COILS", {device: 0 if by_coil else 1 << 40})
    M = mr.LookLocker(TIMES.to(device), (3, *SPATIAL))
    G = mr.JointCoils(M, COILS, slices=True)
    E = mr.DynamicNUFFT(k, G.oshape, slice_phase=phase)
    x = G.initial(1.0, device=device) + 0.1 * cplx(*G.ishape, seed=5, device=device)
    x[0] = x[0].real
    y, d = E(images), cplx(*G.ishape, seed=6, device=device)
    f = FrameByFrame(G, E, y)
    gradient, normal = f.step(x)
    F = E @ G
    J = F.linearize(x)
    assert f.each_coil() == by_coil
    assert rel(gradient, J.H(y - F(x))) < 5e-3
    assert rel(normal(d), J.H(J(d))) < 5e-3


@pytest.mark.parametrize("device", DEVICES)
def test_t1_of_slices_excited_together(device):
    """Maps and coils of three slices from their sums alone."""
    n, count = len(TIMES), 3
    _, k, phase = slices_together(device)
    t, truth = TIMES.to(device), tissue(device)
    truth = torch.stack(
        [truth, truth.flip(-1).roll(3, 1), truth.roll((-2, 2), (1, 2))], 1
    )
    truth[0, 1] *= 1.3
    S = coil_maps(device)
    S = torch.stack([S, 0.9 * S.roll(1, 0), S.flip(-1)], 1)
    M = mr.LookLocker(t, (count, *SPATIAL))
    G = mr.JointCoils(M, COILS, slices=True)
    E = mr.DynamicNUFFT(k, G.oshape, slice_phase=phase)
    y = 100 * E(S[:, None] * M(truth))
    assert tuple(y.shape) == (COILS, n, *k.shape[1:-1])
    P = mr.priors
    sparse = P.Wavelet((-2, -1), 1.0, joint_axes=0)
    maps = P.Successive(sparse, P.Parts((1, P.RealAbove()), (2, None)))
    ridge = torch.tensor([0.0] * 3 + [1.0] * G.pages).reshape(-1, 1, 1, 1)
    x = mr.irgnm(
        E @ G,
        *(y, G.initial(1.0, device=device)),
        iters=8,
        alpha_min=1e-3,
        cg_iters=50,
        cg_tol=1e-3,
        prior=P.Parts((3, maps), (G.pages, None)),
        ridge=ridge,
    )
    for s in range(count):
        inside = truth[1, s].abs() > 0
        got, want = M.T1(x)[s][inside], M.T1(truth)[s][inside]
        assert float(((got - want).abs() / want).median()) < 0.06, s


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("together", [1, 5, 6])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("fused", [False, True])
def test_some_images_at_a_time(together, storage, device, fused, monkeypatch):
    """The step that never holds the series of every coil is the same step."""
    from mrlang import _encodings
    from mrlang._joint import FrameByFrame
    from mrlang._model import _Problem
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamples

    if series_library(device) is None:
        pytest.skip("the module is not built here")
    monkeypatch.setattr(FewSamples, "MOST", {device: 0})
    room = {device: together * 8 * COILS * SPATIAL[0] * SPATIAL[1]}
    monkeypatch.setattr(FrameByFrame, "TOGETHER", room)
    monkeypatch.setattr(FrameByFrame, "FUSED", (device,) if fused else ())
    monkeypatch.setattr(FrameByFrame, "_whole_pays", lambda *_: True)
    monkeypatch.setattr(FrameByFrame, "by_formula", lambda _: False)
    M = mr.LookLocker(TIMES.to(device), SPATIAL)
    G = mr.JointCoils(M, COILS)
    k = spokes(len(TIMES), 3, device)
    apart = [1] * 16
    if together == 6:  # the encodings an image each, the passes together
        monkeypatch.setattr(_encodings, "items_normal", lambda *_: None)
        apart = [6, 6, 4]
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
    # Images whose own normal operators are of a form that joins go together.
    counts = [n for _, n, _, _ in problem.framed.groups()]
    assert counts == (apart if together != 5 else [5, 5, 5, 1])
    expected, whole, J = problem.step(x, whole=True)
    assert J is not None
    # In bfloat16 the functions of the two grids are rounded each on its own.
    close = 2e-3 if fused and storage is not None else 1e-4
    assert rel(gradient, expected) < close
    d = cplx(*G.ishape, seed=6, device=device)
    assert rel(normal(d), whole(d)) < close
    both = problem.step(x, about=True)[0]
    assert rel(both, gradient + normal(x)) < close
    # And as steps of a loop in C++.
    solved = [mr.cg(N, gradient, iters=4, lam=0.1) for N in (normal, whole)]
    assert rel(*solved) < 10 * close


@pytest.mark.parametrize("wins", ["whole", "groups"])
def test_one_kernel_for_all_images_or_groups_is_found_once(wins, monkeypatch):
    """Both are tried and are the same step; a next fit knows which, and makes no
    function that the one found does not read."""
    from mrlang import _choices, _encodings
    from mrlang._joint import FrameByFrame
    from mrlang._model import _Problem
    from mrlang._runtime import line_kernel
    from mrlang._samples import FewSamples

    monkeypatch.setattr(FewSamples, "MOST", {"cpu": 0})
    room = {"cpu": 5 * 8 * COILS * math.prod(SPATIAL)}
    monkeypatch.setattr(FrameByFrame, "TOGETHER", room)
    tried, known = [], []

    def pick(what, case, costs, runs, device, **_):
        tried.append({name: run() for name, run in runs().items()})
        assert min(costs.values()) > 0
        known.append((wins, {}))
        return wins

    monkeypatch.setattr(_choices, "pick", pick)
    monkeypatch.setattr(_choices, "remembered", lambda *_: known[0] if known else None)
    made, series = [], _encodings.series_normal
    monkeypatch.setattr(
        _encodings, "series_normal", lambda *a: made.append(1) or series(*a)
    )
    G = mr.JointCoils(mr.LookLocker(TIMES, SPATIAL), COILS)
    F = mr.DynamicNUFFT(spokes(len(TIMES), 3, "cpu"), G.oshape) @ G
    x, y = cplx(*G.ishape, seed=4), cplx(*F.oshape, seed=5)
    x[0] = x[0].abs()
    problem = _Problem(F, y)
    gradient, normal, _ = problem.step(x)
    if not tried:
        J = mr.Joint(cplx(16, 2, *SPATIAL), cplx(16, *SPATIAL), cplx(COILS, *SPATIAL))
        N = series(problem.framed.terms, COILS)
        assert not line_kernel(J.H @ N @ J, torch.device("cpu"))
        pytest.skip("no kernel for all images is built here")
    assert (normal.fused is not None) == (wins == "whole") and len(tried) == 1
    d = cplx(*G.ishape, seed=6)
    want, whole, _ = problem.step(x, whole=True)
    assert rel(gradient, want) < 1e-4 and rel(normal(d), whole(d)) < 1e-4
    made.clear()
    _, again, _ = _Problem(F, y).step(x)
    assert rel(again(d), whole(d)) < 1e-4
    assert len(made) == (wins == "whole")


def test_images_with_encodings_of_their_own_in_a_list(monkeypatch):
    """A solver that is a list has its arrays while it runs only: an image of a group
    lies where the group does."""
    from mrlang._joint import FrameByFrame

    G = mr.JointCoils(balanced((6, 8), True), 2)
    k = torch.rand(12, 90, 2, generator=torch.manual_seed(1)) - 0.5
    F = mr.DynamicNUFFT(k * torch.tensor([8.0, 6.0]), G.oshape, toeplitz=False) @ G
    x = torch.zeros(G.ishape, dtype=torch.complex64)
    x[1:3] = 1.0
    G.coefficients(x)[:, 1, 1] = 10.0
    y = F(x + 0.02 * cplx(*G.ishape, seed=5))
    prior = mr.priors.Parts((3, mr.priors.L1(1.0)), (G.pages, None))
    how = dict(iters=1, alpha=0.01, alpha_min=0.01, ridge=torch.ones(1), prior=prior)
    found = []
    for room in (0, 1 << 30):
        monkeypatch.setattr(FrameByFrame, "TOGETHER", {"cpu": room})
        found.append(mr.irgnm(F, y, x, precond=mr.Voxelwise(0.01, 2, 3), **how))
    assert rel(*found) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["Look-Locker", "in T1", "held"])
@pytest.mark.parametrize("toeplitz", [False, True])
@pytest.mark.parametrize("spatial", [(20, 18, 16), (24, 28)])
def test_the_series_made_in_every_pass(spatial, toeplitz, kind, device, monkeypatch):
    """Signal and derivative from the maps where they are used, all coils
    together and a coil at a time, are those held as matrices; these a coil at a
    time as well."""
    from mrlang import _joint
    from mrlang._model import _Problem
    from mrlang._samples import FewSamples

    monkeypatch.setattr(FewSamples, "MOST", {device: 0})
    monkeypatch.setattr(_joint.FrameByFrame, "FUSED", ())
    if kind == "held":
        monkeypatch.setattr(_joint.FrameByFrame, "by_formula", lambda _: False)
    t = TIMES[::3].to(device)
    M = mr.LookLocker(t, spatial)
    if kind == "in T1":
        M = mr.LookLockerT1(t, spatial, tr=0.004, flip=0.1, scale=0.7)
    G = mr.JointCoils(M, COILS)
    size = torch.tensor(spatial[::-1])
    k = torch.rand(len(t), 200, len(spatial), generator=torch.manual_seed(1)) - 0.5
    F = 0.3 * (mr.DynamicNUFFT((k * size).to(device), G.oshape, toeplitz=toeplitz) @ G)
    x = 0.2 * cplx(*G.ishape, seed=4, device=device)
    x[:3] += 1.0
    x[:2] = x[:2].real
    y, d = (cplx(*s, seed=5, device=device) for s in (F.oshape, G.ishape))
    whole = _Problem(F, y).step(x, whole=True)
    monkeypatch.setattr(_joint._CoilByCoil, "TOGETHER", {device: 3})
    for room, normals in ((0, _joint._CoilByCoil), (1 << 40, _joint._FramedNormal)):
        monkeypatch.setattr(_joint.FrameByFrame, "COILS", {device: room})
        gradient, normal, _ = _Problem(F, y).step(x)
        assert type(normal) is (normals if len(spatial) == 3 else _joint._FramedNormal)
        assert (normal.s is None) == (kind != "held")
        # The matrices are in bfloat16.
        assert rel(gradient, whole[0]) < 2e-3
        assert rel(normal(d), whole[1](d)) < 2e-3
        # The right-hand side for the next x itself, without a product for it.
        both, normal, _ = _Problem(F, y).step(x, about=True)
        assert rel(both, gradient + normal(x)) < 1e-4
        solved = [mr.cg(N, gradient, iters=4, lam=0.1) for N in (normal, whole[1])]
        assert rel(*solved) < 1e-2


@pytest.mark.parametrize("tolerance", [1e-2, 1e-3, 1e-4])
def test_decays_follow_from_a_few_times(tolerance):
    """For every rate, those between the ones that they were chosen by too."""
    from mrlang._joint import _nodes

    t = (0.05 + 0.1 * torch.arange(40)).double()
    at, C = _nodes(tuple(t.tolist()), tolerance)
    assert len(at) <= 9 and at == sorted(set(at))
    rates = torch.cat([torch.zeros(1), torch.logspace(-4, 4, 3001)]).double()
    e = torch.exp(-t[:, None] * rates)
    for curves, unit in ((e, 40**0.5), (t[:, None] * e, float(t.norm()))):
        off = (C.T.double() @ curves[at] - curves).norm(dim=0) / unit
        assert float(off.max()) < 1.1 * tolerance


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("in_T1", [False, True])
@pytest.mark.parametrize("toeplitz", [False, True])
def test_images_between_a_few_times(toeplitz, in_T1, weighted, device, monkeypatch):
    """A step of a volume whose samples are interpolated between the images at a few
    times is that by all images."""
    from mrlang import _joint
    from mrlang._model import _Problem
    from mrlang._samples import FewSamples

    monkeypatch.setattr(FewSamples, "MOST", {device: 0})
    # All images by coils one by one, and the few so whatever the size.
    room = {device: 0} if weighted else {device: 1 << 40}
    monkeypatch.setattr(_joint.FrameByFrame, "COILS", room)
    monkeypatch.setattr(_joint._CoilByCoil, "TOGETHER", {device: 3})
    spatial, t = (20, 18, 16), 0.05 + 0.1 * torch.arange(24, device=device)
    k = torch.rand(len(t), 200, 3, generator=gen(1)) - 0.5
    k = (k * torch.tensor(spatial[::-1])).to(device)
    w = 0.5 + torch.rand(len(t), 200, generator=gen(2)).to(device) if weighted else None
    how = dict(weights=w, toeplitz=toeplitz, tolerance=1e-5, upsampling=2.0)

    def step(interpolate, about=False):
        M = mr.LookLocker(t, spatial, interpolate=interpolate)
        if in_T1:
            given = dict(tr=0.004, flip=0.1, scale=0.7, interpolate=interpolate)
            M = mr.LookLockerT1(t, spatial, **given)
        G = mr.JointCoils(M, COILS)
        x = 0.2 * cplx(*G.ishape, seed=4, device=device)
        x[:3] += 1.0
        x[:2] = x[:2].real
        F = 0.3 * (mr.DynamicNUFFT(k, G.oshape, **how) @ G)
        y = cplx(*F.oshape, seed=5, device=device)
        gradient, normal, _ = _Problem(F, y).step(x, about=about)
        if interpolate is not None:
            assert normal.few is not None
        return gradient, normal, x, cplx(*G.ishape, seed=6, device=device)

    gradient, normal, x, d = step(None)
    few_gradient, few, *_ = step(1e-4)
    assert few.few[0].gridded != toeplitz and len(few.few[0].E.basis) < 10
    # Left to us it is gridding where the convolution holds too much.
    monkeypatch.setattr(_joint.Interpolated, "PART", 0.0)
    left = [(1.0, mr.NUFFT(p, (1, *spatial))) for p in k]
    assert _joint.Interpolated(left, few.few[0].E.basis).gridded
    # The convolution of several images is kept in bfloat16.
    close = 2e-3 if toeplitz else 5e-4
    assert rel(few_gradient, gradient) < close
    assert rel(few(d), normal(d)) < close
    assert rel(step(1e-4, about=True)[0], gradient + normal(x)) < 2 * close


def balanced(spatial, smooth=False):
    """T1, T2 and an amplitude behind an inversion and 12 balanced pulses, or a
    smooth map of their flip angle, T1 and an amplitude."""
    train = mr.Train().pulse(3.1).spoil()
    for i in range(12):
        train.pulse(0.6, math.pi * (i % 2)).wait(3e-3)
        train.sample(math.pi * (i % 2)).wait(3e-3)
    made = mr.EPGSequence(train, states=1)
    made.receiver = -1j
    if smooth:
        how = dict(known={"T2": 300.0}, scale={"B1": 0.1}, around={"B1": 1.0})
        M = made.operator(spatial, "B1", "T1", rates=("T1",), **how)
        return M @ mr.SmoothUnknown(M.ishape, 0, 44.0, 22.0)
    return made.operator(spatial, "T1", "T2", rates=("T1", "T2"), scale={"T2": 3.0})


@pytest.mark.parametrize("device", DEVICES)
def test_a_volume_of_a_sequence_is_held_in_its_derivative(device, monkeypatch):
    """The images made of the derivative's last column, for the gradient with
    what bfloat16 left out."""
    monkeypatch.setenv("MRLANG_HALVES", "1")
    from mrlang import _joint
    from mrlang._model import _Problem
    from mrlang._sequences import Halves

    spatial = (6, 8, 10)
    M = balanced(spatial)
    G = mr.JointCoils(M, COILS)
    k = torch.rand(12, 200, 3, generator=torch.manual_seed(1)) - 0.5
    k = (k * torch.tensor(spatial[::-1])).to(device)
    F = 0.3 * (mr.DynamicNUFFT(k, G.oshape, toeplitz=False) @ G)
    x = 0.2 * cplx(*G.ishape, seed=4, device=device)
    x[:2] = 1.0 + x[:2].real.abs()
    x[2] += 1.0
    y, d = (cplx(*s, seed=5, device=device) for s in (F.oshape, G.ishape))
    gradient, normal, _ = _Problem(F, y).step(x, whole=True)
    monkeypatch.setattr(_joint.FrameByFrame, "COILS", {device: 0})
    # The last group is not full.
    monkeypatch.setattr(_joint._CoilByCoil, "TOGETHER", {device: 5})
    g, N, _ = _Problem(F, y).step(x)
    assert type(N) is _joint._CoilByCoil and isinstance(N.s, Halves)
    images = M(x[:3])
    exact, _ = M._halves(x[:3])
    assert rel(torch.stack([exact[t] for t in range(12)]), images) < 2e-5
    assert N.s.rest is None  # not needed once the gradient is there
    assert rel(g, gradient) < 1e-4
    assert rel(N(d), normal(d)) < 2e-3
    both, N, _ = _Problem(F, y).step(x, about=True)
    assert rel(both, g + N(x)) < 1e-5


@pytest.fixture(params=["host", "card"])
def voxel_passes(request, tmp_path, monkeypatch):
    """The passes within the voxels of the module, and of a card on the host."""
    import ctypes

    import card_on_host
    from mrlang import _precond

    if request.param == "host":
        return
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no sources or no compiler")
    lib = card_on_host.library("series", tmp_path)

    def there(name, device):
        run = getattr(lib, f"mrlang_cuda_{name}")
        run.argtypes = [ctypes.c_void_p] * 6
        return run, (None,)

    monkeypatch.setattr(_precond, "_voxel_pass", there)


@pytest.mark.parametrize("P, reals", [(3, 0), (3, 1), (3, 2), (3, 3), (1, 0), (6, 4)])
def test_within_voxels_is_the_inverse(P, reals, voxel_passes):
    from mrlang._precond import WithinVoxels

    spatial = 4, 75  # not a whole number of a card's blocks
    a = torch.randn(P, 2 * P, *spatial, generator=torch.manual_seed(1))
    whole = torch.einsum("ik...,jk...->ij...", a, a)
    scale, C = cplx(*spatial, seed=2), P - reals
    rss = 1 + torch.rand(spatial, generator=torch.manual_seed(4))
    size, phase = scale.abs(), torch.sgn(scale)
    plain = whole.clone()
    whole[C:] *= size
    whole[:, C:] *= size
    whole = rss * whole + 0.5 * torch.eye(P)[..., None, None]
    # The real maps are first and the complex ones last, then one with a number.
    order, apart = [*range(reals, P), *range(reals)], {P: 5.0}
    at = [order.index(m) for m in range(P)]
    B = torch.stack([plain[at[i], at[j]] for i in range(P) for j in range(i + 1)])
    shape = (P + 3, *spatial)
    M = WithinVoxels(shape, B, order, reals, scale, 4.0, apart, rss, 0.5)
    x = cplx(*shape, seed=3)
    x[:reals] = x[:reals].real
    seen = torch.cat([x[reals:P] * phase.conj(), x[:reals]])
    want = torch.linalg.solve(whole.movedim((0, 1), (-2, -1)), seen.real.movedim(0, -1))
    got = M(x)
    turned = torch.cat([got[reals:P] * phase.conj(), got[:reals]])
    assert rel(turned.real, want.movedim(-1, 0)) < 3e-2  # in bfloat16
    assert not reals or float(got[:reals].imag.abs().max()) == 0
    if C:
        block = whole[:C, :C].movedim((0, 1), (-2, -1))
        want = torch.linalg.solve(block, seen[:C].imag.movedim(0, -1))
        assert rel(turned[:C].imag, want.movedim(-1, 0)) < 3e-2
    assert rel(got[P], x[P] / 5) < 1e-6
    assert rel(got[P + 1 :], x[P + 1 :] / 4) < 1e-6


@pytest.mark.parametrize("P, reals", [(3, 0), (3, 1), (3, 2), (3, 3), (6, 4)])
def test_within_voxels_and_the_density_of_the_samples(P, reals, voxel_passes):
    """``M^T F^H d^-1 F M``, for ``M`` the inverse of the factor in each voxel."""
    from mrlang._precond import WithinVoxels

    spatial = 8, 6
    a = torch.randn(P, 2 * P, *spatial, generator=torch.manual_seed(1))
    whole = torch.einsum("ik...,jk...->ij...", a, a)
    scale, order = cplx(*spatial, seed=2), [*range(P)]
    B = torch.stack([whole[i, j] for i in range(P) for j in range(i + 1)])
    size = torch.ones(P, *spatial)
    size[:reals] = scale.abs()
    whole = whole * size * size[:, None] + 0.5 * torch.eye(P)[..., None, None]
    whole = whole.movedim((0, 1), (-2, -1))
    d = 0.1 + torch.rand(spatial, generator=torch.manual_seed(4))
    shape = (P + 3, *spatial)
    how = dict(other=4.0, shift=0.5, spectrum=d)
    M = WithinVoxels(shape, B, order, reals, scale, **how)
    x = cplx(*shape, seed=3)
    x[:reals] = x[:reals].real
    phase = torch.ones(P, *spatial, dtype=torch.complex64)
    phase[reals:] = torch.sgn(scale)
    seen = (x[:P] * phase.conj()).movedim(0, -1)[..., None]
    inverse = torch.linalg.inv(torch.linalg.cholesky(whole))
    alone = torch.linalg.inv(torch.linalg.cholesky(whole[..., reals:, reals:]))
    other = torch.zeros_like(inverse)
    other[..., reals:, reals:] = alone
    u = torch.complex(inverse @ seen.real, other @ seen.imag)[..., 0].movedim(-1, 0)
    F = mr.FFT(u.shape, axes=(1, 2), centred=True)
    u = F.H((1 + M.SPREAD) / (d + M.SPREAD) * F(u)).movedim(0, -1)[..., None]
    want = torch.complex(inverse.mT @ u.real, other.mT @ u.imag)[..., 0]
    got = M(x)
    assert rel(got[:P], want.movedim(-1, 0) * phase) < 2e-2  # in bfloat16
    assert rel(got[P:], x[P:] / 4) < 1e-6
    # Symmetric and positive, which conjugate gradients need.
    z = cplx(*shape, seed=6)
    z[:reals] = z[:reals].real
    one = torch.vdot(z.flatten(), M(x).flatten())
    two = torch.vdot(M(z).flatten(), x.flatten())
    assert abs((one - two).real) < 1e-5 * float(x.norm() * z.norm())
    assert float(torch.vdot(x.flatten(), M(x).flatten()).real) > 0


def test_the_density_of_radial_spokes_in_a_step():
    """``mr.Voxelwise(density=True)`` ends in the same place, in fewer products."""
    from mrlang._model import _Problem

    spatial = (16, 16, 16)
    G = mr.JointCoils(balanced(spatial), 2)
    way = cplx(12, 60, 3, seed=1).real
    way = way / way.norm(dim=-1, keepdim=True)
    k = way[:, :, None] * (torch.arange(32) / 2 - 8)[:, None]
    F = mr.DynamicNUFFT(k.flatten(1, 2), G.oshape) @ G
    x = torch.zeros(G.ishape, dtype=torch.complex64)
    x[:3] = torch.tensor([1.0, 3.0, 1.0])[:, None, None, None]
    maps = torch.ones(2, *spatial, dtype=torch.complex64)
    maps[1] *= torch.linspace(0.5, 1, 16) + 0j
    G.coefficients(x).copy_(mr.cg(G.smooth.N, G.smooth.H(maps), iters=30, lam=1e-6))
    _, N, _ = _Problem(F, F(x)).step(x)
    want = cplx(*G.ishape, seed=5)
    want[:2], want[3:] = want[:2].real, 0
    _, rho, _ = N.within(mr.Voxelwise(), 0.0, False)
    b = N(want) + rho * want
    left = []
    for density in (False, True):
        M, _, _ = N.within(mr.Voxelwise(density=density), 0.0, False)
        S = N + rho * mr.Identity(N.ishape)
        for iters in (25, 300):
            how = dict(iters=iters, tol=1e-6, precond=M)
            left.append(rel(mr.cg(S, b, **how)[:3], want[:3]))
    assert left[2] < 0.6 * left[0]
    assert max(left[1], left[3]) < 2e-2


@pytest.mark.parametrize("smooth", [False, True])
def test_irgnm_preconditioned_within_voxels(smooth, monkeypatch):
    """The minimum of fista, and its gradient by the prior's weight."""
    from mrlang._model import _Problem

    spatial = (6, 8, 10)
    G = mr.JointCoils(balanced(spatial, smooth), 2)
    k = torch.rand(12, 900, 3, generator=torch.manual_seed(1)) - 0.5
    k = k * torch.tensor(spatial[::-1])
    F = mr.DynamicNUFFT(k, G.oshape, toeplitz=False, tolerance=1e-5) @ G
    x0 = torch.zeros(G.ishape, dtype=torch.complex64)
    start = [0.0, 1.0, 1.0] if smooth else [1.0, 3.0, 1.0]
    x0[:3] = torch.tensor(start)[:, None, None, None]
    G.coefficients(x0)[:, 1, 1, 1] = 20.0  # the centre: about as large as the maps
    true = x0 + 0.02 * cplx(*G.ishape, seed=5)
    true[:3] = x0[:3] * (1 + 0.1 * cplx(3, *spatial, seed=6).real)
    y = F(true)
    # A ridge everywhere: without, some directions are flat, and no solver ends.
    P, a = mr.priors, 1e-2
    ridge = torch.ones(1)
    gradient, normal, _ = _Problem(F, y).step(x0)
    b = gradient + normal(x0)

    def energy(x):
        data = (x.conj() * (0.5 * normal(x) - b)).real.sum(dtype=torch.float64)
        rest = x[:3].abs().sum() + 0.5 * (ridge * x.abs().square()).sum()
        return float(data + a * rest)

    monkeypatch.setattr(mr.IRGNMBlock, "_turns", lambda self, k: self.cg_iters)
    found = []
    for more in (dict(precond=mr.Voxelwise(0.01, 30, 10)), dict(cg_iters=300)):
        weight = torch.tensor(1.0, requires_grad=True)
        prior = P.Parts((3, P.L1(weight)), (G.pages, None))
        how = dict(iters=1, alpha=a, alpha_min=a, ridge=ridge, prior=prior)
        x = mr.irgnm(F, y, x0, **how, **more)
        x[:3].abs().square().sum().backward()
        found.append((x.detach(), energy(x.detach()), float(weight.grad)))
    (x, e, g), (want, least, h) = found
    assert abs(e - least) < 1e-4 * (energy(x0) - least)
    assert rel(x[:3], want[:3]) < 1e-2
    assert g == pytest.approx(h, rel=0.01)
    with pytest.raises(ValueError, match="prior"):
        mr.irgnm(F, y, x0, precond=mr.Voxelwise())


def test_a_damped_step_goes_less_far_and_leaves_the_solution():
    G = mr.JointCoils(balanced((12, 14), smooth=True), 2)
    k = torch.rand(12, 60, 2, generator=torch.manual_seed(0)) - 0.5
    F = mr.DynamicNUFFT(k * torch.tensor([14.0, 12.0]), G.oshape) @ G
    x0 = torch.zeros(G.ishape, dtype=torch.complex64)
    x0[1:3] = 1.0
    G.coefficients(x0)[:, 1, 1] = 10.0
    away = cplx(*G.ishape, seed=5)
    away[0] = 0
    y = F(x0 + 0.05 * away)
    P = mr.priors
    prior = P.Parts((1, None), (1, P.RealAbove(0.2)), (1 + G.pages, None))
    ridge = torch.tensor([1.0, 0.0, 0.0] + [1.0] * G.pages).reshape(-1, 1, 1)
    how = dict(alpha=0.01, alpha_min=0.01, ridge=ridge, prior=prior)

    def fit(x, damping, iters=1):
        precond = mr.Voxelwise(0.02, 20, 10, damping, last=0)
        return mr.irgnm(F, y, x, iters=iters, precond=precond, **how)

    free, held = fit(x0, 0.0), fit(x0, 0.1)
    assert (held - x0).norm() < 0.5 * (free - x0).norm()
    assert rel(fit(x0, None), held) < 1e-3  # a smooth map: damped by itself
    end = fit(x0, 0.0, 60)
    assert rel(end, x0) > 0.5
    assert rel(fit(end, 0.1), end) < 5e-3


def test_admm_with_a_prior_on_maps_over_their_norms():
    """What admm gives a prior is the image and the dual: with the norm of these,
    and not of the maps, it ends elsewhere than fista."""
    P = mr.priors
    b = cplx(3, 16, 18, seed=1) + 2.0
    N = mr.Diagonal(1.0 + torch.rand(b.shape, generator=torch.manual_seed(2)))
    maps = P.Successive(
        P.Normalized(P.L1(0.01)), P.Parts((2, P.RealAbove()), (1, None))
    )
    prior = P.Parts((2, None), (3, maps))
    N = mr.Diagonal(torch.cat([N.weights[:2], N.weights]))
    b = torch.cat([b[:2], b])
    want = mr.fista(N, b, prior, step=0.05, iters=1000)
    x = b
    for _ in range(12):  # each with the norms of the one before, as Newton steps
        x = mr.admm(N, b, prior._near(x), rho=0.05, iters=200, cg_iters=10)
    # fista's own norm is of maps that a step has moved: closer the shorter it is.
    assert rel(x, want) < 0.1
    without = mr.admm(N, b, prior, rho=0.05, iters=200, cg_iters=10)
    assert rel(without, want) > 0.5
    zero = P.Normalized(P.L1(0.05))._near(torch.zeros(2, 4, 4))
    v = cplx(2, 4, 4, seed=3)  # nothing to take a norm of
    assert torch.equal(
        zero.prox(v.clone(), 1.0), P.Normalized(P.L1(0.05)).prox(v.clone(), 1.0)
    )


@pytest.mark.parametrize("samples", [40, 600])  # sums along the rows, a grid
def test_maps_stay_within_their_bounds_between_steps(samples, monkeypatch):
    """In 2-D: what admm returns has not been through the prior."""
    G = mr.JointCoils(balanced((12, 14)), 2)
    k = (torch.rand(12, samples, 2) - 0.5) * torch.tensor([14.0, 12.0])
    F = mr.DynamicNUFFT(k, G.oshape) @ G
    x0 = torch.zeros(G.ishape, dtype=torch.complex64)
    x0[:3] = 1.0
    G.coefficients(x0)[:, 1, 1] = 10.0
    P = mr.priors
    prior = P.Parts((2, P.RealAbove(0.9)), (1 + G.pages, None))
    how = dict(iters=2, alpha=0.01, prior=prior, precond=mr.Voxelwise())
    y = F(x0) + 0.05 * cplx(*F.oshape, seed=3)
    x = mr.irgnm(F, y, x0, **how)
    assert float(x[:2].real.min()) >= 0.9 - 1e-6
    assert rel(F(x), y) < rel(F(x0), y)
    # The last step is fista's.
    how |= dict(iters=1, precond=mr.Voxelwise())
    begun = mr.irgnm(F, y, x0, **how)
    how |= dict(precond=None, cg_iters=40, alpha=0.005)
    turns = mr.IRGNMBlock._turns
    monkeypatch.setattr(mr.IRGNMBlock, "_turns", lambda self, k: turns(self, 1))
    assert rel(mr.irgnm(F, y, begun, **how), x) < 1e-3


def series_of(kind: str, maps: int, frames: int, voxels: int):
    """A derivative and signals as the passes over a series take them, and in full."""
    from mrlang._samples import Factors

    s = cplx(frames, voxels, seed=2)
    w = cplx(frames, maps, voxels, seed=3)
    if kind in ("real", "amplitude"):
        w = w.real.to(torch.bfloat16).contiguous()
    full, signals, of = w.to(torch.complex64), s, s
    if kind == "amplitude":
        of = s[0].contiguous()
        signals = full[:, -1] * of
    if kind == "product":
        x, a, b = cplx(maps, voxels, seed=4), *cplx(2, frames, maps, seed=5)
        rate, after = torch.rand(1, voxels), torch.rand(3)
        times = [2, 0, 1, 1, 2]
        w = Factors(x, a, b, after[times], rate)
        full = b[..., None] * torch.exp(-after[times][:, None, None] * rate)
        full = a[..., None] + full
        signals, of = (full * x)[:, 1:].sum(1), None
    return w, of, full, signals


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_few_samples_an_image(weighted, device, monkeypatch):
    """Images with a spoke each go by columns and samples, and take the step
    they take by convolutions."""
    from mrlang._model import _Problem
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamples

    if series_library(device) is None:
        pytest.skip("the module is not built here")
    G = mr.JointCoils(mr.LookLocker(TIMES.to(device), SPATIAL), COILS)
    k = spokes(len(TIMES), 1, device)
    w = cplx(*k.shape[:-1], seed=9, device=device) if weighted else None
    fine = {"tolerance": 1e-6, "upsampling": 2.0}
    fine |= {"psf_tolerance": 1e-6, "psf_upsampling": 2.0}
    F = 0.3 * (mr.DynamicNUFFT(k, G.oshape, w, **fine) @ G)
    x = cplx(*G.ishape, seed=4, device=device)
    x[0] = x[0].abs()
    x[3:] *= 1000
    y = cplx(*F.oshape, seed=5, device=device)
    d = cplx(*G.ishape, seed=6, device=device)
    # The kernels make the derivative themselves, not in bfloat16.
    G.model._approximate = lambda x, _: G.model._evaluate_and_linearize(x)
    found = []
    for most in (16, 0):
        monkeypatch.setattr(FewSamples, "MOST", {device: most})
        problem = _Problem(F, y)
        gradient, normal, J = problem.step(x)
        assert J is None and (problem.framed.few is not None) == (most > 0)
        solved = mr.cg(normal, d, iters=4, lam=0.1)
        found.append((gradient, normal(d), solved))
    for one, other in zip(*found, strict=True):
        assert rel(one, other) < 3e-5
    # The user's choice of a way is followed.
    E = mr.DynamicNUFFT(k, G.oshape, toeplitz=False)
    assert not FewSamples.serves(E.terms, SPATIAL, k.device)


@pytest.mark.parametrize("shape", [(32, 48), (45, 37)])
@pytest.mark.parametrize(
    "where, known", [("cpu", False), ("cpu", True), ("card on the host", True)]
)
def test_few_samples_against_the_sum(where, known, shape, tmp_path):
    """runtime/series.h (`Samples`) against the plain sum over the voxels, by
    the host's module and by the card's kernels compiled for the host.  On a card the
    images of single coils are there only within a kernel with a model inside."""
    import ctypes
    import math

    import card_on_host
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamples, FewSamplesNormal

    stream = () if where == "cpu" else (None,)
    if where == "cpu":
        run = getattr(series_library("cpu"), "mrlang_cpu_samples", None)
    elif card_on_host.COMPILER is not None and card_on_host.RUNTIME.is_dir():
        run = card_on_host.library("series", tmp_path).mrlang_cuda_samples
    else:
        run = None
    if run is None:
        pytest.skip("neither the module nor its sources and a compiler")
    run.argtypes, run.restype = [ctypes.c_void_p] * (5 + len(stream)), ctypes.c_int64
    frames, samples, first = 4, 70, 1  # three images from the second on
    generator = torch.Generator().manual_seed(8)
    k = torch.rand(frames, samples, 2, generator=generator) - 0.5
    k *= torch.tensor(shape[::-1])
    few = FewSamples(mr.DynamicNUFFT(k, (COILS, frames, *shape)).terms)
    S = cplx(COILS, *shape, seed=1)
    N = FewSamplesNormal(few, S if known else COILS, first, frames - first)
    rows, columns = (torch.arange(n) - n // 2 for n in shape)
    turns = k[first:, :, 1, None, None] * rows[:, None] / shape[0]
    turns = (turns + k[first:, :, 0, None, None] * columns / shape[1]).double()
    A = torch.exp(-2j * math.pi * turns).to(torch.complex64)
    u, d = cplx(*N.ishape, seed=4), cplx(*N.samples, seed=5)

    def there(u):
        images = S[:, None] * u if known else u
        return torch.einsum("tjyx,ctyx->tcj", A, images)

    def back(d):
        v = torch.einsum("tjyx,tcj->ctyx", A.conj(), d)
        return (S.conj()[:, None] * v).sum(0) if known else v

    def ran(given, out, *ways):
        p, arrays = N._problem(*ways), (given.data_ptr(), None, out.data_ptr(), None)
        assert run(*arrays, ctypes.byref(p), *stream) == 0
        return out

    energy = few.tables["energy"][first:, None]
    assert rel(ran(u, torch.empty_like(d), True, False, False), there(u)) < 1e-3
    assert rel(ran(d, torch.empty_like(u), False, True, False), back(d)) < 1e-3
    assert rel(ran(d, torch.empty_like(u), False, True, True), back(energy * d)) < 1e-3
    if where == "cpu":  # in place, too
        both = back(energy * there(u))
        assert rel(ran(u, u, True, True, True), both) < 1e-3


def model_and_few_samples(kind, shape, frames):
    """A derivative with its signals between maps and images, and encodings of those."""
    from mrlang._between import Between
    from mrlang._samples import Factors, FewSamples

    maps = 4 if kind == "echoes" else 3
    generator = torch.Generator().manual_seed(8)
    k = torch.rand(frames, 70, 2, generator=generator) - 0.5
    k *= torch.tensor(shape[::-1])
    few = FewSamples(mr.DynamicNUFFT(k, (COILS, frames, *shape)).terms)
    S, s = cplx(COILS, *shape, seed=1), cplx(frames, *shape, seed=2)
    w = cplx(frames, maps, *shape, seed=3)
    w = w.real.to(torch.bfloat16).contiguous() if kind in ("real", "amplitude") else w
    s = s[0] if kind == "amplitude" else s
    if kind in ("decays", "echoes"):
        x, a, b = cplx(maps, *shape, seed=10), *cplx(2, frames, maps, seed=9)
        times, s, how = torch.linspace(0.1, 1, frames), None, {}
        rates = cplx(1, *shape, seed=12).real.abs()
        if kind == "echoes":
            how = {"late": times / 3, "echo": cplx(*shape, seed=11), "signals": 1}
            how |= {"slot": (0,) * maps, "linear": 2}
        w = Factors(x, a, b, times, rates, **how)
    return Between(s, w, S), few


@pytest.mark.parametrize("shape", [(33, 48), (64, 37)])
@pytest.mark.parametrize("kind", ["real", "complex", "decays", "echoes"])
def test_few_samples_with_the_kernels_of_a_model(kind, shape):
    """The kernels between maps and images in the encodings, on some rows and images
    at a time, against the passes one after the other."""
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamplesNormal

    if series_library("cpu") is None:
        pytest.skip("the module is not built here")
    frames = 18  # more than are taken together
    between, few = model_and_few_samples(kind, shape, frames)
    if not between.served():
        pytest.skip("there are no kernels for this derivative")
    z = cplx(between.maps + COILS, *shape, seed=4)
    images = torch.empty((COILS, frames, *shape), dtype=torch.complex64)
    between(0, False, z, images)
    given = cplx(*z.shape, seed=6)
    expected = given.clone()
    between(0, True, expected, FewSamplesNormal(few, COILS)(images))
    N = FewSamplesNormal(few, COILS, between=between)
    assert rel(N.run(z, given, True, True, True), expected) < 1e-5


@pytest.mark.parametrize("rows", [16, 1])
@pytest.mark.parametrize("kind", ["real", "amplitude", "complex", "decays", "echoes"])
def test_few_samples_with_a_model_inside(kind, rows, tmp_path, monkeypatch):
    """The card's kernel that the compiler writes a model into (EmitSpokes.cpp),
    compiled for the host in as many files as for a card, against the host's."""
    import card_on_host
    from mrlang import _between
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamplesNormal

    if series_library("cpu") is None or card_on_host.COMPILER is None:
        pytest.skip("neither the module nor a compiler")
    shape, frames = (33, 48), 3
    between, few = model_and_few_samples(kind, shape, frames)
    if not between.served():
        pytest.skip("there are no kernels for this derivative")
    few.BLOCK = rows, 32
    # Without those of a real card, which other tests may have found.
    found = {k: v for k, v in _between._KERNELS.items() if k[0] != "spokes"}
    monkeypatch.setattr(_between, "_KERNELS", found)
    monkeypatch.setattr(
        _between, "spokes", lambda text: card_on_host.spokes(text, tmp_path)
    )
    host = FewSamplesNormal(few, COILS, between=between)
    card = FewSamplesNormal(few, COILS, between=between)
    card._inside(between.spokes())
    few.stream = lambda: (None,)
    z, given = cplx(between.maps + COILS, *shape, seed=4), cplx(*host.ishape, seed=6)
    d = card.run(z, torch.empty(card.samples, dtype=z.dtype), True, False, True)
    y = card.run(d, given.clone(), False, True, True)
    few.stream = tuple
    assert rel(y, host.run(z, given.clone(), True, True, True)) < 1e-5
    assert rel(y, given) > 0.1  # something was added


@pytest.mark.parametrize("device", DEVICES)
def test_few_samples_seen_by_known_coils(device, monkeypatch):
    """A dynamic series with a spoke an image, through ``mr.Sense``."""
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamples, FewSamplesNormal

    if series_library(device) is None:
        pytest.skip("the module is not built here")
    maps, shape = cplx(COILS, *SPATIAL, seed=1, device=device), (7, *SPATIAL)
    k = spokes(7, 1, device)
    w = cplx(*k.shape[:-1], seed=9, device=device).abs()
    E = mr.Sense(maps, traj=k, weights=w, basis=(None,))
    x = cplx(*shape, seed=2, device=device)
    normal = E.N
    assert any(isinstance(f, FewSamplesNormal) for f in normal._factors())
    # The transforms there and back would be solved for an image at a time, with
    # step lengths of its own, which are other iterates of the same solution.
    monkeypatch.setenv("MRLANG_PLACES", "0")
    solved = mr.cg(E.N, x, iters=4, lam=0.1)
    monkeypatch.setattr(FewSamples, "MOST", {device: 0})
    fine = {"tolerance": 1e-6, "upsampling": 2.0, "toeplitz": False}
    exact = mr.Sense(maps, traj=k, weights=w, basis=(None,), **fine)
    assert rel(normal(x), exact.H(exact(x))) < 1e-3
    # A function is solved as a whole; of an operator on the images one by one, each
    # image may be, in steps of its own.
    whole = mr.cg(lambda v: exact.H(exact(v)), x, iters=4, lam=0.1)
    assert rel(solved, whole) < 1e-3


def test_a_last_step_of_fista_is_for_slices():
    """In volumes it costs products and ends further from the truth."""
    assert mr.Voxelwise().ending((64, 64)) == 40
    assert mr.Voxelwise().ending((64, 64, 64)) == 0
    assert mr.Voxelwise(last=7).ending((64, 64, 64)) == 7


@pytest.mark.parametrize("model", ["looklocker", "T1", "echoes", "field"])
def test_the_next_derivative_goes_into_the_arrays_of_the_last(model):
    """A solver's plans for a derivative stay good for the next one, which has the same
    numbers as one made anew; an earlier point is not written into."""
    shape, times = (6, 5), [0.1, 0.4, 0.9, 1.7]
    if model == "looklocker":
        M = mr.LookLocker(times, shape)
    elif model == "T1":
        M = mr.LookLockerT1(times, shape, tr=0.01, flip=0.1)
    else:
        M = mr.MultiEcho([1e-3, 3e-3, 5e-3], shape, field=model == "field")
    g = torch.Generator().manual_seed(4)
    a, b = torch.randn(2, *M.ishape, dtype=torch.complex64, generator=g).abs() + 0.5j
    first = a.clone()
    y, J = M._approximate(a, None)
    program = J.H @ J
    d = torch.randn(M.ishape, dtype=torch.complex64, generator=g)
    before = program(d).clone()  # retain the old result, even if output is reused
    arrays = [f.weights.data_ptr() for f in J._factors() if hasattr(f, "weights")]
    y, again = M._approximate(b, J)
    want, new = M._approximate(b, None)
    assert again is J and torch.equal(a, first)
    assert arrays == [
        f.weights.data_ptr() for f in J._factors() if hasattr(f, "weights")
    ]
    assert torch.equal(y, want) and torch.equal(J(d), new(d))
    assert torch.equal(J.H(y), new.H(y))
    # Exercise the already planned composite, not just its individual factors.
    # A stale output must be distinguishable from the fresh derivative.
    expected = (new.H @ new)(d)
    assert rel(before, expected) > 2e-6
    assert rel(program(d), expected) < 2e-6
    # One of another shape or kind is left alone.
    other = mr.LookLocker(times[:2], shape)._approximate(
        torch.ones(3, *shape) + 0j, None
    )[1]
    assert M._approximate(b, other)[1] is not other
