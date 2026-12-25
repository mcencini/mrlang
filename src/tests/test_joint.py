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
    monkeypatch.setattr(FrameByFrame, "by_formula", lambda _: False)
    M = mr.LookLocker(TIMES.to(device), SPATIAL)
    G = mr.JointCoils(M, COILS)
    k = spokes(len(TIMES), 3, device)
    apart = [1] * 16
    if together == 6:  # the encodings an image each, the passes together
        if not hasattr(series_library(device), f"mrlang_{device}_series_apart"):
            pytest.skip("the module is not built here")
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
    # Images whose own normal operators are of a form that joins go together.  On
    # a card those of this size may be pair kernels, and go one by one.
    counts = [n for _, n, _, _ in problem.framed.groups()]
    assert counts == (apart if together != 5 else [5, 5, 5, 1]) or (
        device == "cuda" and counts == [1] * 16  # an older library
    )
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
    from mrlang._samples import Factors, FewSamples

    if not Factors.serves(device):
        pytest.skip("the module is not built here")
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


@pytest.mark.parametrize("reals", [0, 1, 2, 3])
def test_within_voxels_is_the_inverse(reals):
    from mrlang._precond import WithinVoxels

    P, spatial = 3, (4, 5)
    a = torch.randn(P, 5, *spatial, generator=torch.manual_seed(1))
    whole = torch.einsum("ik...,jk...->ij...", a, a)
    whole += 0.5 * torch.eye(P)[..., None, None]
    B = torch.stack([whole[i, j] for i in range(P) for j in range(i + 1)])
    phase = torch.sgn(cplx(*spatial, seed=2))
    M = WithinVoxels(
        (P + 2, *spatial), B, [*range(reals, P), *range(reals)], reals, phase, 4.0
    )
    x = cplx(P + 2, *spatial, seed=3)
    C = P - reals  # complex maps, last in x and first in the matrix
    x[:reals] = x[:reals].real
    seen = torch.cat([x[reals:P] * phase.conj(), x[:reals]])
    want = torch.linalg.solve(whole.movedim((0, 1), (-2, -1)), seen.real.movedim(0, -1))
    got = M(x)
    turned = torch.cat([got[reals:P] * phase.conj(), got[:reals]])
    assert rel(turned.real, want.movedim(-1, 0)) < 2e-2  # in bfloat16
    assert not reals or float(got[:reals].imag.abs().max()) == 0
    if C:
        block = whole[:C, :C].movedim((0, 1), (-2, -1))
        want = torch.linalg.solve(block, seen[:C].imag.movedim(0, -1))
        assert rel(turned[:C].imag, want.movedim(-1, 0)) < 2e-2
    assert rel(got[P:], x[P:] / 4) < 1e-6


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


@pytest.mark.parametrize("real", [True, False])
def test_the_pass_of_a_card_on_the_host(real, tmp_path):
    """runtime/cuda/series.cu against PyTorch, and the host's module with it."""
    import ctypes

    import card_on_host
    from mrlang._joint import Seen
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
        for way, given, want in (
            (0, z, images),
            (1, v, back),
            (2, z, images),
            (3, v, back),
        ):
            gather, apart = way & 1, way & 2  # apart: the coils of an image together
            if apart and stream == () and not hasattr(host, "mrlang_cpu_series_apart"):
                continue  # a library of before
            if apart and gather:
                given = given.transpose(0, 1).contiguous()
            elif apart:
                want = want.transpose(0, 1)
            out = z.clone() if gather else torch.empty(want.shape) + 0j
            at = [t.data_ptr() for t in (S, s, w)]
            p = Seen(*at, 0.5, maps, COILS, frames, voxels, real, way)
            arrays = (given.data_ptr(), None, out.data_ptr(), None)
            assert run(*arrays, ctypes.byref(p), *stream) == 0
            assert rel(out, want) < 1e-5


@pytest.mark.parametrize("maps", [2, 3, 4])
@pytest.mark.parametrize("kind", ["complex", "real", "amplitude", "product"])
def test_images_of_a_coil_together_on_the_host(kind, maps, tmp_path):
    """The same for several images of one coil, which a card's kernel for 3 or 4
    maps takes in one thread: matrices, the signal as the last of them times an
    amplitude, and both made of the maps."""
    import ctypes

    import card_on_host
    from mrlang._joint import Seen, _series_at
    from mrlang._runtime import series_library
    from mrlang._samples import Factors

    runs, host = [], series_library("cpu")
    if hasattr(host, "mrlang_cpu_series_together"):
        runs.append((host.mrlang_cpu_series, ()))
    if card_on_host.COMPILER is not None and card_on_host.RUNTIME.is_dir():
        runs.append((card_on_host.build("series", tmp_path), (None,)))
    if not runs:
        pytest.skip("neither the module nor its sources and a compiler")
    frames, voxels = 5, 700
    S, s = cplx(1, voxels, seed=1), cplx(frames, voxels, seed=2)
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
        at = torch.tensor([[0, t] for t in times])
        w = Factors(None, None, x, a, b, at, [0] * maps, 0, 1, rate, after)
        full = b[..., None] * torch.exp(-after[times][:, None, None] * rate)
        full = a[..., None] + full
        signals, of = (full * x)[:, 1:].sum(1), None
    z = cplx(maps + 1, voxels, seed=6)
    images = S * torch.einsum("tmv,mv->tv", full, z[:maps]) + signals * z[maps]
    v = cplx(frames, voxels, seed=7)
    back = torch.einsum("tmv,v,tv->mv", full.conj(), S[0].conj(), v)
    back = z + 0.5 * torch.cat([back, (signals.conj() * v).sum(0, keepdim=True)])
    at, real = _series_at(of, w, 0)
    for run, stream in runs:
        run.argtypes = [ctypes.c_void_p] * (5 + len(stream))
        for gather, given, want in ((0, z, images), (1, v, back)):
            way = gather | (4 if kind == "amplitude" else 0)
            out = z.clone() if gather else torch.empty(want.shape) + 0j
            p = Seen(S.data_ptr(), *at, 0.5, maps, 1, frames, voxels, real, way)
            arrays = (given.data_ptr(), None, out.data_ptr(), None)
            assert run(*arrays, ctypes.byref(p), *stream) == 0
            assert rel(out, want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_few_samples_an_image(weighted, device, monkeypatch):
    """Images with a spoke each go by columns and samples, and take the step
    they take by convolutions."""
    from mrlang._model import _Problem
    from mrlang._runtime import series_library
    from mrlang._samples import Factors, FewSamples

    if not hasattr(series_library(device), f"mrlang_{device}_few_samples"):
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
    if Factors.serves(device):
        G.model._approximate = lambda x, _: G.model._evaluate_and_linearize(x)
    found = []
    for most in (16, 0):
        monkeypatch.setattr(FewSamples, "MOST", {device: most})
        gradient, normal, J = _Problem(F, y).step(x)
        assert J is None and (normal.few is not None) == (most > 0)
        solved = mr.cg(normal, d, iters=4, lam=0.1)
        found.append((gradient, normal(d), solved))
    for one, other in zip(*found, strict=True):
        assert rel(one, other) < 3e-5
    # The user's choice of a way is followed.
    E = mr.DynamicNUFFT(k, G.oshape, toeplitz=False)
    assert not FewSamples.serves(E.terms, SPATIAL, k.device)


@pytest.mark.parametrize("shape", [(32, 48), (45, 37)])
@pytest.mark.parametrize("kind", ["real", "complex", "a product", "decays"])
@pytest.mark.parametrize("where", ["cpu", "card on the host"])
def test_few_samples_against_the_sum(where, kind, shape, tmp_path):
    """runtime/series.h (`Samples`) against the plain sum over the voxels, by
    the host's module and by the card's kernels compiled for the host."""
    import ctypes
    import math

    import card_on_host
    from mrlang._runtime import series_library
    from mrlang._samples import Factors, FewSamples, Seen

    stream = () if where == "cpu" else (None,)
    if where == "cpu":
        library = series_library("cpu")
        run = getattr(library, "mrlang_cpu_few_samples", None)
        if kind in ("a product", "decays") and not Factors.serves("cpu"):
            run = None
    elif card_on_host.COMPILER is not None and card_on_host.RUNTIME.is_dir():
        library = card_on_host.library("series", tmp_path)
        run = library.mrlang_cuda_few_samples
    else:
        run = None
    if run is None:
        pytest.skip("neither the module nor its sources and a compiler")
    run.argtypes, run.restype = [ctypes.c_void_p] * (5 + len(stream)), ctypes.c_int64
    maps, frames, samples, voxels = 3, 2, 70, math.prod(shape)
    size = torch.tensor(shape[::-1])
    generator = torch.Generator().manual_seed(8)
    k = (torch.rand(frames, samples, 2, generator=generator) - 0.5) * size
    E = mr.DynamicNUFFT(k, (COILS, frames, *shape))
    few = FewSamples(E.terms)
    S, s = cplx(COILS, voxels, seed=1), cplx(frames, voxels, seed=2)
    w = cplx(frames, maps, voxels, seed=3)
    w = w.real.to(torch.bfloat16).contiguous() if kind == "real" else w
    seen = Seen(*[t.data_ptr() for t in (S, s, w)], 1.0, maps, COILS, frames, voxels)
    seen.real = kind == "real"
    if kind in ("a product", "decays"):  # one map of the signal, two of its parts
        L, D, x = (cplx(n, voxels, seed=10 + n) for n in (2, 4, 3))
        D, a, b = D.real.reshape(2, 2, voxels), *cplx(2, frames, maps, seed=9)
        at, slot = [[1, 0], [0, 1]], [0, 1, 0]
        made = Factors(L, D, x, a, b, at, slot, 1, 1)
        if kind == "decays":  # computed there, for one echo that is not given
            rates, after = 20 * D[0].abs() - 1, torch.tensor([0.3, 0.02])
            L, D = torch.ones_like(L), torch.exp(-after[:, None, None] * rates)
            made = Factors(None, None, x, a, b, at, slot, 1, 1, rates, after)
        seen.real, seen.s = Factors.REAL, None
        seen.w = ctypes.addressof(made.of(0))
        for t, (e, i) in enumerate(at):
            w[t] = L[e] * (a[t][:, None] + b[t][:, None] * D[i, slot])
            s[t] = (w[t, 1:] * x[1:]).sum(0)
            w[t, 0] = a[t, 0] * s[t]

    rows, columns = (torch.arange(n) - n // 2 for n in shape)
    turns = k[..., 1, None, None] * rows[:, None] / shape[0]
    turns = (turns + k[..., 0, None, None] * columns / shape[1]).double()
    A = torch.exp(-2j * math.pi * turns).flatten(2).to(torch.complex64)
    z, d = cplx(maps + COILS, voxels, seed=4), cplx(frames, COILS, samples, seed=5)
    full = w.to(torch.complex64)
    images = S[:, None] * torch.einsum("tmv,mv->tv", full, z[:maps])
    images += s * z[maps:, None]
    there = torch.einsum("tjv,ctv->tcj", A, images)

    def back(d):
        v = torch.einsum("tjv,tcj->ctv", A.conj(), d)
        onto = torch.einsum("tmv,cv,ctv->mv", full.conj(), S.conj(), v)
        return z + torch.cat([onto, (s.conj() * v).sum(1)])

    def ran(given, out, *ways):
        p = few.problem(seen, *ways)
        arrays = (given.data_ptr(), None, out.data_ptr(), None)
        assert run(*arrays, ctypes.byref(p), *stream) == 0
        return out

    energy = few.tables["energy"][:, None]
    assert rel(ran(z, torch.empty_like(d), True, False, False), there) < 1e-3
    assert rel(ran(d, z.clone(), False, True, False), back(d)) < 1e-3
    assert rel(ran(d, z.clone(), False, True, True), back(energy * d)) < 1e-3
    if where == "cpu":
        both = ran(z, z.clone(), True, True, True)
        assert rel(both - z, back(energy * there) - z) < 1e-3
    # The passes over the voxels, for encodings with more samples.
    run = getattr(library, f"mrlang_{'cpu' if where == 'cpu' else 'cuda'}_series")
    run.argtypes, run.restype = [ctypes.c_void_p] * (5 + len(stream)), ctypes.c_int64
    v, seen.factor = cplx(*images.shape, seed=6), 2.0
    onto = torch.einsum("tmv,cv,ctv->mv", full.conj(), S.conj(), 2 * v)
    onto = z + torch.cat([onto, (s.conj() * 2 * v).sum(1)])
    ways = (0, z, torch.empty_like(v), images), (1, v, z.clone(), onto)
    for seen.gather, given, out, want in ways:
        arrays = (given.data_ptr(), None, out.data_ptr(), None)
        assert run(*arrays, ctypes.byref(seen), *stream) == 0
        assert rel(out, want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_few_samples_seen_by_known_coils(device, monkeypatch):
    """A dynamic series with a spoke an image, through ``mr.Sense``."""
    from mrlang._runtime import series_library
    from mrlang._samples import FewSamples, FewSamplesNormal

    if not hasattr(series_library(device), f"mrlang_{device}_few_samples"):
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
