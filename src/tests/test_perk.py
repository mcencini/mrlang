"""Regression with kernels (PERK), against its sums written in PyTorch."""

import math

import mrlang as mr
import pytest
import torch
from equations_on_host import card  # noqa: F401
from mrlang import _formula, tools
from mrlang._runtime import formula_library

pytestmark = pytest.mark.skipif(
    formula_library("cpu") is None, reason="the module is not built"
)
WHERE = ["cpu", "card on host"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(params=WHERE)
def device(request, monkeypatch):
    if request.param == "card on host":
        run = request.getfixturevalue("card")
        monkeypatch.setattr(_formula, "_start", lambda kind: run)
        monkeypatch.setattr(_formula, "_by_input", lambda device: True)
        return torch.device("cpu")
    return torch.device(request.param)


def draws(count, K, turning, seed=0):
    """Signals of spoiled echoes, the values they stand for, and a known one that the
    first echo depends on."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(count, 3, dtype=torch.float64, generator=g)
    rate, share, known = 0.3 + 1.5 * u[:, 0], 0.2 + 0.6 * u[:, 1], 0.7 + 0.6 * u[:, 2]
    t = torch.arange(K, dtype=torch.float64) * 3 / K
    s = known[:, None] * share[:, None] * torch.exp(-rate[:, None] * t)
    s = s + (1 - share[:, None]) * torch.exp(-0.1 * t)
    if turning:
        s = s * torch.exp(1j * share[:, None] * t)
    return s, torch.stack([rate, share], 1), known


def plain(train, s, known):
    """The same for ``(voxels, K)``, in double precision."""
    made = train._made
    main = made["main"]
    n = torch.linalg.vector_norm(s, dim=1)
    c = s @ main.conj().to(s)
    p = c / c.abs()
    x = p.conj()[:, None] * s / n[:, None]
    z = torch.cat([x.real, x.imag], 1) if train.complex else x.real
    z = torch.cat([z, known.mT], 1) if known is not None else z
    angle = 2 * math.pi * (z @ made["turns"].mT + made["shift"])
    y = made["centre"] + torch.cos(angle) @ made["weight"]
    return y[:, :-1].mT, n * p * y[:, -1]


@pytest.mark.parametrize("K, known", [(1, 1), (5, 0), (6, 1), (40, 2)])
@pytest.mark.parametrize(
    "turning, paired",
    [(False, False), (False, True), (True, True)],
    ids=["real", "real training", "complex"],
)
@pytest.mark.parametrize("values", [2, 9])
def test_values_density_and_gradient_are_those_of_the_sums(
    device, K, known, turning, paired, values
):
    s, wanted, b = draws(500, K, turning)
    wanted = wanted.repeat(1, 5)[:, :values]
    knowns = torch.stack([b, b**2], 1)[:, :known] if known else None
    train = tools.PERK(s, wanted, knowns, features=70, noise=0.01, ridge=1e-3)
    g = torch.Generator().manual_seed(3)
    kind = torch.complex128 if paired else torch.float64
    x = s[:201] * torch.randn(201, 1, dtype=kind, generator=g)
    x = x + 0.02 * torch.randn(x.shape, dtype=kind, generator=g)
    here = knowns[:201].mT if known else None
    weights = torch.randn(values, 201, dtype=torch.float64, generator=g)
    pull = torch.randn(201, dtype=kind, generator=g)

    def misfit(found):
        a, b = found[1], pull.to(found[1])
        return (found[0] * weights.to(found[0])).sum() + (a.conj() * b).real.sum()

    exact = x.clone().requires_grad_()
    right = plain(train, exact, here)
    misfit(right).backward()
    # (3, K, 67), so that the axis is one in the middle.
    image = x.view(3, 67, K).movedim(-1, 1).to(device)
    image = image.to(torch.complex64 if paired else torch.float32).requires_grad_()
    maps = here.view(known, 3, 67) if known else None
    found = train(image, axis=1, known=maps)
    assert found.values.shape == (values, 3, 67) and found.scale.shape == (3, 67)
    flat = found.values.flatten(1), found.scale.flatten()
    misfit(flat).backward()
    for a, b in zip(flat, right, strict=True):
        assert (a.detach().cpu() - b).norm() < 1e-4 * b.norm()
    back = image.grad.cpu().movedim(1, -1).reshape(201, K)
    assert (back - exact.grad).norm() < 3e-4 * exact.grad.norm()


@pytest.mark.parametrize("output", [0, 1], ids=["values", "scale"])
@pytest.mark.parametrize(
    "turning, paired", [(False, False), (False, True), (True, True)]
)
def test_second_derivative_includes_the_mapping(output, turning, paired):
    s, wanted, b = draws(500, 5, turning)
    train = tools.PERK(s, wanted, b, features=70, noise=0.01, ridge=1e-3)
    kind = torch.complex64 if paired else torch.float32
    x = s[:12].to(kind)
    gen = torch.Generator().manual_seed(294)
    x = x + 0.02 * torch.randn(x.shape, dtype=kind, generator=gen)
    d = torch.randn(x.shape, dtype=kind, generator=gen)
    known = b[:12].float()

    def gradient(at, record, reference=False):
        at = at.detach().requires_grad_()
        if reference:
            y = plain(train, at, known.double()[None])[output]
        else:
            image = at.view(3, 4, 5).movedim(-1, 1)
            y = train(image, axis=1, known=known.view(3, 4))[output]
        # The direct path through x can hide a missing derivative of the map.
        loss = (at.abs().square().sum() + y.abs().square().sum()) / 2
        (g,) = torch.autograd.grad(loss, at, create_graph=record)
        if not record:
            return g
        (h,) = torch.autograd.grad(g, at, d.to(at))
        return g.detach(), h

    g, h = gradient(x, True)
    full = x.to(torch.complex128 if paired else torch.float64)
    first, second = gradient(full, True, reference=True)
    assert (g - first).norm() < 3e-4 * first.norm()
    assert (h - second).norm() < 3e-4 * second.norm()

    # Difference the ordinary native gradient, which does not record the equation.
    errors = []
    for step in (1e-3, 3e-4, 1e-4):
        plus, minus = (gradient(x + a * d, False) for a in (step, -step))
        errors.append(((plus - minus) / (2 * step) - h).norm() / h.norm())
    assert max(errors) < 0.01


def test_second_derivative_follows_the_air_branch():
    s, wanted, _ = draws(500, 5, True)
    train = tools.PERK(s, wanted, features=70)
    x = torch.zeros(5, dtype=torch.complex64, requires_grad=True)
    values, scale = train(x)
    (g,) = torch.autograd.grad(values.sum() + scale.real, x, create_graph=True)
    (h,) = torch.autograd.grad(g.real.sum(), x)
    torch.testing.assert_close(g, torch.zeros_like(g))
    torch.testing.assert_close(h, torch.zeros_like(h))


def test_forward_mode_is_still_refused():
    s, wanted, _ = draws(500, 5, False)
    train = tools.PERK(s, wanted, features=70)
    with torch.autograd.forward_ad.dual_level():
        x = torch.autograd.forward_ad.make_dual(s[0].float(), s[1].float())
        with pytest.raises(NotImplementedError):
            train(x)


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
def test_mapping_precision_does_not_follow_pytorchs_default(device, kind):
    s, wanted, b = draws(300, 5, kind.is_complex)
    # Keep the trained model fixed, not the dtype of the training draws.
    train = tools.PERK(s, wanted, b, features=20, noise=0.01)
    image = s[:30].mT.to(device, kind)
    known = b[:30].to(device, torch.float32)

    def mapped():
        x = image.clone().requires_grad_()
        found = train(x, known=known)
        loss = found.values.square().sum() + found.scale.abs().square().sum()
        (back,) = torch.autograd.grad(loss, x)
        return found.values, found.scale, back

    want = mapped()
    default = torch.get_default_dtype()
    try:
        for dtype in (torch.float32, torch.float64, torch.float16):
            torch.set_default_dtype(dtype)
            got = mapped()
            assert got[0].dtype == torch.float32
            assert got[1].dtype == got[2].dtype == kind
            for x, y in zip(got, want, strict=True):
                assert torch.equal(x, y)
    finally:
        torch.set_default_dtype(default)


def test_scaling_and_turning_an_image_leaves_its_values(device):
    s, wanted, _ = draws(3000, 8, True)
    train = tools.PERK(s, wanted, noise=0.005)
    x = s[:100].mT.to(device)
    a, b = train(x), train(1e4 * torch.exp(torch.tensor(2j)) * x)
    assert (a.values - b.values).abs().max() < 1e-3
    turned = 1e4 * torch.exp(torch.tensor(2j)) * a.scale
    assert (turned - b.scale).norm() < 1e-4 * b.scale.norm()


def test_the_training_finds_values_and_density(device):
    s, wanted, b = draws(20000, 8, False)
    train = tools.PERK(s, wanted, b, noise=1e-3, seed=1)
    s, wanted, b = draws(2000, 8, False, seed=5)
    density = torch.linspace(1, 3, 2000, dtype=torch.float64)
    g = torch.Generator().manual_seed(2)
    x = density * s.mT
    x = x + 1e-3 * density * torch.randn(x.shape, dtype=x.dtype, generator=g)
    found = train(x.to(device), known=b.to(device))
    error = (found.values.cpu().mT - wanted).std(0) / wanted.std(0)
    assert float(error.max()) < 0.2
    assert float((found.scale.cpu() / density - 1).abs().median()) < 0.02


def test_air_and_what_is_not_contiguous(device):
    s, wanted, _ = draws(1000, 4, True)
    train = tools.PERK(s, wanted, features=50)
    x = s[:60].view(6, 10, 4).to(device, torch.complex64)
    x[2] = 0
    whole = train(x.contiguous(), axis=-1)
    assert bool(torch.isfinite(whole.values).all()) and not bool(whole.scale[2].any())
    split = train(x.mT.conj().resolve_conj().conj(), axis=1)
    # Not to the bit: with our AVX2 kernels the two layouts are 1e-6 apart.
    assert (whole.values - split.values).abs().max() < 1e-5 * whole.values.abs().max()
    y = x.clone().requires_grad_()
    train(y, axis=-1).values.sum().backward()
    assert bool(torch.isfinite(torch.view_as_real(y.grad)).all())
    assert not bool(y.grad[2].any())


def test_what_cannot_be_is_refused():
    s, wanted, b = draws(100, 4, False)
    with pytest.raises(ValueError, match="signals"):
        tools.PERK(s, wanted[:50])
    with pytest.raises(ValueError, match="width"):
        tools.PERK(s, wanted, width=0.0)
    with pytest.raises(ValueError, match="zero"):
        tools.PERK(0 * s, wanted)
    train = tools.PERK(s, wanted, b, features=10)
    with pytest.raises(ValueError, match="known"):
        train(torch.ones(4, 7))
    with pytest.raises(ValueError, match="numbers"):
        train(torch.ones(5, 7), known=torch.ones(7))


def test_a_reconstruction_ends_with_the_maps_of_a_dictionary(device):
    """Fingerprinting from undersampled k-space: coefficients of the signals' basis by
    CG, then T1 and T2 by the regression, near those of a fine dictionary."""
    g = torch.Generator().manual_seed(0)
    pulses = torch.arange(200) / 200
    flips = 10 + 50 * torch.sin(math.pi * 4 * pulses).abs()
    sequence = mr.MRF(flips, TR=12.0, TI=20.0, states=16)
    u = torch.rand(6000, 2, generator=g)
    T1 = 300 * 7 ** u[:, 0]
    T2 = 30 * 5 ** u[:, 1]
    signals = sequence(T1=T1, T2=T2)
    signals = signals.mT if signals.shape[0] == 200 else signals
    basis = torch.linalg.svd(signals.to(torch.complex64), full_matrices=False)[2][:5]
    small = signals.to(torch.complex64) @ basis.mH
    n = 32
    zone = torch.arange(n) // 11
    t1 = torch.tensor([500.0, 900.0, 1500.0])[zone][:, None].expand(n, n)
    t2 = torch.tensor([50.0, 80.0, 110.0])[zone][None].expand(n, n)
    truth = sequence(T1=t1.reshape(-1), T2=t2.reshape(-1))
    truth = truth if truth.shape[0] == 200 else truth.mT
    truth = truth.to(torch.complex64).reshape(200, n, n)
    density = 1 + 0.3 * torch.rand(n, n, generator=g)
    lines = torch.stack([torch.randperm(n, generator=g)[:8] for _ in range(200)])
    mask = torch.zeros(200, n, 1).scatter_(1, lines[..., None], 1.0)
    F = torch.fft.fft2(density * truth, norm="ortho") * mask

    def normal(c):
        k = torch.fft.fft2(torch.einsum("kt,kxy->txy", basis, c), norm="ortho") * mask
        return torch.einsum(
            "kt,txy->kxy", basis.conj(), torch.fft.ifft2(k, norm="ortho")
        )

    right = torch.einsum("kt,txy->kxy", basis.conj(), torch.fft.ifft2(F, norm="ortho"))
    x, r = torch.zeros_like(right), right
    p, rr = r, r.abs().square().sum()
    for _ in range(60):
        q = normal(p)
        a = rr / (p.conj() * q).real.sum()
        x, r = x + a * p, r - a * q
        rr, old = r.abs().square().sum(), rr
        p = r + rr / old * p
    noise = 2e-3 * float(torch.linalg.vector_norm(small, dim=1).mean())
    train = tools.PERK(small, torch.stack([T1, T2], 1).log(), noise=noise)
    found = train(x.to(device))
    maps = found.values.exp().cpu()
    for value, right in ((maps[0], t1), (maps[1], t2)):
        assert float((value / right - 1).abs().median()) < 0.05
    assert float((found.scale.abs().cpu() / density - 1).abs().median()) < 0.03
