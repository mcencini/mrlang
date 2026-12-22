"""DRUNet, WCRR and the solver for smooth regularizers."""

import mrlang as mr
import pytest
import torch

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"),
    ),
]


@pytest.fixture(autouse=True)
def _exact_convolutions(monkeypatch):
    """cuDNN rounds float32 convolutions to TF32 (three digits) by default."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def image(*shape, device="cpu"):
    torch.manual_seed(0)
    x = torch.zeros(shape, dtype=torch.complex64)
    x[..., 3:-4, 4:-3, 2:-5] = 0.6 + 0.3j
    return (x + 0.05 * torch.randn(shape, dtype=torch.complex64)).to(device)


# --- DRUNet --------------------------------------------------------------------------


@pytest.mark.parametrize("spatial", [2, 3])
def test_drunet_scales_with_its_input_and_takes_any_size(spatial):
    torch.manual_seed(0)
    net = mr.nets.DRUNet(2, (4, 8, 12), blocks=1, spatial=spatial).requires_grad_(False)
    x = torch.randn(2, 2, *(13, 16, 9)[:spatial])
    out = net(x, torch.tensor([0.1, 0.2]))
    assert out.shape == x.shape
    assert rel(net(3 * x, torch.tensor([0.3, 0.6])), 3 * out) < 1e-5
    assert rel(net(x[1:], 0.2), out[1:]) < 1e-5


def test_drunet_has_the_parameter_names_of_the_published_weights():
    net = mr.nets.DRUNet(2)
    names = net.state_dict()
    assert sum(p.numel() for p in net.parameters()) == 96_543_168
    assert len(names) == 64
    assert names["m_head.weight"].shape == (64, 3, 3, 3, 3)
    assert names["m_down1.0.res.0.weight"].shape == (64, 64, 3, 3, 3)
    assert names["m_down1.4.weight"].shape == (128, 64, 2, 2, 2)
    assert names["m_up3.0.weight"].shape == (512, 256, 2, 2, 2)


@pytest.mark.parametrize("device", DEVICES)
def test_drunet_in_the_denoiser(device):
    torch.manual_seed(0)
    net = mr.nets.DRUNet(2, (4, 8), blocks=1).requires_grad_(False)
    x = image(20, 24, 18)
    D = mr.Denoiser(net, patch=16, device=device, randshift=False)
    whole = mr.Denoiser(net, patch=None, device="cpu")
    assert D(x, 0.1).shape == x.shape
    exact = mr.Denoiser(net, patch=None, device=device)(x, 0.1)
    assert rel(exact, whole(x, 0.1)) < (2e-2 if device == "cuda" else 1e-6)


# --- WCRR ----------------------------------------------------------------------------


def as_published(net, x, sigma):
    """Energy and gradient as in the original: the image is turned, not the filters."""
    energy, total = 0, 0
    one = mr.nets.WCRR(rotations=False)
    one.load_state_dict(net.state_dict())
    one.requires_grad_(False).to(x.device)
    for dims in (None, (-3, -2), (-3, -1), (-2, -1)):
        turned = x if dims is None else x.rot90(1, dims)
        e, g = one.both(turned, sigma)
        energy = energy + e / 4
        total = total + (g if dims is None else g.rot90(-1, dims)) / 4
    return energy, total


@pytest.mark.parametrize("device", DEVICES)
def test_wcrr_energy_and_gradient(device):
    net = mr.nets.WCRR.pretrained().to(device)
    x = image(1, 14, 12, 13, device=device)
    x = torch.stack([x.real, x.imag], 1)
    energy, g = net.both(x, 0.03)
    energy2, g2 = as_published(net, x, 0.03)
    assert rel(g, g2) < 1e-5 and rel(energy, energy2) < 1e-5
    # Recorded once with the original code, on another image (a ramp).
    ramp = torch.linspace(0, 1, 2 * 8**3, device=device).reshape(1, 2, 8, 8, 8)
    assert float(net.energy(ramp, 0.03)) == pytest.approx(RAMP[0], rel=1e-4)
    assert float(net.gradient(ramp, 0.03).norm()) == pytest.approx(RAMP[1], rel=1e-4)
    # The gradient is that of the energy.
    y = x.clone().requires_grad_()
    (auto,) = torch.autograd.grad(net.energy(y, 0.03).sum(), y)
    assert rel(g, auto) < 1e-4


RAMP = (1.089067, 0.2647873)


@CUDA
@pytest.mark.parametrize("sigma", [0.03, torch.tensor([0.03, 0.07])])
def test_the_kernel_for_few_channels_is_the_convolutions(sigma, monkeypatch):
    net = mr.nets.WCRR.pretrained().cuda()
    x = 0.3 * torch.randn(2, 2, 17, 13, 21, device="cuda")
    assert net._compiled(x)
    fast = (
        *net.both(x, sigma, slice(3, 9)),
        net.energy(x, sigma),
        net.gradient(x, sigma),
    )
    monkeypatch.setattr(net, "_compiled", lambda x: False)
    slow = (
        *net.both(x, sigma, slice(3, 9)),
        net.energy(x, sigma),
        net.gradient(x, sigma),
    )
    for a, b in zip(fast, slow, strict=True):
        assert rel(a, b) < 1e-5


def test_wcrr_in_slabs_is_the_same(monkeypatch):
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.5, 0.04, scale=2.0)
    x = image(2, 20, 12, 13)
    value, g = prior._both(x)
    seen = []
    both = prior.net.both
    monkeypatch.setattr(
        prior.net, "both", lambda x, *a: seen.append(x.shape[2]) or both(x, *a)
    )
    monkeypatch.setattr(prior, "_slabs", lambda *_: [(0, 7), (7, 8), (8, 20)])
    value2, g2 = prior._both(x)
    assert seen == 2 * [13, 13, 18]
    assert rel(g2, g) < 1e-6 and float(value2) == pytest.approx(float(value))


def test_slabs_follow_the_memory(monkeypatch):
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.5, 0.04)
    x = torch.zeros(1, 200, 64, 64, dtype=torch.complex64)
    from mrlang import _stream

    for free, parts in ((1 << 34, 1), (1 << 27, 3)):
        monkeypatch.setattr(_stream, "free_memory", lambda _, free=free: free)
        slabs = prior._slabs(x, torch.device("cpu"))
        assert len(slabs) >= parts and slabs[0][0] == 0 and slabs[-1][1] == 200
        assert all(a[1] == b[0] for a, b in zip(slabs[:-1], slabs[1:], strict=True))
    thick = max(b - a for a, b in slabs) + 4 * prior.net.reach
    assert thick * prior.net.slab_bytes(64 * 64) <= (1 << 27) * 0.8


class Quadratic(torch.nn.Module):
    """An energy only: its gradient comes from automatic differentiation."""

    def energy(self, x, sigma):
        return 0.5 * sigma * (x * x).sum((1, 2, 3, 4))


@pytest.mark.parametrize("device", DEVICES)
def test_nmapg_solves_a_linear_problem(device):
    torch.manual_seed(0)
    shape = (12, 10, 14)
    maps = torch.randn(4, *shape, dtype=torch.complex64, device=device)
    A = mr.Sense(maps, mask=(torch.rand(shape, device=device) < 0.6))
    x = image(*shape, device=device)
    b = A.H(A(x))
    prior = mr.priors.SmoothPrior(Quadratic(), 1.0, 0.3)
    exact = mr.cg(A.N, b, lam=0.3, iters=200, tol=1e-7)
    assert rel(mr.nmapg(A.N, b, prior, tol=1e-6, iters=500), exact) < 1e-3
    # as a proximal step, in ADMM
    assert rel(prior.prox(b.clone(), 0.5), b / 1.15) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_wcrr_reconstruction_improves_the_image(device):
    torch.manual_seed(1)
    shape = (16, 18, 16)
    x = torch.zeros(shape, dtype=torch.complex64, device=device)
    x[3:13, 4:14, 3:13] = 0.6 + 0.2j
    x[6:10, 6:10, 5:9] = 0.2
    maps = torch.randn(4, 1, 1, 1, dtype=torch.complex64, device=device)
    maps = (maps / maps.norm()).expand(4, *shape).contiguous()
    A = mr.Sense(maps, mask=torch.rand(shape, device=device) < 0.5)
    y = A(x)
    y = y + 0.03 * torch.randn_like(y) * (y != 0)
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.05, 0.05)
    values = []

    def watch(i, z):
        values.append(float(0.5 * (A(z) - y).norm() ** 2 + prior(z)))

    out = mr.nmapg(A.N, A.H(y), prior, monitor=watch, iters=40)
    assert values[-1] <= min(values) * (1 + 1e-4)
    assert rel(out, x) < 0.6 * rel(mr.cg(A.N, A.H(y), iters=20), x)


@pytest.mark.parametrize("which", ["weight", "sigma", "data"])
def test_the_gradient_of_the_solution(which):
    shape = (8, 9, 8)
    noisy, target = image(*shape), torch.full(shape, 0.3 + 0.1j)
    start = {"weight": 1.0, "sigma": 0.05, "data": 1.0}[which]
    net = mr.nets.WCRR.pretrained()
    net.beta.data.fill_(1.0)  # smoother, so that both runs converge quickly

    def loss(v):
        weight, sigma = 1.0, 0.05
        b = noisy
        if which == "weight":
            weight = v
        elif which == "sigma":
            sigma = v
        else:
            b = noisy * v
        prior = mr.priors.SmoothPrior(net, weight, sigma)
        x = mr.nmapg(lambda p: p.clone(), b, prior, tol=1e-7, iters=600)
        return (x - target).abs().double().pow(2).sum()

    v = torch.tensor(start, requires_grad=True)
    loss(v).backward()
    e = 0.02 * start
    with torch.no_grad():
        there = (loss(start + e) - loss(start - e)) / (2 * e)
    assert float(v.grad) == pytest.approx(float(there), rel=5e-2)


def test_other_priors_are_refused_with_what_to_use():
    b = image(8, 8, 8)
    with pytest.raises(TypeError, match="mr.fista"):
        mr.nmapg(lambda v: v, b, mr.priors.L2(1.0))
