"""DRUNet, WCRR and the solver for smooth regularizers."""

import ctypes
import gc

import card_on_host
import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _smooth, _wcrr
from mrlang._autograd import images_only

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


def recorded_whole(net, x, sigma):
    """With PyTorch's convolutions of the whole volume."""
    with torch.no_grad():
        return all_at_once(net, x, sigma)


def all_at_once(net, x, sigma, dtype=torch.float32):
    given = [*net._levels(x, sigma), *net._weights()]
    beta, scale, *weights = (v.to(dtype) for v in given)
    return net._all_at_once(x.to(dtype), beta, scale, weights, True, True)


def exactly(net, x, sigma):
    return all_at_once(net, x, sigma, torch.float64)


def same_derivatives(got, want):
    for a, b in zip(got, want, strict=True):
        assert a.device == b.device
        assert rel(a, b) < (5e-3 if a.dim() == 0 else ROUNDING)  # beta: mostly cancels


def noise(net, shape, sigma):
    """An image that filters to nothing near a corner of the potentials: there the
    derivatives jump, and the last digit of a voxel decides."""
    device = net.beta.device
    for seed in range(100):
        torch.manual_seed(seed)
        x = 0.3 * torch.randn(shape, device=device)
        with torch.no_grad():
            beta, scale = net._levels(x, sigma)
            nearest = min(
                float(((t * k).abs() - 1).abs().min())
                for w in net._oriented([w.double() for w in net._weights()])
                for t in [net._forth(x.double(), w) * scale.double()]
                for k in (1.0, beta.double())
            )
        if nearest > 3e-6:
            return x
    raise AssertionError("no such image")


#: Where noise saturates the potentials, their small gradient is the difference of two
#: numbers near 1: in float32 it is 1.4e-5 from float64, however it is computed.
ROUNDING = 5e-5
SIGMAS = [0.03, torch.tensor([0.03, 0.07])]


class Card:
    """WCRR's kernel for a card, run on the host in place of the host's own."""

    def __init__(self, folder):
        self.lib = lib = card_on_host.library("potential.cuh", folder)
        ptr, f32, num = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        for name, given in (
            ("filter3", [ptr] * 7 + [f32, num]),
            ("weights3", [ptr] * 5 + [num]),
            ("bend_and_sum", [ptr, ptr, ctypes.c_int64, ptr, f32, f32, ptr, num]),
            ("turn_on", [ptr, ptr, ptr, ctypes.c_int64, ptr]),
        ):
            fn = getattr(lib, f"mrlang_cuda_{name}")
            fn.restype, fn.argtypes = ctypes.c_char_p, [*given, ptr]
            setattr(self, f"mrlang_cpu_{name}", self._run(fn))

    @staticmethod
    def _run(fn):
        def run(*call):
            *call, _threads = call
            assert fn(*call, None) is None

        return run


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_the_kernel_of_a_card(tmp_path, monkeypatch):
    net = mr.nets.WCRR.pretrained()
    x = 0.3 * torch.randn(1, 2, 9, 5, 7)
    monkeypatch.setattr(net, "planes", lambda *_: 4)
    want = recorded_whole(net, x, 0.03)
    card = Card(tmp_path)
    # Reject bad launch metadata before any access to a device allocation.
    dims = (ctypes.c_int64 * 8)(2, 4, 3, 5, 7, 0, 0, 1)
    taps = (ctypes.c_int32 * 108)(*list(range(27)) * 4)
    a, b, w = ((ctypes.c_float * 10000)() for _ in range(3))

    def refused():
        error = card.lib.mrlang_cuda_filter3(
            a, b, w, dims, taps, None, None, 1.0, 0, None
        )
        assert error == b"invalid argument"

    for position, bad in [
        (2, 2**32),
        (3, 2**31 - 1),
        (4, 0),
        (5, 100000),
        (6, -1),
        (7, 0),
    ]:
        previous, dims[position] = dims[position], bad
        refused()
        dims[position] = previous
    taps[26] = 0
    assert (
        card.lib.mrlang_cuda_weights3(a, b, dims, taps, w, 1, None)
        == b"invalid argument"
    )
    taps[26] = 27
    refused()
    monkeypatch.setattr(_wcrr, "network_library", lambda kind: card)
    monkeypatch.setattr(_wcrr, "_on_card", lambda device: True)
    for a, b in zip(net.both(x, 0.03), want, strict=True):
        assert rel(a, b) < ROUNDING
    assert rel(net.energy(x, 0.03), want[0]) < ROUNDING
    # Trained, with few rows of partial sums, as every lane is a thread here.
    monkeypatch.setattr(_wcrr, "_ROWS", {"cpu": (3, 128)})
    net.requires_grad_()
    x, sigma = noise(net, (1, 2, 7, 5, 4), 0.03), torch.tensor(0.03)
    given = [x.requires_grad_(), sigma.requires_grad_(), *net.parameters()]

    def grads(f):
        energy, g = f(net, x, sigma)
        return torch.autograd.grad(energy.sum() + g.square().sum(), given)

    same_derivatives(grads(type(net).both), grads(exactly))
    way = torch.randn_like(x)
    want = second(net, x, sigma, way, exactly)
    assert rel(second(net, x, sigma, way), want) < ROUNDING
    bend = net.bending(x.detach(), sigma)
    for _ in range(2):  # the second time from what the first one noted
        got = torch.zeros_like(x)
        bend(way, got, 1.0)
        assert rel(got, want) < ROUNDING


def second(net, x, sigma, way, made=None):
    """The second derivative at ``x`` times ``way``, as a linear solve asks for it."""
    x = x.detach().requires_grad_()
    made = type(net).both if made is None else made
    with images_only():
        slope = made(net, x, sigma)[1]
        return torch.autograd.grad(slope, x, way.to(slope.dtype))[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sigma", SIGMAS)
@pytest.mark.parametrize("together", [1, 2, 5, 17, 40])
@pytest.mark.parametrize("compiled", [True, False])
def test_the_second_derivative_of_wcrr(device, sigma, together, compiled, monkeypatch):
    net = mr.nets.WCRR.pretrained().to(device).requires_grad_()
    x = torch.cat([noise(net, (1, 2, 17, 7, 6), s) for s in (0.03, 0.07)])
    if not compiled:
        monkeypatch.setattr(net, "_compiled", lambda x: False)
    monkeypatch.setattr(net, "planes", lambda *_: together)

    def never(*_):
        raise AssertionError("the weights' gradients are not asked for")

    monkeypatch.setattr(_wcrr, "_Pull", never)
    x, way = x if len(torch.as_tensor(sigma).shape) else x[:1], torch.randn_like(x)
    way = way[: len(x)]
    want = second(net, x, sigma, way, exactly)
    found = []
    # As a solver inside a gradient, which for a card is in a thread of PyTorch's own.
    here = _Inside.apply(torch.ones(1, device=device, requires_grad=True), lambda: found.append(second(net, x, sigma, way)))  # fmt: skip # noqa: E501
    here.sum().backward()
    assert rel(found[0], want) < ROUNDING


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("noted", [0, 1, 3, 4])
@pytest.mark.parametrize("together", [1, 5, 40])
def test_a_solve_filters_its_image_once(device, noted, together, monkeypatch):
    """Where the potential is curved is noted for as many orientations as there is
    room for, and every step of the solve is the same as without."""
    net = mr.nets.WCRR.pretrained().to(device)
    monkeypatch.setattr(net, "planes", lambda *_: together)
    x = torch.cat([noise(net, (1, 2, 17, 7, 6), s) for s in (0.03, 0.07)])
    size = 4 * x[:, 0].numel()
    room = _wcrr._PASSING + (0 if noted == 0 else 2 * noted * size + 1)
    monkeypatch.setattr(_wcrr._memory, "spare", lambda device: room)
    counts, run = [], _wcrr._Filters._kernel
    monkeypatch.setattr(_wcrr._Filters, "_kernel", lambda self, i, *rest, **more: (counts.append(i), run(self, i, *rest, **more))[1])  # fmt: skip # noqa: E501
    sigma = torch.tensor([0.03, 0.07])
    bend, filtered = net.bending(x, sigma), []
    for way in (torch.randn_like(x), torch.randn_like(x)):
        want, got = torch.zeros_like(x), torch.zeros_like(x)
        net.bending(x, sigma)(way, want, 1.0)  # a first step alone
        counts.clear()
        bend(way, got, 1.0)
        assert torch.equal(got, want)
        filtered.append(counts.count(2))
    parts = filtered[0] // 8
    assert filtered == [8 * parts, (8 - noted) * parts]


class _Inside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, run):
        ctx.run = run
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        with torch.enable_grad():
            ctx.run()
        return g, None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sigma", SIGMAS)
@pytest.mark.parametrize("together", [1, 2, 5, 17, 40])
@pytest.mark.parametrize("compiled", [True, False])
def test_wcrr_a_few_planes_at_a_time(device, sigma, together, compiled, monkeypatch):
    net = mr.nets.WCRR.pretrained().to(device)
    x = 0.3 * torch.randn(2, 2, 17, 13, 11, device=device)
    assert net._compiled(x)
    if not compiled:
        monkeypatch.setattr(net, "_compiled", lambda x: False)
    monkeypatch.setattr(net, "planes", lambda *_: together)
    want = recorded_whole(net, x, sigma)
    for a, b in zip(net.both(x, sigma), want, strict=True):
        assert rel(a, b) < ROUNDING
    assert rel(net.energy(x, sigma), want[0]) < ROUNDING
    assert rel(net.gradient(x, sigma), want[1]) < ROUNDING


@pytest.mark.parametrize("plane", [(1, 1), (1, 9), (3, 2), (6, 4), (2, 6)])
def test_wcrr_on_thin_volumes(plane):
    net = mr.nets.WCRR.pretrained()
    x = 0.1 * torch.randn(1, 2, 3, *plane)
    for a, b in zip(net.both(x, 0.03), recorded_whole(net, x, 0.03), strict=True):
        assert rel(a, b) < ROUNDING


def test_wcrr_with_wider_filters_a_few_planes_at_a_time(monkeypatch):
    torch.manual_seed(0)
    net = mr.nets.WCRR((2, 3, 5), kernel=5, rotations=False).requires_grad_(False)
    x = 0.3 * torch.randn(1, 2, 12, 9, 10)
    want = recorded_whole(net, x, 0.03)
    for together in (1, 5, 12):
        monkeypatch.setattr(net, "planes", lambda *_, n=together: n)
        for a, b in zip(net.both(x, 0.03), want, strict=True):
            assert rel(a, b) < ROUNDING


def test_a_prior_in_parts_is_the_same(monkeypatch):
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.5, 0.04, scale=2.0)
    x = image(2, 20, 12, 13)
    whole = x.clone().requires_grad_()
    value, g = prior(whole).detach(), prior.gradient(whole).detach()
    for together in (1, 7, 20):
        monkeypatch.setattr(prior.net, "planes", lambda *_, n=together: n)
        value2, g2 = prior._both(x)
        assert rel(g2, g) < ROUNDING and rel(value2, value) < ROUNDING


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("asked", ["energy", "gradient", "both"])
@pytest.mark.parametrize("together", [1, 5, 40])
@pytest.mark.parametrize("compiled", [True, False])
def test_training_wcrr_a_few_planes_at_a_time(
    device, asked, together, compiled, monkeypatch
):
    """The derivatives of the image, the noise level and every weight."""
    net = mr.nets.WCRR.pretrained().to(device).requires_grad_()
    if not compiled:
        monkeypatch.setattr(net, "_compiled", lambda x: False)
    monkeypatch.setattr(net, "planes", lambda *_: together)
    x = noise(net, (2, 2, 10, 5, 6), torch.tensor([0.03, 0.07]))
    other = torch.randn_like(x)

    def grads(f):
        y, sigma = x.clone().requires_grad_(), torch.tensor([0.03, 0.07])
        energy, g = f(net, y, sigma.requires_grad_())
        loss = 0.0
        if asked != "gradient":
            loss = loss + energy[0] - 0.5 * energy[1]
        if asked != "energy":
            loss = loss + (g * other).sum()
        return torch.autograd.grad(loss, [y, sigma, *net.parameters()])

    def by_planes(net, y, sigma):
        return net.by_planes(y, sigma, asked != "gradient", asked != "energy")

    same_derivatives(grads(by_planes), grads(exactly))


@pytest.mark.parametrize("needs", ["x", "sigma", "weights"])
def test_only_what_is_asked_for_is_differentiated(needs, monkeypatch):
    net = mr.nets.WCRR.pretrained().requires_grad_(needs == "weights")
    monkeypatch.setattr(net, "planes", lambda *_: 3)
    x = noise(net, (1, 2, 7, 6, 5), 0.05).requires_grad_(needs == "x")
    sigma = torch.tensor(0.05, requires_grad=needs == "sigma")
    given = {"x": [x], "sigma": [sigma], "weights": list(net.parameters())}[needs]
    g = torch.autograd.grad(net.gradient(x, sigma).square().sum(), given)
    want = exactly(net, x, sigma)[1].square().sum()
    same_derivatives(g, torch.autograd.grad(want, given))


def test_training_wcrr_with_wider_filters(monkeypatch):
    torch.manual_seed(0)
    net = mr.nets.WCRR((2, 3, 5), kernel=5, rotations=False)
    x = noise(net, (1, 2, 12, 9, 10), 0.03)
    want = exactly(net, x, 0.03)[1].square().sum()
    want = torch.autograd.grad(want, list(net.parameters()))
    for together in (1, 5, 12):
        monkeypatch.setattr(net, "planes", lambda *_, n=together: n)
        got = net.gradient(x, 0.03).square().sum()
        same_derivatives(torch.autograd.grad(got, list(net.parameters())), want)


def test_second_derivatives_and_forward_mode_of_wcrr():
    net = mr.nets.WCRR.pretrained().requires_grad_()
    x, t, w = 0.1 * torch.randn(3, 1, 2, 7, 6, 5)

    def twice(f):
        y = x.clone().requires_grad_()
        g = f(net, y, 0.05)[1]
        (h,) = torch.autograd.grad((g * g * w).sum(), y, create_graph=True)
        return torch.autograd.grad(h.square().sum(), [y, *net.parameters()])

    for a, b in zip(twice(type(net).both), twice(all_at_once), strict=True):
        assert rel(a, b) < 1e-4
    with fwAD.dual_level():
        g = net.gradient(fwAD.make_dual(x, t), 0.05)
        moved = fwAD.unpack_dual(g).tangent
    y = x.clone().requires_grad_()  # the Hessian is symmetric
    (h,) = torch.autograd.grad((net.gradient(y, 0.05) * t).sum(), y)
    assert rel(moved.detach(), h) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_a_prior_is_trained_from_where_the_image_is(device):
    net = mr.nets.WCRR.pretrained().requires_grad_()
    weight, sigma = torch.tensor(0.5), torch.tensor(0.04)
    given = [weight.requires_grad_(), sigma.requires_grad_(), *net.parameters()]
    prior = mr.priors.SmoothPrior(net, weight, sigma, scale=2.0, device=device)
    x = 2 * noise(net, (2, 2, 11, 5, 6), 0.04).cpu()
    x = torch.complex(x[:, 0], x[:, 1]).requires_grad_()
    other = torch.randn_like(x.detach())

    def loss(f):
        return (f(x) * other.conj()).real.sum() + prior(x)

    def whole(v):
        near = torch.stack([v.real, v.imag], 1).to(device) / 2
        g = 2 * exactly(net, near, sigma)[1]
        return weight * torch.complex(g[:, 0], g[:, 1]).cpu()

    g = prior.gradient(x)
    assert g.device == x.device and rel(g.detach(), whole(x).detach()) < ROUNDING
    got = torch.autograd.grad(loss(prior.gradient), [x, *given])
    same_derivatives(got, torch.autograd.grad(loss(whole), [x, *given]))


@CUDA
def test_memory_of_training_does_not_grow_with_the_volume():
    net = mr.nets.WCRR.pretrained().requires_grad_()
    prior = mr.priors.SmoothPrior(net, 0.5, 0.04, device="cuda")
    peaks = []
    for depth in (64, 64, 128):  # the first one loads libraries
        x = torch.randn(depth, 192, 192, dtype=torch.complex64)
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        prior.gradient(x).abs().square().sum().backward()
        peaks.append(torch.cuda.max_memory_allocated() - before)
    # `planes` in runtime/common/patches.h may take 512 MiB for the weights' gradient
    assert peaks[2] <= 1.02 * peaks[1] and peaks[2] < 700 << 20


@pytest.mark.parametrize("compiled", [True, False])
def test_a_gradient_of_wcrr_leaves_nothing_behind(compiled, monkeypatch):
    """Arrays in a cycle of references stay until Python looks for one."""
    net = mr.nets.WCRR.pretrained().requires_grad_()
    if not compiled:
        monkeypatch.setattr(net, "_compiled", lambda x: False)
    x = torch.randn(1, 9, 11, 10, dtype=torch.complex64)
    kinds = tuple(k for k in vars(_wcrr).values() if isinstance(k, type) and k.__module__ == _wcrr.__name__ and not issubclass(k, torch.nn.Module))  # fmt: skip # noqa: E501
    gc.collect()
    gc.disable()
    try:
        net.along(x, 0.05, x).backward()
        y = x.clone().requires_grad_()
        energy, slope = net.by_planes(y, 0.05)
        (energy.sum() + slope.abs().square().sum()).backward()
        del y, energy, slope
        left = [type(o).__name__ for o in gc.get_objects() if type(o) in kinds]
    finally:
        gc.enable()
    assert not left


def test_few_planes_even_with_much_memory():
    """Low memory comes first: free memory is a limit, not a target."""
    net = mr.nets.WCRR.pretrained()
    assert net.planes(192 * 192, 1 << 40) == net.planes(192 * 192) == 8
    assert net.planes(192 * 192, 50 << 20) < 8
    assert net.planes(512 * 512, 1 << 40) == 2
    assert net.planes(192 * 192, 0) == 1
    # A card takes what needs no asking.
    area = 256 * 256
    assert net.planes(area) == 4 and net.planes(area, None, 1, True) == 23
    assert net.planes(area, None, 2, True) == 10
    assert net.planes(area, 100 << 20, 1, True) < 4
    assert net.planes(432 * 496, None, 1, True) == 4 and net.planes(432 * 496) == 2
    # One orientation at a time leaves room for more than all of them do.
    assert net.planes(area, None, 4, True, 3) > net.planes(area, None, 4, True)
    assert net.planes(area, None, 4, True, 3) == 16  # may take twice as much
    assert net.planes(432 * 496, None, 4, True, 3) == 4


@CUDA
def test_memory_does_not_grow_with_the_volume():
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 0.5, 0.04, device="cuda")
    peaks = []
    for depth in (128, 256):  # 32 planes go together: more than a first and a last part
        x = torch.randn(depth, 192, 192, dtype=torch.complex64)
        prior._both(x)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        prior._both(x)
        peaks.append(torch.cuda.max_memory_allocated() - before)
    assert peaks[1] <= 1.02 * peaks[0] and peaks[1] < 256 << 20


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

    out = mr.nmapg(A.N, A.H(y), prior, monitor=watch, iters=200)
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


# --- the axes of an image ---------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("order", [(2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)])
def test_wcrr_for_axes_in_another_order(device, compiled, order, monkeypatch):
    if not compiled:
        monkeypatch.setattr(mr.nets.WCRR, "_compiled", lambda self, x: False)
    net = mr.nets.WCRR.pretrained().to(device).requires_grad_(True)
    moved = net.moved(order)
    assert all(a is b for a, b in zip(net.parameters(), moved.parameters(), strict=True))  # fmt: skip # noqa: E501
    x = image(1, 14, 11, 16, device=device)
    axes = (0, *(a + 1 for a in order))
    y = x.permute(axes).contiguous()
    (e, g), (f, h) = net.by_planes(x, 0.05), moved.by_planes(y, 0.05)
    assert rel(f, e) < 1e-5 and rel(h, g.permute(axes)) < 1e-4
    v = torch.randn_like(g)
    params = [p for p in net.parameters() if p.requires_grad]
    one = torch.autograd.grad(e.sum() + (g.conj() * v).real.sum(), params)
    two = torch.autograd.grad(f.sum() + (h.conj() * v.permute(axes)).real.sum(), params)
    for a, b in zip(one, two, strict=True):
        assert rel(b, a) < 1e-3
    back = moved.moved([order.index(a) for a in range(3)])
    assert back._order == net._order and back._turns == net._turns


def test_reach_of_wcrr_is_what_its_gradient_reads():
    net = mr.nets.WCRR.pretrained()
    assert net.reach((2, 20, 20, 20)) == (0, 6, 6, 6)
    assert net.reach((2, 2, 20, 20, 20)) == (0, None, 6, 6, 6)
    x = image(1, 20, 20, 20).requires_grad_()
    g = net.by_planes(x, 0.05, energy=False)[1]
    (back,) = torch.autograd.grad(g[0, 10, 10, 10].abs(), x)
    far = (back[0].abs() > 0).nonzero() - 10
    assert far.abs().max() == 6


# --- the proximal step ------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weight, sigma", [(1e-3, 0.05), (0.05, 0.02), (0.3, 0.1)])
def test_the_proximal_step_minimizes(device, weight, sigma):
    """With the curvature known: near the minimizer, by few gradients and no energy."""
    x = image(2, 14, 11, 16, device=device)
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), weight, sigma=sigma)
    calls, both = [], prior._both
    prior._both = lambda z: calls.append(1) or both(z)
    kept, step = x.clone(), 0.8
    with torch.no_grad():
        z = prior.prox(x, step)
        count = len(calls)
        best = _smooth._descend(prior, x, 1 / step, [weight * b for b in prior.net.curvature()], 2000, 1e-6)  # fmt: skip # noqa: E501
        slope = both(best)[1] + (best - x) / step
        by_nmapg = _smooth._nmapg(1 / step, x, prior, None, 100, 1e-4, None, None)
    assert torch.equal(x, kept)
    assert rel(z, best) < 1e-3 and rel(by_nmapg, best) < 3e-3
    assert float(slope.norm() / best.norm()) < 1e-5
    assert count <= (3 if weight < 0.01 else 100)


def test_the_curvature_of_wcrr_bounds_its_gradient():
    net = mr.nets.WCRR.pretrained()
    low, high = net.curvature()
    x = image(1, 12, 12, 12)
    for size in (1e-4, 1e-2, 1.0):
        y = x + size * torch.randn_like(x)
        g, h = (net.by_planes(v, 0.05, energy=False)[1] for v in (x, y))
        along = torch.vdot((y - x).ravel(), (h - g).ravel()).real / (y - x).norm() ** 2
        assert low <= along and (h - g).norm() <= 1.001 * high * (y - x).norm()


def test_a_proximal_step_that_is_not_convex_falls_back():
    prior = mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 2.0, sigma=0.05)
    x = image(1, 8, 8, 8)
    with torch.no_grad():
        z = prior.prox(x, 1.0)
    assert torch.isfinite(z.abs()).all() and prior(z) < prior(x)


@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 3, 5), (3, 5, 31), (5, 4, 33)])
def test_filters_of_lines_of_any_length(shape, monkeypatch):
    net, x = mr.nets.WCRR.pretrained(), image(1, *shape)
    e, g = net.by_planes(x, 0.05)
    only = net.by_planes(x, 0.05, gradient=False)[0]
    monkeypatch.setattr(mr.nets.WCRR, "_compiled", lambda self, x: False)
    f, h = net.by_planes(x, 0.05)
    assert rel(e, f) < 1e-5 and rel(only, f) < 1e-5 and rel(g, h) < 1e-4


def test_network_priors_for_axes_in_another_order():
    x, order = image(2, 12, 11, 16), (0, 3, 1, 2)
    net = mr.nets.WCRR.pretrained()
    smooth = mr.priors.SmoothPrior(net, 0.02, sigma=0.05)
    D = mr.Denoiser(torch.nn.Conv3d(2, 2, 3, padding=1), 8, device="cpu", dtype=None)
    learned = mr.priors.ImplicitPrior(D)
    with torch.no_grad():
        for prior in (smooth, learned):
            z = prior._steady().prox(x.clone(), 0.7).permute(order)
            y = x.permute(order).contiguous()
            assert rel(prior._steady().moved(order).prox(y, 0.7), z) < 1e-4
        assert rel(smooth(x), smooth._both(x)[0]) < 1e-6
    assert smooth.moved((1, 0, 2, 3)) is None
    assert mr.priors.ImplicitPrior(lambda v: v).moved(order) is None


def test_a_proximal_step_keeps_its_result_alone(monkeypatch):
    """For its gradient by the input, the step and all that is learned, which is that
    of the equation that the result solves."""
    from mrlang import _smooth

    torch.manual_seed(0)
    v0 = 0.3 * torch.randn(6, 10, 8, dtype=torch.complex64)
    kept = []

    def solve():
        net = mr.nets.WCRR.pretrained().requires_grad_(True)
        given = [torch.tensor(t, requires_grad=True) for t in (0.5, 0.05, 0.7)]
        v = v0.clone().requires_grad_()
        prior = mr.priors.SmoothPrior(net, 2 * given[0], sigma=given[1], scale=1.5)
        kept.clear()

        def pack(t):
            kept.append(t.shape)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            z = prior.prox(v, given[2])
        z.abs().square().sum().backward()
        return [z.detach(), *(t.grad for t in (v, *given, *net.parameters()))]

    pulls, pull = [], _wcrr._Pull
    monkeypatch.setattr(_wcrr, "_Pull", lambda *a: pulls.append(a) or pull(*a))
    got = solve()
    assert len(pulls) == 1  # for what is learned, once after the linear solve
    assert kept.count(v0.shape) == 1

    def recorded(prior, iters, z, v, step, *_):
        return _smooth._implicit(z, lambda p: p / step, v / step, prior, iters)

    monkeypatch.setattr(_smooth._Proximal, "apply", recorded)
    for a, b in zip(got, solve(), strict=True):
        assert (a - b).norm() <= 1e-3 * b.norm()
