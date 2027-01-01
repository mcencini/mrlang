"""Networks as denoisers: patches, half precision, fused norms, unrolling."""

import contextlib
import copy
import gc
import math
import os
import time

import mrlang as mr
import pytest
import torch
import torch.nn.functional as F
from mrlang import _denoiser, _networks, _runtime
from mrlang._runtime import network_library
from test_algebra import DEVICES, cplx, rel
from torch import nn

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def _built():
    if network_library("cpu") is None:
        pytest.skip("the module is not built: tools/build_modules.py")


@pytest.fixture(autouse=True)
def _exact_convolutions(monkeypatch):
    """cuDNN rounds float32 convolutions to TF32 (three digits) by default."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


def seeded(make, *args, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return make(*args, **kwargs)


class Block(nn.Module):
    """What diffusion networks repeat, with the ways people write it."""

    def __init__(self, c=8, features=6):
        super().__init__()
        self.head = nn.Conv3d(2, c, 3, padding=1)
        self.norm1, self.norm2 = nn.GroupNorm(4, c), nn.GroupNorm(2, c)
        self.conv1 = nn.Conv3d(c, c, 3, padding=1)
        self.film = nn.Linear(features, 2 * c)
        self.instance = nn.InstanceNorm3d(c, affine=True)
        self.act = nn.SiLU(inplace=True)
        self.tail = nn.Conv3d(c, 2, 3, padding=1)
        self.features = features

    def forward(self, x, sigma=None):
        n = x.shape[0]
        sigma = torch.ones(n, device=x.device) if sigma is None else sigma
        e = self.film(sigma[:, None] * torch.arange(1, self.features + 1, device=x.device))  # fmt: skip # noqa: E501
        scale, shift = e[..., None, None, None].chunk(2, 1)
        h = self.head(x)
        h = self.conv1(self.act(self.norm1(h.float()).type(h.dtype)))
        h = self.act(self.norm2(h) * (1 + scale) + shift)
        h = h + F.leaky_relu(self.instance(h))
        return x + self.tail(self.norm2(h) + 0.5)


# --- the fused step -------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("silu", [True, False])
@pytest.mark.parametrize("shape", [(2, 12, 7, 9, 11), (1, 32, 40, 40), (3, 8, 5)])
def test_fused_norm_and_its_gradient(device, silu, shape):
    n, c = shape[:2]
    g = torch.Generator().manual_seed(0)
    x = 3 * torch.randn(shape, generator=g) + 5
    rest = [torch.randn(s, generator=g) for s in ((c,), (c,), (n, c), (n, c))]
    by = torch.randn(shape, generator=g)

    def run(f, dtype, where):
        ts = [t.to(where, dtype, copy=True).requires_grad_() for t in (x, *rest)]
        y = f(ts[0], 4, *ts[1:])
        return [y, *torch.autograd.grad(y, ts, by.to(y))]

    def exact(x, groups, w, b, s, t):
        one = (...,) + (None,) * (x.dim() - 2)
        y = F.group_norm(x, groups, w, b) * (1 + s[one]) + t[one]
        return F.silu(y) if silu else y

    def ours(*a):
        return mr.nets.group_norm_silu(*a, silu=silu)

    want = run(exact, torch.float64, "cpu")
    for a, b in zip(run(ours, torch.float32, device), want, strict=True):
        assert rel(a.cpu().double(), b) < 3e-5
    with torch.no_grad():
        given = [t.to(device) for t in (x, *rest)]
        assert rel(ours(given[0], 4, *given[1:]).cpu().double(), want[0]) < 1e-5
        plain = ours(given[0], 4).cpu().double()
    y = F.group_norm(x.double(), 4)
    assert rel(plain, F.silu(y) if silu else y) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("channels", [16, 20])
def test_fused_norm_in_half_precision(device, dtype, last, channels):
    x = seeded(torch.randn, 2, channels, 12, 10, 8).to(device, dtype)
    if last:
        x = x.to(memory_format=torch.channels_last_3d)
    s, t = seeded(torch.randn, 2, 2, channels).to(device)
    x.requires_grad_()
    y = mr.nets.group_norm_silu(x, 4, None, None, s, t)
    want = _networks._in_torch(x.float(), 4, None, None, s, t, None, 1e-5, True)
    (a,) = torch.autograd.grad(y.float().square().sum(), x)
    (b,) = torch.autograd.grad(want.square().sum(), x)
    off = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    assert y.dtype == dtype and rel(y.float(), want) < off and rel(a, b) < off
    with torch.no_grad():
        z = mr.nets.group_norm_silu(x, 4, None, None, s, t)
    assert z.is_contiguous(memory_format=torch.channels_last_3d) == last
    assert rel(z.float(), want) < off


@pytest.mark.parametrize("device", DEVICES)
def test_a_network_is_fused_without_changing_it(device, monkeypatch):
    net = seeded(Block).to(device)
    x = seeded(torch.randn, 2, 2, 8, 9, 10).to(device)
    sigma = torch.tensor([0.1, 0.7], device=device)
    joined = []
    step = _networks.group_norm_silu
    monkeypatch.setattr(
        _networks,
        "group_norm_silu",
        lambda *a, **k: joined.append((a[4] is not None, k["silu"])) or step(*a, **k),
    )

    def run(around=None):
        x_ = x.clone().requires_grad_()
        if around is None:
            y = net(x_, sigma)
        else:
            with around:
                y = _networks.computed(net(x_, sigma))
        return [y, *torch.autograd.grad(y.square().sum(), [x_, *net.parameters()])]

    want = run()
    assert not joined
    mode = mr.nets.fused()
    got = run(mode)
    # The first norm with SiLU, the second with everything, two on their own.
    assert joined == [(False, True), (True, True), (False, False), (False, False)]
    assert mode.norms == 4
    for a, b in zip(got, want, strict=True):
        assert rel(a, b) < 2e-5


def test_a_pending_norm_never_loses_a_gradient():
    class Hidden(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, g):
            return 2 * g

    x = torch.randn(1, 4, 8, requires_grad=True)
    with mr.nets.fused():
        h = F.group_norm(x, 2)
        with torch.no_grad():
            h.mean()  # looked at without a gradient, and used with one
        (a,) = torch.autograd.grad((h * h.detach()).sum() + h.sum(), x)
        y = Hidden.apply(F.group_norm(x, 2))
    k = F.group_norm(x, 2)
    (b,) = torch.autograd.grad((k * k.detach()).sum() + k.sum(), x)
    assert (a - b).abs().max() < 1e-5
    with pytest.raises(_networks.CannotFuse, match="fuse=False"):
        y.sum().backward()


def test_in_place_steps_on_a_pending_norm():
    x = torch.randn(1, 4, 8)
    with mr.nets.fused():
        h = F.group_norm(x, 2)
        h += 1
        k = F.group_norm(x, 2)
        F.silu(k, inplace=True)
        k = k + 0
    assert rel(h + 0, F.group_norm(x, 2) + 1) < 1e-5
    assert rel(k, F.silu(F.group_norm(x, 2))) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_neighbourhood_attention(device):
    # A window as wide as the volume is attention over everything.
    q, k, v = (t.to(device) for t in seeded(torch.randn, 3, 2, 3, 5, 5, 5, 8))
    ts = [t.clone().requires_grad_() for t in (q, k, v)]
    y = mr.nets.neighborhood_attention3d(*ts, window=5)
    flat = [t.reshape(2, 3, 125, 8) for t in ts]
    want = F.scaled_dot_product_attention(*flat).reshape(y.shape)
    assert rel(y, want) < 1e-5
    for a, b in zip(
        torch.autograd.grad(y.square().sum(), ts),
        torch.autograd.grad(want.square().sum(), ts),
        strict=True,
    ):
        assert rel(a, b) < 1e-4
    net = mr.nets.NeighborhoodAttention3d(16, window=3).to(device)
    x = torch.randn(1, 16, 6, 7, 5, device=device)
    alike = _networks._attend_in_torch
    qkv = net.qkv(x).reshape(1, 3, 1, 16, 210).permute(1, 0, 2, 4, 3).flatten(1, 2)
    want = alike(*qkv, (6, 7, 5), 3, net.bias, 1).mT.reshape(x.shape)
    assert rel(net(x), net.project(want)) < 1e-5


# --- patches ----------------------------------------------------------------------------  # fmt: skip  # noqa: E501


class Local(nn.Module):
    """Sees where the patch ends, so that seams show."""

    def __init__(self, channels=2, spatial=3, stacked=1):
        super().__init__()
        conv = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[spatial]
        self.conv = conv(channels, channels, 3, padding=1)
        self.shapes = []

    def forward(self, x, sigma=None, label=None):
        self.shapes.append(tuple(x.shape))
        y = self.conv(x)
        for v in (sigma, label):
            if v is not None:
                y = y * (1 + v.reshape(-1, *(1,) * (x.dim() - 1)))
        return y


def by_hand(net, x, patch, offset, scale):
    """Roll, cut, apply, put together and roll back, one image."""
    space = tuple(range(-len(patch), 0))
    x = torch.roll(x / scale, offset, space)
    out = torch.zeros_like(x)
    grid = [range(0, n, p) for n, p in zip(x.shape[-len(patch) :], patch, strict=True)]
    for corner in torch.cartesian_prod(*map(torch.tensor, grid)).reshape(-1, len(patch)):  # fmt: skip # noqa: E501
        at = (..., *(slice(int(c), int(c) + p) for c, p in zip(corner, patch, strict=True)))  # fmt: skip # noqa: E501
        planes = torch.stack([x[at].real, x[at].imag]).reshape(1, -1, *patch)
        made = net(planes)[0].reshape(2, *x[at].shape)
        out[at] = torch.complex(made[0], made[1])
    return scale * torch.roll(out, [-o for o in offset], space)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("home", DEVICES)
@pytest.mark.parametrize("batch", [1, 3, "auto"])
def test_patches_are_those_of_a_rolled_volume(device, home, batch):
    net = seeded(Local, 6)
    x = cplx(3, 16, 12, 8, seed=1)
    D = mr.Denoiser(net, (8, 6, 4), channels=1, device=device, batch=batch, dtype=None, seed=5)  # fmt: skip # noqa: E501
    g = torch.Generator().manual_seed(5)
    for _ in range(2):  # other seams the second time
        offset = [int(torch.randint(p, (), generator=g)) for p in (8, 6, 4)]
        with torch.no_grad():
            want = by_hand(copy.deepcopy(net), x, (8, 6, 4), offset, x.abs().max())
            got = D(x.to(home))
        assert got.device == torch.device(home) or got.is_cuda
        assert rel(got.cpu(), want) < 2e-5
    assert net.conv.weight.device.type == "cpu"


@pytest.mark.parametrize("home", DEVICES)
@pytest.mark.parametrize(
    "shape, patch",
    [((10, 11), 4), ((5, 20), 8), ((8, 8), 8), ((7, 3), None), ((9, 6), (4, 6))],
)
def test_every_entry_is_made_once_for_any_size(home, shape, patch):
    x = cplx(2, *shape, seed=2).to(home)
    D = mr.Denoiser(nn.Identity(), patch, spatial=2)
    with torch.no_grad():
        for _ in range(4):
            assert rel(D(x), x) < 1e-6
        assert torch.equal(D(x.real) != 0, x.real != 0)
    y = x.clone().requires_grad_()  # and its gradient is taken once
    (g,) = torch.autograd.grad(D(y), y, x)
    assert rel(g, x) < 1e-6


@pytest.mark.parametrize("home", DEVICES)
def test_noise_levels_and_labels_follow_their_images(home):
    net = Local(2, 2)
    with torch.no_grad():
        net.conv.weight.zero_()
        net.conv.bias.fill_(1.0)
    x = torch.ones(3, 8, 8, dtype=torch.complex64, device=home)
    D = mr.Denoiser(net, 4, spatial=2, batch=2, scale=None)
    with torch.no_grad():
        y = D(x, torch.tensor([0.0, 1.0, 2.0]), label=torch.tensor([1.0, 2.0, 3.0]))
    for i, want in enumerate((2.0, 6.0, 12.0)):
        assert torch.allclose(y[i].real, torch.full((8, 8), want, device=home))
    with pytest.raises(ValueError, match="noise levels"):
        D(x, torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="fewer than"):
        D(x[0, 0])


def test_frames_and_channels_reach_the_network_whole():
    net = Local(6)
    how = {"spatial": 2, "channels": 1, "frames": True, "batch": 1}
    D = mr.Denoiser(net, 4, device="cpu", **how)
    with torch.no_grad():
        D(cplx(2, 3, 5, 8, 8, seed=3))  # images, coefficients, frames, y, x
    assert set(net.shapes) == {(1, 6, 5, 4, 4)} and len(net.shapes) == 8


@pytest.mark.parametrize("home", DEVICES)
def test_empty_patches_are_left_out(home):
    net = Local(2, 2)
    x = torch.zeros(16, 16, dtype=torch.complex64, device=home)
    x[2:5, 2:5] = 1
    D = mr.Denoiser(net, 8, spatial=2, randshift=False, batch=1)
    with torch.no_grad():
        y = D(x)
    assert not y[8:].any() and not y[:, 8:].any() and y[:8, :8].any()
    if D.device.type == "cpu":
        assert len(net.shapes) == 1
    assert not D(torch.zeros_like(x)).any()


def test_whitening():
    x = cplx(3, 16, 16, seed=4) * torch.tensor([1.0, 1e-2, 1e-4])[:, None, None] + 2
    seen = []

    class Look(nn.Module):
        def forward(self, planes):
            seen.append(planes)
            return planes

    D = mr.Denoiser(Look(), None, spatial=2, channels=1, scale="whiten", device="cpu")
    with torch.no_grad():
        assert rel(D(x), x) < 1e-5
    flat = seen[0][0].flatten(1)
    assert rel(flat @ flat.T / 256, torch.eye(6)) < 1e-2 and flat.mean(1).abs().max() < 1e-2  # fmt: skip # noqa: E501


# --- derivatives --------------------------------------------------------------------------  # fmt: skip  # noqa: E501


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("home", DEVICES)
def test_gradients_patch_by_patch(device, home):
    net = seeded(Block)
    x = cplx(2, 12, 10, 8, seed=5).to(home)
    x[:, :4] = 0

    def run(**options):
        D = mr.Denoiser(copy.deepcopy(net), 6, device=device, dtype=None, seed=1, **options)  # fmt: skip # noqa: E501
        x_, sigma = x.clone().requires_grad_(), torch.tensor(0.3, requires_grad=True)
        y = D(x_, sigma)
        loss = (y - 1).abs().square().sum()
        grads = torch.autograd.grad(loss, [x_, sigma, *D.net.parameters()])
        return [y, *grads]

    want = run(recompute=False, fuse=False)
    for options in ({}, {"recompute": False}, {"fuse": False}):
        for a, b in zip(run(**options), want, strict=True):
            assert a.device == b.device and rel(a, b) < 1e-4


def test_no_slice_is_written_in_a_recorded_call():
    """PyTorch's engine is not safe for it with two devices (see _Assembled)."""
    D = mr.Denoiser(seeded(Block), 6, device="cpu", dtype=None, recompute=False, seed=1)
    x = cplx(2, 12, 10, 8, seed=5).requires_grad_()
    y = D(x, torch.tensor(0.3, requires_grad=True))
    todo, seen = [y.grad_fn], set()
    while todo:
        step = todo.pop()
        if step is not None and step not in seen:
            seen.add(step)
            todo += [following for following, _ in step.next_functions]
    names = {type(step).__name__ for step in seen}
    assert any("Convolution" in name for name in names)
    assert not any("CopySlices" in name for name in names)


def test_dropout_is_the_same_the_second_time():
    class Drop(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(()))

        def forward(self, x):
            return F.dropout(self.w * x, 0.5, self.training)

    net = nn.Sequential(Drop(), nn.Dropout(0.0))
    D = mr.Denoiser(net, 4, spatial=2, device="cpu", randshift=False, scale=None)
    x = cplx(8, 8, seed=6)
    y = D(x)
    y_then = y.detach().clone()
    (g,) = torch.autograd.grad(y, net[0].w, y_then)
    assert rel(g, y_then.abs().square().sum()) < 1e-5  # y is linear in w


def test_forward_mode_and_second_derivatives_when_recorded():
    net = seeded(Block)
    D = mr.Denoiser(net, 6, device="cpu", dtype=None, recompute=False, fuse=False, scale=None, randshift=False)  # fmt: skip # noqa: E501
    x, v = cplx(6, 6, 6, seed=7), cplx(6, 6, 6, seed=8)
    _, ahead = torch.func.jvp(D, (x,), (v,))
    h = 1e-2
    with torch.no_grad():
        assert rel(ahead, (D(x + h * v) - D(x - h * v)) / (2 * h)) < 3e-2


# --- on a card ----------------------------------------------------------------------------  # fmt: skip  # noqa: E501


@CUDA
def test_the_card_has_a_half_precision_copy_that_follows_the_weights():
    net = seeded(Block)
    x = cplx(16, 16, 16, seed=9)
    D = mr.Denoiser(net, 8, randshift=False, dtype="auto")
    with torch.no_grad():
        a = D(x, 0.1)
        held = D._copy[0]
        assert held.conv1.weight.dtype in (torch.bfloat16, torch.float16)
        assert held.norm1.weight.dtype == held.film.weight.dtype == torch.float32
        assert net.conv1.weight.dtype == torch.float32
        assert net.conv1.weight.device.type == "cpu"
        exact = mr.Denoiser(net, 8, randshift=False, dtype=None)
        assert rel(a, exact(x, 0.1)) < 2e-2
        D(x, 0.1)
        assert D._copy[0] is held
        net.tail.weight.mul_(2)
        assert rel(D(x, 0.1), exact(x, 0.1)) < 2e-2
        assert D._copy[0] is not held
    D.release()
    assert D._copy is None


@CUDA
@pytest.mark.parametrize("last", [False, True])
def test_a_large_network_leaves_the_card_between_long_calls(monkeypatch, last):
    Denoiser = mr.Denoiser
    monkeypatch.setattr(Denoiser, "_small", lambda *_: False)
    monkeypatch.setattr(Denoiser, "_leaves", lambda *_: True)  # however short the call
    net, x = seeded(Block), cplx(16, 16, 16, seed=9)
    how = {"randshift": False, "graphs": False, "channels_last": last}
    D = mr.Denoiser(net, 8, **how)
    with torch.no_grad():
        a = D(x, 0.1)
        held = D._copy[0]
        assert {t.device.type for t in D._parts()} == {"cpu"}
        assert all(t.is_pinned() for t in D._parts())
        first = D._copy[3][2]
        assert rel(D(x, 0.1), a) < 1e-6
        assert D._copy[0] is held and D._copy[3][2] is first
        net.tail.weight.mul_(2)  # seen, as before
        assert rel(D(x, 0.1), mr.Denoiser(net, 8, **how)(x, 0.1)) < 1e-6
        monkeypatch.setattr(Denoiser, "_leaves", lambda *_: False)
        D(x, 0.1)
        assert {t.device.type for t in D._parts()} == {"cuda"}


@CUDA
@pytest.mark.parametrize("home", ["cpu", "cuda"])
def test_a_pass_that_does_not_fit_is_split(home):
    class Greedy(nn.Module):
        def forward(self, x):
            if x.shape[0] > 1:
                raise torch.OutOfMemoryError("too much")
            return 2 * x

    x = cplx(16, 16, seed=10).to(home)
    D = mr.Denoiser(Greedy(), 4, spatial=2, batch=4)
    with torch.no_grad():
        assert rel(D(x), 2 * x) < 1e-5
    assert "1 patch(es) per pass" in D.plan(x)


@CUDA
def test_streaming_with_work_queued_on_the_card():
    # Staging buffers must not be filled while earlier work still uses the memory.
    net, x = seeded(Block), cplx(24, 16, 16, seed=11)
    D = mr.Denoiser(net, 8, randshift=False, batch=2, dtype=None)
    busy = torch.randn(3000, 3000, device="cuda")
    with torch.no_grad():
        want = D(x)
        for _ in range(20):
            for _ in range(10):
                busy = torch.nn.functional.normalize(busy @ busy)
            block = torch.ones(2, 8, 8, 8, dtype=torch.complex64, device="cuda")
            block.mul_(busy.sum())
            del block
            assert rel(D(x), want) < 1e-5


# --- in solvers -----------------------------------------------------------------------------  # fmt: skip  # noqa: E501


def problem(device="cpu", shape=(16, 16)):
    maps = cplx(3, *shape, seed=1).to(device)
    mask = (cplx(*shape, seed=2).real > -0.3).to(device)
    A = mr.Sense(maps / maps.abs().square().sum(0).sqrt(), mask=mask)
    return A, A.H(A(cplx(*shape, seed=3).to(device)))


class Shrink(nn.Module):
    """A network that is a proximal step: of ``w / 2 |x|^2``."""

    def __init__(self, w=0.3):
        super().__init__()
        self.f = nn.Parameter(torch.tensor(1 / (1 + w / 0.5)))
        self.levels, self.numbers = [], []

    def forward(self, x, sigma=None, step=None):
        if sigma is not None:
            self.levels.append(round(float(sigma[0]), 6))
        self.numbers.append(step)
        return self.f * x


@pytest.mark.parametrize("device", DEVICES)
def test_as_a_prior(device):
    A, b = problem(device)
    D = mr.Denoiser(Shrink(), 8, spatial=2)
    want = mr.admm(A.N, b, mr.priors.L2(0.3), rho=0.5, iters=10)
    kept = b.clone()
    with torch.no_grad():
        got = mr.admm(A.N, b, mr.priors.ImplicitPrior(D), rho=0.5, iters=10)
    assert rel(got, want) < 1e-5 and torch.equal(b, kept)
    # And the gradient of the solution, by the network's weight.
    x = mr.admm(A.N, b, mr.priors.ImplicitPrior(D), rho=0.5, iters=60)
    (g,) = torch.autograd.grad(x.abs().square().sum(), D.net.f)
    values = []
    for h in (1e-3, -1e-3):
        with torch.no_grad():
            other = mr.Denoiser(Shrink(), 8, spatial=2)
            other.net.f.add_(h)
            x = mr.admm(A.N, b, mr.priors.ImplicitPrior(other), rho=0.5, iters=60)
            values.append(float(x.abs().square().sum()))
    assert float(g) == pytest.approx((values[0] - values[1]) / 2e-3, rel=1e-2)


def test_levels_and_numbers_of_the_iterations():
    A, b = problem()
    levels = (0.4, 0.2, 0.1)

    def prior(iters=None):
        D = mr.Denoiser(Shrink(), None, spatial=2, device="cpu", skip_zero=False)
        return mr.priors.ImplicitPrior(D, levels, step=True), D.net

    want = [0.4, 0.2, 0.1, 0.1]
    for solve in (mr.admm, mr.fista):
        p, net = prior()
        for _ in range(2):  # a second run starts over
            net.levels.clear(), net.numbers.clear()
            with torch.no_grad():
                solve(A.N, b, p, iters=4)
            # admm ends with a linear solve: a step after it reaches no image.
            n = 3 if solve is mr.admm else 4
            assert net.levels == pytest.approx(want[:n])
            assert net.numbers == [0, 1, 2, 3][:n]
    p, net = prior()
    with torch.no_grad():
        mr.Unrolled(mr.ADMMBlock(p), 4)(A.N, b)
    assert net.levels == pytest.approx(want[:3])
    p, net = prior()
    with torch.no_grad():
        mr.Unrolled(mr.ISTBlock(p), 4)(A.N, b)
    assert net.levels == pytest.approx([*want, 0.1])  # the output's own step


def test_an_unrolled_solver_is_the_solver():
    A, b = problem()
    prior = mr.priors.L1(0.02)
    with torch.no_grad():
        want = mr.admm(A.N, b, prior, iters=5, rho=0.5, cg_drop=0)
        model = mr.Unrolled(mr.ADMMBlock(prior), 5)
        assert rel(model(A.N, b), want) < 1e-5
        images = list(model.steps(A.N, b))
        assert len(images) == 5 and rel(images[-1], want) < 1e-5
        blocks = mr.Unrolled([mr.ADMMBlock(prior) for _ in range(5)])
        assert rel(blocks(A.N, b), want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block", [mr.ADMMBlock, mr.FISTABlock, mr.ISTBlock])
def test_unrolled_checkpoints_keep_the_gradient(device, block):
    A, b = problem(device)

    def run(checkpoint):
        net = seeded(mr.nets.UNet, 2, spatial=2, widths=(8, 16), groups=4, noise=True)
        nn.init.normal_(net.tail.space.weight, std=0.1)
        priors = [
            mr.priors.ImplicitPrior(
                mr.Denoiser(net, 8, spatial=2, device=device, dtype=None),
                nn.Parameter(torch.tensor(0.1)),
            )
        ]
        if block is mr.ADMMBlock:  # with random shifts of its own
            priors.append(mr.priors.Wavelet((-2, -1), nn.Parameter(torch.tensor(0.05))))
        priors = priors if len(priors) > 1 else priors[0]
        model = mr.Unrolled(block(priors), 3, checkpoint=checkpoint).to(device)
        start = b.clone().requires_grad_()
        y = model(A.N, start)
        wanted = [p for p in model.parameters() if p.requires_grad]
        assert len(wanted) >= len(list(net.parameters())) + 1
        return [y, *torch.autograd.grad((y - 1).abs().square().sum(), [start, *wanted])]

    torch.manual_seed(0)
    want = run(False)
    torch.manual_seed(0)
    for a, b_ in zip(run(True), want, strict=True):
        assert rel(a, b_) < 1e-4


def test_detached_steps():
    A, b = problem()
    net = Shrink()
    D = mr.Denoiser(net, None, spatial=2, device="cpu")
    model = mr.Unrolled(mr.ADMMBlock(mr.priors.ImplicitPrior(D)), 3, detach=True)
    model.block(0).rho.requires_grad_()
    for image in model.steps(A.N, b):
        if image.requires_grad:
            image.abs().square().sum().backward()
    assert model.block(0).rho.grad is not None
    with pytest.raises(ValueError, match="how many"):
        mr.Unrolled(mr.ADMMBlock(mr.priors.L1(1.0)))


# --- saving, and bartorch -----------------------------------------------------------------  # fmt: skip  # noqa: E501


def test_copies_and_pickles():
    import io

    D = mr.Denoiser(
        nn.Conv2d(2, 2, 3, padding=1), 4, spatial=2, device="cpu", seed=3, batch=1
    )
    x = cplx(8, 8, seed=12)
    with torch.no_grad():
        D(x)
        file = io.BytesIO()
        torch.save(D, file)
        file.seek(0)
        others = [copy.deepcopy(D), torch.load(file, weights_only=False)]
        want = D(x)
        for other in others:
            # The same shifts; how many patches go together is timed, and that
            # may change the last digit.
            assert (other(x) - want).abs().max() < 1e-6
    assert set(D.state_dict()) == {"net.weight", "net.bias"}


@pytest.mark.parametrize("scale", ["peak", "whiten"])
def test_against_bartorch(scale):
    learning = pytest.importorskip("bartorch.learning")
    options = {"spatial": 2, "widths": (8, 16), "groups": 4, "noise": True}
    theirs = learning.UNet(6, **options)
    ours = mr.nets.UNet(6, **options)
    nn.init.normal_(theirs.tail.space.weight)
    ours.load_state_dict(theirs.state_dict())
    x = cplx(2, 3, 16, 16, seed=13)
    patchwise = learning.Patchwise(theirs, (16, 16), device="cpu", shift=False)
    net = learning.ComplexNet(patchwise, spatial=2, channels=1, normalize=scale)
    D = mr.Denoiser(ours, 16, spatial=2, channels=1, scale=scale, device="cpu", dtype=None)  # fmt: skip # noqa: E501
    with torch.no_grad():
        # Whitening divides by eigenvalues, theirs summed in float32.
        assert rel(D(x, 0.1), net(x, 0.1)) < (1e-5 if scale == "peak" else 1e-3)
    assert math.isfinite(float(D(x, 0.1).detach().abs().sum()))


@pytest.mark.parametrize("heads", [True, False])
@pytest.mark.parametrize("masked", [True, False])
def test_attention_is_given_what_the_fused_kernels_take(heads, masked, monkeypatch):
    """Four axes, dense: for others PyTorch writes all weights out."""
    given = []

    class Attention(nn.Module):
        def forward(self, x):
            q, k, v = (x * s for s in (1.0, 2.0, 0.5))
            mask = (torch.eye(6) > 0).expand(2, 6, 6) if masked else None
            if heads:
                q, k, v = (t.unflatten(-1, (2, 4)).transpose(1, 2) for t in (q, k, v))
                mask = None if mask is None else mask[:, None]
            return kernel(q, key=k, value=v, attn_mask=mask)

    kernel = F.scaled_dot_product_attention
    x = torch.randn(2, 8, 6).mT  # not dense
    want = Attention()(x)
    monkeypatch.setattr(_networks, "_on_card", lambda t: True)

    class Watch(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is kernel:
                given.append(args[:3])
            return func(*args, **(kwargs or {}))

    with Watch(), _networks.fused():
        out = Attention()(x)
    assert rel(out, want) < 1e-6
    ((q, k, v),) = given
    assert all(t.dim() == 4 and t.is_contiguous() for t in (q, k, v))


# --- how passes are launched -------------------------------------------------------


def test_what_the_denoiser_may_take_grows_with_the_program(monkeypatch):
    card, held, highest = torch.device("cuda"), 0, 0
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: held)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: highest)
    left = 40 << 30
    monkeypatch.setattr(_denoiser._stream, "spare", lambda _: left)
    found = []
    for held in (0, 1 << 30, 6 << 30):  # noqa: B007
        found.append(_denoiser._room(card) >> 20)
    assert found == [256, 256, 614]
    highest = 8 << 30  # which the encoding needed: nobody sees it taken again
    assert _denoiser._room(card) >> 20 == 2048
    left = 100 << 20  # beside the headroom, on a smaller card
    assert _denoiser._room(card) >> 20 == 100
    monkeypatch.setattr(_denoiser._stream, "resident", lambda: (0, 0))
    assert _denoiser._room(torch.device("cpu")) >> 20 == 256


def tuned(
    speed,
    kinds=("last", "graph", "batch"),
    each=1,
    last=1.0,
    room=256,
    limit=16,
    patches=1000,
    recording=0.0,
):
    """What the denoiser settles for, where ``speed(way)`` is what it would measure.
    In MiB, a patch takes ``each``, ``last`` times that with the channels last."""
    pace, tried = _denoiser._Pace(kinds), []
    sizes = int(each * 2**20), int(each * last * 2**20)
    how = {"patches": patches, "recording": recording}
    load = _denoiser._Load(*sizes, limit=limit, room=room << 20, **how)
    pace.load = lambda: load
    while pace.kinds:
        tried.append(pace.now)
        pace._judge(speed(pace.now))
    return pace.now, tried


def test_the_fastest_way_is_kept():
    Way = _denoiser._Way
    # A busy card: nothing helps, and each is tried once.
    way, tried = tuned(lambda way: 50.0)
    assert way == Way()
    assert tried == [Way(), Way(last=True), Way(graph=True), Way(2)]
    # One that waits: 10 ms to launch a pass, or 1 from a graph; 1 ms a patch.
    way, _ = tuned(lambda w: w.batch / max(w.batch, 1 if w.graph else 10))
    assert way == Way(1, graph=True)
    way, _ = tuned(lambda w: w.batch / max(w.batch, 10), ["batch"])
    assert way == Way(16)
    way, _ = tuned(lambda w: w.batch, ["batch"], limit=5)
    assert way == Way(4)
    # A network that cannot be recorded.
    way, _ = tuned(lambda w: 0.0 if w.graph else 1.0 + w.last)
    assert way == Way(last=True)


def test_low_memory_comes_first():
    Way = _denoiser._Way
    # A UNet on an A40, 1/ms. Patches of 64 in 183 MiB: a graph is a fifth faster and
    # fits, two patches at once are not even tried.
    way, tried = tuned(lambda w: 1.2**w.graph * w.batch, each=183)
    assert way == Way(graph=True)
    assert tried == [Way(), Way(last=True), Way(graph=True)]
    # Patches of 32 in 23 MiB: up to four at once, 115 MiB of activations.
    ms = {(1, 0): 6.8, (1, 1): 1.7, (2, 1): 2.6, (4, 1): 4.3, (8, 1): 8.2}
    way, tried = tuned(lambda w: w.batch / ms[w.batch, w.graph], each=23)
    assert way == Way(4, graph=True) and max(w.batch for w in tried) == 8
    # Patches of 32 in 32 MiB, 1/ms: eight fit without a graph only, and are faster.
    ms = {(1, 0): 6.0, (1, 1): 2.1, (2, 1): 3.6, (4, 1): 5.8, (8, 0): 9.1}
    way, _ = tuned(lambda w: w.batch / ms[w.batch, w.graph], each=32)
    assert way == Way(8)
    # A little faster is not worth more memory.
    assert tuned(lambda w: 1.05**w.graph * w.batch**0.1, each=50)[0] == Way()
    # Less memory at about the same speed is taken, but not at a real loss.
    assert tuned(lambda w: 0.97**w.last, each=186, last=0.7)[0] == Way(last=True)
    assert tuned(lambda w: 0.9**w.last, each=186, last=0.7)[0] == Way()
    assert tuned(lambda w: 1.05**w.last, each=100, last=1.3)[0] == Way()
    # A large network, 502 MiB a patch: alone it stays at one at a time; after an
    # encoding with a higher peak it may use what was needed there.
    # mri2qmap's teacher on an A40: a graph helps one patch alone, not two together.
    kinds, ms = ("graph", "batch", "plain"), {1: (55.8, 45.9), 2: (40.3, 41.5)}
    speed = lambda w: 1 / ms.get(w.batch, (38.5, 41.2))[w.graph]  # noqa: E731
    way, _ = tuned(speed, kinds, each=502, room=3000)
    assert way == Way(2)
    large = {"each": 502, "kinds": ("batch",)}
    assert tuned(lambda w: w.batch**0.35, **large)[0] == Way()
    assert tuned(lambda w: w.batch**0.35, room=3000, **large)[0] == Way(batch=4)


def test_what_a_graph_costs_to_record_counts():
    """One that is too large to stay is made again in every call.  Patches of 32 of a
    32x432x496 volume on an A40, about: 224 a call, 40 MiB each."""
    Way = _denoiser._Way
    kinds = "graph", "batch", "plain"
    ms = lambda w: max(1.1 * w.batch + 0.5, 0 if w.graph else 7)  # noqa: E731
    speed = lambda w: 1e3 * w.batch / ms(w)  # noqa: E731
    how = {"each": 40, "room": 450, "patches": 224}
    assert tuned(speed, kinds, **how)[0] == Way(4, graph=True)
    way, tried = tuned(speed, kinds, recording=0.09, **how)
    assert way == Way(8)
    # What a UNet takes there: a graph is a tenth faster by the pass, not the call.
    by = {(1, 0): 6.7, (1, 1): 2.1, (2, 1): 3.0, (4, 1): 4.6, (8, 1): 7.3, (8, 0): 8.3}
    took = lambda w: 1e3 * w.batch / by[w.batch, w.graph]  # noqa: E731
    some = {"each": 22.5, "room": 256, "patches": 224}
    assert tuned(took, kinds, recording=0.013, **some)[0] == Way(8)
    # Not by way of two patches launched one by one, slower than one from a graph.
    assert Way(2) not in tried
    # A small one is recorded once and for all.
    how |= {"each": 5, "room": 256}
    assert tuned(speed, kinds, recording=0.09, **how)[0].graph


@pytest.mark.parametrize("patches", [1, 3, 27])
def test_the_way_is_found_over_many_calls(patches, monkeypatch):
    """Also where a call is a single pass, as for one slice."""
    now = [0.0]
    monkeypatch.setattr(_denoiser._Pace, "_clock", staticmethod(lambda _: now[0]))
    D = mr.Denoiser(nn.Identity(), 8, graphs="auto", batch="auto")
    shape = (8, 8, 8)
    D._cost[shape, False] = 1 << 20
    for _ in range(40):
        pace, left = D._open(shape, patches), patches
        while left:
            count = min(pace.now.batch, left)
            pace.start(None)
            now[0] += 1.0 + count / 8 if pace.now.graph else 6.0 + count / 8
            pace.stop(None, count)
            left -= count
    # A processor has no graphs, but takes patches together.
    assert not pace.kinds and pace.now.graph == (D.device.type == "cuda")
    assert pace.now.batch == {1: 1, 3: 2, 27: 4}[patches]


class Host(nn.Module):
    """Copies from host memory in every pass, which a CUDA graph cannot."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(*[nn.Conv3d(2, 2, 3, padding=1) for _ in range(20)])

    def forward(self, x):
        return self.net(x) * torch.arange(1.0, 3.0).to(x.device)[:, None, None, None]


@pytest.mark.parametrize("net", [lambda: mr.nets.DRUNet(2, (8, 16)), lambda: mr.nets.UNet(2)])  # fmt: skip # noqa: E501
@pytest.mark.parametrize("device", DEVICES)
def test_no_part_of_a_network_changes_the_order_of_the_axes(net, device):
    """What is joined to the features may lie otherwise, as a map of the noise."""
    if device == "cpu" and not torch.ops.mkldnn._is_mkldnn_bf16_supported():
        pytest.skip("PyTorch's own convolutions in bfloat16, which keep no order")
    net, seen = net().to(device), []

    def look(_module, given):
        last = torch.channels_last_3d
        seen.append(given[0].is_contiguous(memory_format=last))

    for m in net.modules():
        if isinstance(m, nn.Conv3d | nn.ConvTranspose3d):
            m.register_forward_pre_hook(look)
    D = mr.Denoiser(net, 16, device=device, dtype=torch.bfloat16, channels_last=True)
    x = cplx(16, 16, 16, seed=1).to(device).requires_grad_()
    given = (x, 0.05) if isinstance(net, mr.nets.DRUNet) else (x,)
    D(*given).abs().sum().backward()
    assert seen and all(seen)


def test_patches_go_together_on_a_processor(monkeypatch):
    """As many as pay and stay small, in the gradient too; the numbers are the same."""
    now, count = [0.0], []

    class Net(Local):
        def forward(self, x):
            if not hasattr(x, "fake_mode"):  # read, not run
                count.append(x.shape[0])
                now[0] += 1.0 + x.shape[0] / 8
            return super().forward(x)

    monkeypatch.setattr(_denoiser._Pace, "_clock", staticmethod(lambda _: now[0]))
    torch.manual_seed(0)
    net, x = Net(2), cplx(32, 32, 32, seed=1)
    D, one = (
        mr.Denoiser(net, 8, device="cpu", dtype=None, batch=b) for b in ("auto", 1)
    )
    found = {}
    for name, denoiser in (("auto", D), ("one", one)):
        for _ in range(2):  # the gradient takes what the calls before it found
            y = x.clone().requires_grad_()
            net.zero_grad()
            denoiser(y).abs().square().sum().backward()
        found[name] = y.grad, net.conv.weight.grad.clone()
        if name == "auto":
            most = max(count[-4:])
            assert most > 1 and next(iter(D._pace.values())).now.batch >= most
    for a, b in zip(found["auto"], found["one"], strict=True):
        assert rel(a, b) < 1e-5
    monkeypatch.setattr(_denoiser, "_room", lambda _: 0)
    tight = mr.Denoiser(net, 8, device="cpu")
    count.clear()
    with torch.no_grad():
        tight(x)
    assert set(count) == {1}


@CUDA
@pytest.mark.parametrize("home", ["cpu", "cuda"])
@pytest.mark.parametrize("recordable", [True, False])
def test_graphs_by_themselves(home, recordable, monkeypatch):
    judge = _denoiser._Pace._judge  # as if every change were worth it, if possible
    monkeypatch.setattr(
        _denoiser._Pace,
        "_judge",
        lambda self, rate: judge(
            self, rate and (self.kinds[0] != "plain") * 2.0 * (self.rate or 1.0)
        ),
    )
    whole = seeded(Host)
    net = whole if not recordable else whole.net
    x = cplx(48, 40, 40, seed=3).to(home)
    options = {"patch": 8, "dtype": None, "randshift": False}
    want = mr.Denoiser(net, graphs=False, batch=1, **options)(x)
    D = mr.Denoiser(net, **options)
    with torch.no_grad():
        for _ in range(3):
            assert rel(D(x), want) < 1e-5
        (pace,) = D._pace.values()
        assert not pace.kinds and pace.now.graph is recordable
        assert pace.now.batch == 16
        for p in net.parameters():  # a kept graph sees new weights
            p.mul_(1.1)
        want = mr.Denoiser(net, graphs=False, batch=1, **options)(x)
        assert rel(D(x), want) < 1e-5
        D.release()
        assert D._recorded is None


@CUDA
@pytest.mark.parametrize("home", ["cpu", "cuda"])
def test_activations_are_handed_back(home):
    """What runs next in a solver, a library's plan perhaps, may need the card."""
    net = mr.nets.UNet(2, widths=(32, 64), noise=True)
    x = cplx(96, 64, 64, seed=3).to(home)
    D = mr.Denoiser(net, 64)

    def idle():
        return torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    gc.collect()
    torch.cuda.empty_cache()
    before = idle()  # blocks that tensors of other tests hold a part of
    with torch.no_grad():
        D(x, 0.1)
        D(x, 0.1)
    assert idle() - before <= 64 << 20


@CUDA
@pytest.mark.parametrize("spatial", [2, 3])
def test_channels_last_is_the_same(spatial):
    net = mr.nets.UNet(2, spatial=spatial, widths=(8, 16), groups=4, noise=True)
    nn.init.normal_(net.tail.space.weight, std=0.1)
    x = cplx(*(24, 16, 16)[:spatial], seed=4)
    a, b = (
        mr.Denoiser(net, 8, spatial=spatial, dtype=None, channels_last=last, seed=2)(
            x, 0.1
        )
        for last in (False, True)
    )
    assert rel(a, b) < 1e-4


@pytest.mark.parametrize("value", [1.00390625, 1.01171875, 3.3e38, float("nan"), 0.0])
@pytest.mark.parametrize("voxels", [3, 64])
def test_bfloat16_is_rounded_as_pytorch_does(value, voxels):
    """To even in the middle; written through the shift, which is not normalised."""
    x = seeded(torch.randn, 1, 2, voxels).bfloat16()
    shift = torch.full((1, 2), value)
    zero = torch.full((1, 2), -1.0)  # 1 + scale = 0
    with torch.no_grad():
        y = mr.nets.group_norm_silu(x, 1, None, None, zero, shift, silu=False)
    want = shift.bfloat16()[..., None].expand_as(y)
    assert torch.equal(y.nan_to_num(7.0), want.nan_to_num(7.0))


def test_a_processor_with_matrix_units_uses_them(monkeypatch):
    net = mr.nets.UNet(2, widths=(8, 16), groups=4, noise=True)
    nn.init.normal_(net.tail.space.weight, std=0.1)
    x = cplx(16, 16, 16, seed=4)
    results = []
    for there in (False, True):
        monkeypatch.setattr(_denoiser, "_matrix_units", lambda there=there: there)
        assert mr.Denoiser(net, 8, device="cpu", dtype=None).dtype is None
        D = mr.Denoiser(net, 8, device="cpu", seed=2, dtype="auto")
        assert D.dtype == (torch.bfloat16 if there else None)
        assert ("channels last" in D.plan(x)) == there
        x.requires_grad_()
        y = D(x, 0.1)
        results.append((y.detach(), *torch.autograd.grad(y.abs().square().sum(), x)))
    for a, b in zip(*results, strict=True):
        assert rel(b, a) < 3e-2


class Views(nn.Module):
    """A network that needs its features stored channel by channel."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(2, 2, 3, padding=1)

    def forward(self, x):
        return self.conv(x.view(len(x), -1).view(x.shape))


@pytest.mark.parametrize("device", DEVICES)
def test_a_network_that_views_its_features_runs(device):
    x = cplx(16, 16, 16, seed=4)
    options = dict(device=device, dtype=torch.bfloat16, seed=1)
    D = mr.Denoiser(seeded(Views), 8, **options)
    if device == "cuda":  # as if the first passes had chosen it
        D._open((8, 8, 8), 8).now = _denoiser._Way(last=True)
    else:
        D._lays_last = lambda net: D.channels_last == "auto"
    with torch.no_grad():
        y = D(x)
        want = mr.Denoiser(seeded(Views), 8, channels_last=False, **options)(x)
    assert D.channels_last is False
    assert rel(y, want) < 1e-6
    # While gradients are recorded a card runs the network itself, channels first.
    with torch.no_grad(), pytest.raises(RuntimeError, match="view size"):
        mr.Denoiser(seeded(Views), 8, channels_last=True, **options)(x)


@pytest.mark.parametrize("how", [{}, {"padding": 1}, {"stride": 2, "padding": (1, 0, 1)}, {"padding": "same"}, {"groups": 2, "dilation": 2}])  # fmt: skip # noqa: E501
@pytest.mark.parametrize("bias", [True, False])
def test_small_convolutions_on_the_cpu(how, bias):
    """One image, few enough values for PyTorch to leave oneDNN out."""
    conv = seeded(nn.Conv3d, 4, 6, 3, bias=bias, **how)
    x = seeded(torch.randn, 1, 4, 9, 8, 10)
    want = conv(x).detach()
    with torch.no_grad(), _networks.fused():
        assert _networks._left_slow(x)
        assert rel(conv(x), want) < 1e-6
    with _networks.fused():  # recorded for a gradient, PyTorch's own
        assert not _networks._left_slow(x)
        assert rel(conv(x), want) < 1e-6


# --- the axes of an image ---------------------------------------------------------


ORDERS = [
    ((2, 6, 18, 12, 10), (0, 1, 2, 3, 4)),
    ((2, 6, 18, 12, 10), (4, 0, 1, 2, 3)),  # the readout in front of everything
    ((2, 6, 18, 12, 10), (3, 1, 4, 0, 2)),
    ((6, 18, 12, 10), (3, 2, 0, 1)),
    ((3, 2, 6, 18, 12, 10), (5, 1, 0, 3, 2, 4)),  # two axes of images
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scale", ["peak", "whiten"])
@pytest.mark.parametrize("shape, order", ORDERS)
def test_a_denoiser_for_axes_in_another_order(device, scale, shape, order):
    torch.manual_seed(3)
    x = cplx(*shape, seed=3)
    net = seeded(nn.Conv3d, 12, 12, 3, padding=1).requires_grad_(False)
    D = mr.Denoiser(net, (6, 8, 5), channels=1, scale=scale, device=device, dtype=None, seed=4)  # fmt: skip # noqa: E501
    twin = mr.Denoiser(net, (6, 8, 5), channels=1, scale=scale, device=device, dtype=None, seed=4)  # fmt: skip # noqa: E501
    M = twin.moved(order)
    y, z = x.clone().requires_grad_(), x.permute(order).contiguous().requires_grad_()
    a, b = D(y), M(z)
    assert b.is_contiguous() and rel(b, a.permute(order)) < 1e-6
    v = cplx(*shape, seed=5)
    (g,) = torch.autograd.grad((a.conj() * v).real.sum(), y)
    (h,) = torch.autograd.grad((b.conj() * v.permute(order)).real.sum(), z)
    assert rel(h, g.permute(order)) < 1e-6
    with torch.no_grad():
        a, z = D(x), z.detach()
        b = M._call(z, None, {}, z)  # may write over its input, as in a solver
    assert b.is_contiguous() and rel(b, a.permute(order)) < 1e-6
    back = [order.index(i) for i in range(len(order))]
    assert M.moved(back)._order is None
    assert M.plan(x.permute(order)).splitlines()[1] == D.plan(x).splitlines()[1]


@pytest.mark.parametrize("patch, randshift, scale", [(4, False, None), ((4, 6, 5), False, 2.0), (4, True, None), (4, False, "peak"), (None, False, None)])  # fmt: skip # noqa: E501
def test_reach_of_a_denoiser_is_what_it_reads(patch, randshift, scale):
    shape = (2, 3, 12, 12, 8)
    net = seeded(nn.Conv3d, 6, 6, 5, padding=2).requires_grad_(False)
    D = mr.Denoiser(net, patch, channels=1, randshift=randshift, scale=scale, device="cpu", dtype=None)  # fmt: skip # noqa: E501
    reach = D.reach(shape)
    assert reach[:2] == (0, None)
    whole = randshift or patch is None or scale == "peak"
    assert (reach[2] is None) == whole and (whole or reach[2] == 3)
    assert D.moved((4, 0, 1, 2, 3)).reach((8, 2, 3, 12, 12)) == (reach[4], *reach[:4])
    assert D.reach(shape, scaled=True)[2] == (None if randshift or patch is None else 3)
    x = cplx(*shape, seed=1).requires_grad_()
    out = D(x)
    for at in ((0, 1, 5, 6, 3), (1, 2, 11, 0, 7)):
        (g,) = torch.autograd.grad(out[at].abs(), x, retain_graph=True)
        read = g.abs() > 0
        for axis, n in enumerate(reach):
            if n is not None:
                rows = read.movedim(axis, 0).flatten(1).any(1).nonzero().flatten()
                assert (rows - at[axis]).abs().max() <= n


@pytest.mark.skipif(_runtime._heap() is None, reason="no glibc heap to give back")
def test_freed_memory_goes_back_to_the_system():
    def resident():
        with open("/proc/self/statm") as file:
            return int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

    def pieces():  # below the size at which each piece has its own mapping
        made = [torch.ones(1 << 14) for _ in range(1024)]  # 64 MiB in all
        last = made[-1].clone()  # above them: nothing can shrink by itself
        time.sleep(1.0)  # a run worth it
        return last

    with _runtime.heap_returned():
        pieces()
    before = resident()
    with _runtime.heap_returned():
        last = pieces()
    assert resident() - before < 16 << 20
    assert last[0] == 1


def test_a_gradient_takes_what_there_is_by_then(monkeypatch):
    """Patches together were chosen in the forward call; a card may be fuller after."""
    from mrlang import _denoiser

    D = mr.Denoiser(nn.Conv2d(2, 2, 3, padding=1), 4, spatial=2, device="cpu", seed=3)
    D.randshift, seen, back = False, [], _denoiser._Job._back
    x = cplx(8, 8, seed=12).requires_grad_()

    def watched(self, net, units, *rest):
        seen.append(len(units))
        return back(self, net, units, *rest)

    monkeypatch.setattr(_denoiser._Job, "_back", watched)
    at_once = [4]
    monkeypatch.setattr(
        _denoiser._Job, "_recorded_at_once", lambda self, first, more: at_once[0]
    )
    grads = []
    for later in (4, 1):
        at_once[0] = 4
        y = D(x)
        at_once[0] = later
        grads.append(torch.autograd.grad(y.abs().square().sum(), x)[0])
    assert seen == [4, 1, 1, 1, 1]
    assert (grads[0] - grads[1]).norm() < 1e-5 * grads[0].norm()


def test_what_is_for_speed_alone_leaves_the_headroom(monkeypatch):
    from mrlang import _stream

    card, mib = torch.device("cuda", 0), 1 << 20
    free, own = [3000 * mib], [5000 * mib]
    monkeypatch.setattr(_stream, "free_memory", lambda device: free[0])
    monkeypatch.setattr(_stream, "_own", lambda device: own[0])
    with mr.memory(headroom=0.2):
        assert _stream.spare(card) == 1400 * mib
        free[0], own[0] = 1500 * mib, 6500 * mib
        assert _stream.spare(card) == 0 < _stream.budget(card)
    with mr.memory(100 * mib, headroom=0.2):
        free[0], own[0] = 3000 * mib, 5000 * mib
        assert _stream.spare(card) == 100 * mib


def test_blocks_go_back_where_they_take_the_headroom(monkeypatch):
    from mrlang import _stream

    now, emptied = {}, []
    cuda, mib = torch.cuda, 1 << 20
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (now["free"] * mib, 0))

    def stats(_):
        kinds = {"reserved_bytes": now["pool"], "allocated_bytes": now["held"]}
        return {k: {"all": {"current": n * mib}} for k, n in kinds.items()}

    monkeypatch.setattr(cuda, "memory_stats_as_nested_dict", stats)
    monkeypatch.setattr(cuda, "empty_cache", lambda: emptied.append(dict(now)))
    with mr.memory(headroom=0.2):
        for free, pool, held, back in (
            (4000, 4000, 1000, 0),  # half of the card is free
            (1000, 7000, 6500, 1),
            (1000, 7000, 6990, 0),  # nothing to speak of
            (2000, 6000, 3000, 1),  # more than what is free
        ):
            now.update(free=free, pool=pool, held=held)
            before = len(emptied)
            _stream.tidy(torch.device("cuda", 0))
            assert len(emptied) - before == back


def test_sums_of_gradients_go_where_they_are_told():
    from mrlang import _networks

    net, x = nn.Linear(3, 2), torch.randn(4, 3)
    weights = list(net.parameters())
    want = torch.autograd.grad(net(x).square().sum(), weights)
    homes, totals = [torch.empty_like(w) for w in weights], [None, None]
    given = list(homes)
    for _ in range(2):
        with _networks.adding(weights, totals, set(), homes):
            torch.autograd.grad(net(x).square().sum(), weights)
    assert homes == [None, None]
    for total, home, w in zip(totals, given, want, strict=True):
        assert total is home
        torch.testing.assert_close(total, 2 * w)


@pytest.mark.parametrize(
    "best, spare, count",
    [(8, 2400, 8), (8, 1230, 5), (1, 2400, 6), (8, 700, 1), (8, 0, 1), (16, 9000, 11)],
)
def test_patches_together_in_a_gradient(monkeypatch, best, spare, count):
    """A program that holds 5 GB, patches of 100 MiB each; without a timing they take
    a tenth of what is held, with one a fifth, and never the headroom.
    The first patch counts too, and what PyTorch and cuDNN take beside the arrays."""
    from mrlang import _stream

    mib = 1 << 20
    D = mr.Denoiser(nn.Identity(), 4, spatial=2, device="cpu")
    D.device = torch.device("cuda", 0)
    job = object.__new__(_denoiser._Job)
    job.owner, job.shape = D, (2, 4, 4)
    D._pace[job.shape] = pace = _denoiser._Pace([])
    pace.best = pace.best._replace(batch=best)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 5120 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 5120 * mib)
    monkeypatch.setattr(_stream, "spare", lambda _: spare * mib)
    monkeypatch.setattr(_stream, "budget", lambda _: 6000 * mib)
    monkeypatch.setattr(_denoiser._runtime, "release_scratch", lambda _: 0)
    assert job._recorded_at_once(500 * mib, 100 * mib) == count


def test_a_batch_of_ones_own_leaves_the_rest_to_be_found(monkeypatch):
    """Passes of that many patches are the ones that are timed."""
    now = [0.0]
    monkeypatch.setattr(_denoiser._Pace, "_clock", staticmethod(lambda _: now[0]))
    D = mr.Denoiser(nn.Identity(), 8, batch=4)
    D._cost[(8, 8, 8), False] = 1 << 20
    pace = D._open((8, 8, 8), 100)
    pace.kinds = ["graph"]  # as on a card
    for _ in range(20):
        now[0] += 1.0 if pace.now.graph else 6.0
        pace.stop(torch.device("cpu"), 4)
    assert not pace.kinds and pace.now == _denoiser._Way(4, graph=True)


def test_more_patches_are_tried_once_there_is_room():
    """The first call does not know how much the rest of a program takes."""
    Way, room = _denoiser._Way, [256]
    pace = _denoiser._Pace(["batch"])
    pace.load = lambda: _denoiser._Load(
        23 << 20, 0, patches=224, room=room[0] << 20, long=True
    )

    def settle():
        while pace.kinds:
            pace._judge(pace.now.batch / (4 + pace.now.batch))
        return pace.now

    assert settle() == Way(8)
    pace.resume()
    assert not pace.kinds and pace.now == Way(8)
    room[0] = 1024
    pace.resume()
    assert pace.now == Way(16) and pace.kinds == ["batch"]
    settle()
    rounds = pace.rate
    pace.resume()  # what was tried is not tried again
    assert not pace.kinds and pace.rate == rounds


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axes", (2, 3))
@pytest.mark.parametrize("kernel, padding", ((3, 1), (5, 2), (3, 0), (1, 0), (4, 3)))
def test_a_grid_doubled_and_convolved_at_once(axes, kernel, padding, device):
    how = {"dtype": torch.float64, "device": device}
    x = torch.randn(2, 5, *range(3, 3 + axes), **how).requires_grad_()
    w = torch.randn(4, 5, *[kernel] * axes, **how).requires_grad_()
    b = torch.randn(4, **how)
    conv = F.conv2d if axes == 2 else F.conv3d
    want = conv(F.interpolate(x, scale_factor=2, mode="nearest"), w, b, padding=padding)
    got = _networks.doubled_convolution(x, w, b, padding)
    assert rel(got, want) < 1e-12
    g = torch.randn_like(want)
    ours, theirs = (torch.autograd.grad(y, (x, w), g) for y in (got, want))
    assert all(rel(a, b) < 1e-12 for a, b in zip(ours, theirs, strict=True))


@pytest.mark.parametrize("device", DEVICES)
def test_doubled_grids_are_only_made_where_something_else_reads_them(
    device, monkeypatch
):
    monkeypatch.setattr(_networks, "_WORTH_SUMMING", 0)
    calls = []
    ours = _networks.doubled_convolution
    counted = lambda *a: calls.append(1) or ours(*a)  # noqa: E731
    monkeypatch.setattr(_networks, "doubled_convolution", counted)
    x = torch.randn(2, 4, 6, 8, 6, device=device)
    w = torch.randn(4, 4, 3, 3, 3, device=device)
    split = w[:, :2]

    def up(**how):
        return F.interpolate(x, mode="nearest", **how)

    def net():
        yield F.conv3d(up(scale_factor=2), w, padding=1)
        yield F.conv3d(up(size=(12, 16, 12)), w, None, 1, 1)
        yield F.conv3d(up(scale_factor=2), w, padding=1, stride=2)
        yield F.conv3d(up(scale_factor=2), split, padding=1, groups=2)
        yield F.conv3d(up(scale_factor=(1, 2, 2)), w, padding=1)
        yield F.conv3d(up(scale_factor=2) + 1.0, w, padding=1)
        yield F.group_norm(up(scale_factor=2), 2)
        yield F.silu(up(scale_factor=2))
        yield torch.cat([up(scale_factor=2), up(scale_factor=2)], 1)

    plain = list(net())
    with _networks.fused():
        fused = [_networks.computed(y) for y in net()]
    assert all(rel(a, b) < 1e-5 for a, b in zip(fused, plain, strict=True))
    assert len(calls) == 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("last", (False, True))
@pytest.mark.parametrize("channels, groups, size", ((8, 2, 4), (6, 6, 9), (512, 4, 3)))
def test_a_norm_takes_the_bias_before_it(channels, groups, size, last, device):
    x = 3 * torch.randn(2, channels, size, size, size, device=device) + 1
    x = x.contiguous(memory_format=torch.channels_last_3d) if last else x
    w, b, o = (5 * torch.randn(channels, device=device) for _ in range(3))
    s, t = torch.randn(2, 2, channels, device=device)
    leaves = [v.requires_grad_() for v in (x, w, b, s, t, o)]
    got = mr.nets.group_norm_silu(x, groups, *leaves[1:])
    y = x + o[:, None, None, None]
    want = mr.nets.group_norm_silu(y, groups, *leaves[1:5])
    assert rel(got, want) < 1e-5
    g = torch.randn_like(want)
    ours, theirs = (torch.autograd.grad(v, leaves, g) for v in (got, want))
    for a, b in zip(ours[:5], theirs[:5], strict=True):
        assert rel(a, b) < 1e-4
    # A norm of all channels takes no part of a common shift: its gradient is small.
    assert (ours[5] - theirs[5]).abs().max() < 1e-3 * g.norm()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("lean", (False, True))
def test_biases_wait_for_the_norm(lean, dtype, device, monkeypatch):
    """A UNet gives the same whether its biases are added at once or not, and does so
    for only those convolutions that another reads."""
    torch.manual_seed(1)
    net = mr.nets.UNet(4, widths=(8, 16, 32), groups=2).to(device)
    nn.init.normal_(net.tail.space.weight, std=0.1)
    for m in net.modules():
        if isinstance(m, nn.Conv3d):
            nn.init.normal_(m.bias)
    x = torch.randn(2, 4, 16, 16, 8, device=device)
    passes = []
    ours = _networks._Biased._compute

    def counted(biased, silu=False):
        passes.append(biased._value is None)
        return ours(biased, silu)

    monkeypatch.setattr(_networks._Biased, "_compute", counted)

    def run(apart):
        monkeypatch.setattr(_networks, "_apart_there", lambda x: apart)
        passes.clear()
        given = x.clone().requires_grad_()
        keep = _networks.lean() if lean else contextlib.nullcontext()
        with keep, _networks.fused(), torch.autocast(given.device.type, dtype, enabled=dtype != torch.float32):  # fmt: skip # noqa: E501
            y = _networks.computed(net(given))
        g = torch.autograd.grad(y.float().square().sum(), (given, *net.parameters()))
        return y, g, sum(passes)

    (y, g, few), (want, grads, none) = run(True), run(False)
    # Two strided convolutions, two that a doubled grid goes to, and the last.
    assert (few, none) == (5, 0)
    off = 1e-4 if dtype == torch.float32 else 3e-2
    assert rel(y.float(), want.float()) < off
    names = "x", *(name for name, _ in net.named_parameters())
    far = {n: rel(a, b) for n, a, b in zip(names, g, grads, strict=True)}
    assert max(far.values()) < 3 * off, far


@pytest.mark.parametrize("lead", ((), (3,), (2, 3)))
def test_which_patches_are_empty(lead):
    grid = _denoiser._Grid((7, 8, 5), (3, 4, 6), (1, 2, 0))
    x = torch.zeros(2, *lead, 7, 8, 5, dtype=torch.complex64)
    for _ in range(6):
        at = [int(torch.randint(n, ())) for n in x.shape]
        x[tuple(at)] = 1j
    want = [
        any(bool(x[i][image].any()) for image, _ in grid.pieces(place))
        for place in grid.places
        for i in range(2)
    ]
    assert grid.full(x) == want and 0 < sum(want) < len(want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_weights_are_made_ready_once_for_all_passes(dtype, device, monkeypatch):
    """The gradients of one weight that is used as it is, for a doubled grid and in a
    product, over several passes."""

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Conv3d(2, 2, 3, padding=1)
            self.other = nn.Conv3d(2, 2, 3, padding=1)
            self.frozen = nn.Conv3d(2, 2, 3, padding=1).requires_grad_(False)

        def forward(self, x):
            h = self.first(x)
            up = F.interpolate(F.silu(h), scale_factor=2, mode="nearest")
            h = h + F.avg_pool3d(self.first(up), 2) * self.first.weight.square().mean()
            return self.other(self.frozen(F.silu(h)))

    monkeypatch.setattr(_networks, "_WORTH_SUMMING", 0)
    torch.manual_seed(0)
    net = Shared().to(device)
    x = torch.randn(16, 8, 8, dtype=torch.complex64, device=device)
    calls = []
    ours = _networks._summed
    counted = lambda *a: calls.append(1) or ours(*a)  # noqa: E731
    monkeypatch.setattr(_networks, "_summed", counted)

    def run():
        D = mr.Denoiser(net, 8, scale=None, batch=1, device=device, dtype=dtype, randshift=False, graphs=False)  # fmt: skip # noqa: E501
        given = x.clone().requires_grad_()
        calls.clear()
        y = D(given)
        params = [p for p in net.parameters() if p.requires_grad]
        g = torch.autograd.grad(y.abs().square().sum(), (given, *params))
        return y, g, len(calls)

    y, g, few = run()
    with monkeypatch.context() as m:
        m.setattr(_networks._Ready, "of", staticmethod(lambda weight: None))
        want, grads, many = run()
    assert few == 3 and many == (4 if dtype == torch.float32 else 6)
    off = 1e-5 if dtype == torch.float32 else 3e-2
    assert rel(y, want) < off
    assert all(rel(a, b) < off for a, b in zip(g, grads, strict=True))


def test_network_raw_operands_follow_the_launch_stream(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from mrlang import _wcrr

    here = torch.device("cuda:1")
    stream = SimpleNamespace(device=here, cuda_stream=17)
    seen = []

    def owner(name):
        return SimpleNamespace(
            device=here,
            record_stream=lambda s: seen.append((name, s)),
            data_ptr=lambda: 1,
        )

    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)

    def launch(*args):
        assert args[-1] == 17
        assert seen == [(name, stream) for name in ("in", "out", "bank", "params")]
        return b"partial launch"

    module = SimpleNamespace(mrlang_cuda_filter3=launch)
    monkeypatch.setattr(_wcrr, "network_library", lambda _: module)
    filters = object.__new__(_wcrr._Filters)
    filters.device, filters.widths, filters.plane = here, (2, 4), (5, 7)
    weights = _wcrr._Placed(
        owner("bank"), torch.zeros(4, 27, dtype=torch.int32), (0, 0, 1)
    )
    with pytest.raises(RuntimeError, match="partial launch"):
        filters._kernel(
            0, weights, owner("in"), owner("out"), 3, settings=owner("params")
        )
    with (
        pytest.raises(ValueError, match="launch device"),
        _networks._stream(here, torch.empty(1)),
    ):
        pytest.fail("cross-device operand submitted")


@CUDA
def test_fused_norm_borrow_survives_allocator_reuse():
    lib = network_library("cuda")
    assert lib is not None
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    shape = (2, 8, 19, 23)
    x = torch.linspace(-1, 1, math.prod(shape)).reshape(shape)
    expected = torch.nn.functional.silu(torch.nn.functional.group_norm(x, 4))
    with torch.cuda.stream(producer):
        given = x.cuda()
    with torch.cuda.stream(consumer):
        consumer.wait_stream(producer)
        torch.cuda._sleep(10000000)
        result = _networks.group_norm_silu(given, 4)
    del given
    with torch.cuda.stream(producer):
        scratch = [torch.full(shape, 7.0, device="cuda") for _ in range(8)]
    consumer.synchronize()
    torch.testing.assert_close(result.cpu(), expected, atol=2e-5, rtol=2e-5)
    del scratch


@pytest.mark.parametrize("default", [torch.float16, torch.float64])
def test_network_native_storage_is_independent_of_default(default):
    gen = torch.Generator().manual_seed(151173)
    x = torch.randn(3, 8, 7, 5, generator=gen, requires_grad=True)
    scale = torch.randn(8, generator=gen, requires_grad=True)
    shift = torch.randn(8, generator=gen, requires_grad=True)
    want = F.silu(
        F.group_norm(x, 4) * (1 + scale[:, None, None]) + shift[:, None, None]
    )
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default)
        got = _networks.group_norm_silu(x, 4, scale=scale, shift=shift)
        delta = torch.autograd.grad(got.sum(), (x, scale, shift))
    finally:
        torch.set_default_dtype(old)
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        delta, torch.autograd.grad(want.sum(), (x, scale, shift)), atol=3e-5, rtol=3e-5
    )


def test_native_norm_refuses_short_affine_buffers():
    x = torch.zeros(2, 8, 5, 7)
    for field in ("weight", "bias", "offset"):
        with pytest.raises(ValueError, match="affine channels"):
            _networks.group_norm_silu(x, 4, **{field: torch.ones(7)})


def test_potential_does_not_read_half_filters_as_floats():
    from mrlang import _wcrr

    net = _wcrr.WCRR()
    assert net._compiled(net.beta)
    net.filters[-1].half()
    assert not net._compiled(net.beta)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_network_reductions_in_one_graph(device, dtype):
    """Shifted windows, affine terms, channels-last views and their gradients."""
    if (
        dtype == torch.bfloat16
        and device == "cuda"
        and not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("needs BF16")

    def block(x, w, b, scale, shift, offset, k, v, bias):
        h = mr.nets.group_norm_silu(x, 4, w, b, scale, shift, offset)
        q = h.movedim(1, -1).unflatten(-1, (2, 8)).movedim(-2, 1)
        return mr.nets.neighborhood_attention3d(q, k, v, 3, bias)

    gen = torch.Generator().manual_seed(151)

    def arg(*shape, kind=torch.float32):
        return torch.randn(*shape, generator=gen).to(device, kind).requires_grad_()

    x = arg(2, 3, 5, 4, 16, kind=dtype).movedim(-1, 1)
    args = (
        x,
        arg(16),
        arg(16),
        arg(2, 16),
        arg(1, 16),
        arg(16),
        arg(2, 2, 3, 5, 4, 8, kind=dtype),
        arg(2, 2, 3, 5, 4, 8, kind=dtype),
        arg(2, 27),
    )
    backend = os.getenv("MRLANG_TEST_GRAPH_BACKEND", "aot_eager")
    graph = torch.compile(block, fullgraph=True, backend=backend)
    got = graph(*args)
    assert got.dtype == dtype
    refs = tuple(a.detach().float().requires_grad_() for a in args)
    h, w, b, scale, shift, offset, k, v, bias = refs
    h = F.group_norm(h + offset[:, None, None, None], 4, w, b)
    h = F.silu(h * (1 + scale[..., None, None, None]) + shift[..., None, None, None])
    q = h.movedim(1, -1).reshape(2, 3, 5, 4, 2, 8).movedim(-2, 1)

    # Independent sliding windows via unfold, with clamped centre indices.
    def patches(t):
        for axis in (2, 3, 4):
            t = t.unfold(axis, 3, 1)
            t = t.index_select(
                axis,
                (torch.arange(t.size(axis) + 2, device=device) - 1).clamp(
                    0, t.size(axis) - 1
                ),
            )
        return t.flatten(-3)

    logits = (q.unsqueeze(-1) * patches(k)).sum(-2) / math.sqrt(8)
    probs = (logits + bias[:, None, None, None, :]).softmax(-1)
    ref = (patches(v) * probs.unsqueeze(-2)).sum(-1)
    cot = arg(*ref.shape).detach()
    error = 0.03 if dtype == torch.bfloat16 else 1e-4
    assert rel(got.detach().float(), ref.detach()) < error
    for actual, expected in zip(
        torch.autograd.grad(got, args, cot.to(dtype)),
        torch.autograd.grad(ref, refs, cot),
        strict=True,
    ):
        assert rel(actual.float(), expected) < error
