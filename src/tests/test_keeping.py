"""What the training of an unrolled network keeps, and what it computes again."""

import contextlib

import mrlang as mr
import pytest
import torch
from mrlang import _denoiser, _keeping, _networks, _reading, _stream, _tape
from test_algebra import DEVICES, cplx, rel
from torch import nn

N = 12


class Net(nn.Module):
    """Norms with an activation behind them, one that changes an array in place, and a
    residual; ``calls`` counts the passes."""

    def __init__(self, drop=0.0):
        super().__init__()
        self.enter, self.leave = nn.Conv3d(2, 8, 3, padding=1), nn.Conv3d(8, 2, 1)
        self.one, self.two = nn.GroupNorm(2, 8), nn.GroupNorm(4, 8)
        self.inside, self.also = (nn.Conv3d(8, 8, 3, padding=1) for _ in range(2))
        self.drop = nn.Dropout(drop) if drop else nn.Identity()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        x = self.enter(x)
        x = x + self.inside(nn.functional.silu(self.one(x)))
        y = self.two(x).relu_()
        return self.leave(self.drop(self.also(y)) + y)


@pytest.fixture(autouse=True)
def _exact_convolutions(monkeypatch):
    """cuDNN rounds float32 convolutions to TF32 (three digits) by default; and what
    waits for a gradient is in half precision (``test_halves.py``)."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setenv("MRLANG_HALVES", "0")


def encoding(device):
    maps = cplx(3, N, N, N, seed=1)
    maps = (maps / maps.abs().square().sum(0).sqrt()).to(device)
    mask = (torch.rand(N, N, N, generator=torch.Generator().manual_seed(2)) < 0.5).to(device)  # fmt: skip # noqa: E501
    C = mr.Coils(maps, (N, N, N))
    return mr.Sampling(mask.float(), C.oshape) @ mr.FFT(C.oshape, axes=(-3, -2, -1)) @ C


def trained(block, device, patch=6, drop=0.0, scans=1, batch="auto", **how):
    """The loss's gradients, how often the network ran, and the denoiser."""
    torch.manual_seed(0)
    net = Net(drop).to(device)
    D = mr.Denoiser(net, patch, device=device, dtype=None, seed=3, batch=batch)
    A = encoding(device)
    model = mr.Unrolled(block(mr.priors.ImplicitPrior(D)), 3, **how)
    b = A.N(cplx(N, N, N, seed=4).to(device))
    b = b if scans == 1 else torch.stack([b * (1 + i) for i in range(scans)])
    b.requires_grad_()
    torch.manual_seed(5)
    model(A.N, b).abs().square().sum().backward()
    return [b.grad, *(p.grad for p in net.parameters())], net.calls, D


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block", [mr.ADMMBlock, mr.ISTBlock, mr.FISTABlock])
@pytest.mark.parametrize("patch", [6, 5, None])
def test_what_is_kept_changes_no_gradient(device, block, patch):
    want = trained(block, device, patch, checkpoint=True)[0]
    everything = trained(block, device, patch, memory="2G")
    ((cost, inside, _),) = everything[2]._keeps.values()
    assert cost > 0 and inside > 0
    seen = []
    for memory in (None, 40 * N**3 * 8 + 5 * cost + inside, "2G"):
        for batch in ("auto", 1):
            grads, ran, _ = trained(block, device, patch, batch=batch, memory=memory)
            for a, b in zip(grads, want, strict=True):
                assert rel(a, b) < 1e-5
        seen.append(ran)
    if device == "cpu":  # one patch a pass
        # ADMM's network after the last solve is not run; FISTA's first image is zero.
        places = (N // patch + (N % patch > 0)) ** 3 if patch else 1
        calls = (2 if block is mr.ADMMBlock else 3) * places
        assert seen[0] == (2 * calls if patch else calls)  # whole images are recorded
        # And once without values, to read what a patch keeps.
        assert seen[1] <= 2 * calls - min(calls, 5) + 1
        assert seen[2] == calls + 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("memory", [None, 40 * N**3 * 8 + 10**6, "2G"])
def test_a_gradient_of_several_patches_at_a_time(device, memory):
    found = []
    for batch in (1, 3, 16):
        torch.manual_seed(0)
        net = Net().to(device)
        D = mr.Denoiser(net, 6, device=device, dtype=None, seed=3, batch=batch)
        A = encoding(device)
        model = mr.Unrolled(mr.ADMMBlock(mr.priors.ImplicitPrior(D)), 3, memory=memory)
        b = torch.stack([A.N(cplx(N, N, N, seed=4 + i).to(device)) for i in range(2)])
        model(A.N, b).abs().square().sum().backward()
        found.append([p.grad for p in net.parameters()])
        if device == "cpu" and memory is None:
            # Two scans, two runs of the network, there and back; reading it is 2 more.
            assert net.calls <= 2 * 2 * 2 * -(-8 // batch) + 4
    for other in found[1:]:
        for a, b in zip(other, found[0], strict=True):
            assert rel(a, b) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("patch", [6, 5])
@pytest.mark.parametrize("block", [mr.ADMMBlock, mr.ISTBlock])
def test_a_gradient_is_written_over_the_one_nobody_needs(
    device, patch, block, monkeypatch
):
    pull, over = _denoiser._Job.pull, []

    def seen(job, g, *given):
        made = pull(job, g, *given)
        over.append(made[0] is g)
        return made

    monkeypatch.setattr(_denoiser._Job, "pull", seen)
    found = trained(block, device, patch)[0]
    if _tape._ALONE is not None:
        # ISTA ends with the network, whose gradient there is the user's, and starts
        # from zeros, which need none.
        want = {mr.ADMMBlock: [True] * 2, mr.ISTBlock: [False, False, True, False]}[
            block
        ]
        assert over == (want if patch == 6 else [False] * len(want))
    monkeypatch.setattr(_tape, "alone", lambda t: False)
    for a, b in zip(found, trained(block, device, patch)[0], strict=True):
        assert rel(a, b) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_calls_of_one_network_share_a_sum(device, monkeypatch):
    """One backward pass has one set of gradients, whoever calls the network, and two
    graphs that are there at once have one each."""
    pull, shared = _denoiser._Job.pull, []

    def seen(job, g, flat, sigma, weights, needs, totals=None, spent=False):
        shared.append(totals is not None)
        return pull(job, g, flat, sigma, weights, needs, totals, spent)

    monkeypatch.setattr(_denoiser._Job, "pull", seen)
    torch.manual_seed(0)
    net = Net().to(device)
    D = mr.Denoiser(net, 6, device=device, dtype=None, randshift=False)
    x = cplx(N, N, N, seed=4).to(device)

    def loss(k):
        return D(D(k * x)).abs().square().sum()

    def grads(*losses):
        net.zero_grad()
        for one in losses:
            one.backward()
        return [p.grad.clone() for p in net.parameters()]

    want = [a + b for a, b in zip(grads(loss(1)), grads(loss(2)), strict=True)]
    assert shared == [False, True] * 2
    one, two = loss(1), loss(2)
    for a, b in zip(grads(one, two), want, strict=True):
        assert rel(a, b) < 1e-5
    assert shared == [False, True] * 4
    for a, b in zip(grads(loss(1) + loss(2)), want, strict=True):
        assert rel(a, b) < 1e-5
    assert shared[8:] == [False, True, True, True]
    made = D(x)
    assert _denoiser._LAST[net]() is not None
    del made  # a graph that is not used is gone at once
    assert _denoiser._LAST[net]() is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("patch", [6, 5, None])
def test_images_wait_as_the_network_takes_them(device, patch, batch, monkeypatch):
    """In half precision: the same numbers as without.  Timing must not choose how many
    patches go in a pass: that alone moves a gradient in bfloat16 by 1e-3."""
    if patch is None:
        patch = 12
    monkeypatch.setenv("MRLANG_HALVES", "1")
    monkeypatch.setattr(_stream, "aside", lambda t, size=None: t.cpu().clone())
    rough, made = _denoiser._Job._rough, []

    def seen(job, flat):
        made.append(rough(job, flat))
        return made[-1]

    monkeypatch.setattr(_denoiser._Job, "_rough", seen)
    found = []
    for on in (False, True):
        monkeypatch.setattr(_denoiser, "_leaves", lambda t, on=on: on)
        torch.manual_seed(0)
        net = Net().to(device)
        D = mr.Denoiser(net, patch, device=device, dtype=torch.bfloat16, batch=batch, channels_last=False, seed=3, scale=None)  # fmt: skip # noqa: E501
        x = cplx(2, N, N, N, seed=4).to(device)
        x[0, :6] = 0  # patches that are not run
        x.requires_grad_()
        D(x).abs().square().sum().backward()
        found.append([x.grad, *(p.grad for p in net.parameters())])
        assert (made[-1] is not None) is on
    assert made[-1].dtype == torch.bfloat16 and made[-1].shape == (*x.shape, 2)
    for a, b in zip(*found, strict=True):
        assert rel(a, b) < (1e-5 if device == "cpu" else 1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("block", [mr.ADMMBlock, mr.FISTABlock])
def test_images_wait_for_their_gradient_in_host_memory(block, monkeypatch):
    want = trained(block, "cuda")[0]
    monkeypatch.setattr(_stream, "_LARGE", 0)
    for a, b in zip(trained(block, "cuda")[0], want, strict=True):
        assert rel(a, b) < 1e-5


def test_too_many_patches_at_a_time_are_taken_one_by_one(monkeypatch):
    whole = _denoiser._Job._record

    def record(self, net, units, *given):
        if len(units) > 1:
            raise torch.OutOfMemoryError("full")
        return whole(self, net, units, *given)

    found = []
    for full in (False, True):
        if full:
            monkeypatch.setattr(_denoiser._Job, "_record", record)
        torch.manual_seed(0)
        D = mr.Denoiser(Net(), 6, device="cpu", dtype=None, seed=3, batch=3)
        x = cplx(N, N, N, seed=4).requires_grad_()
        D(x).abs().square().sum().backward()
        found.append([x.grad, *(p.grad for p in D.net.parameters())])
    for a, b in zip(*found, strict=True):
        assert rel(a, b) < 1e-5


def test_random_numbers_are_the_same_the_second_time():
    want = trained(mr.ADMMBlock, "cpu", drop=0.3, checkpoint=True)[0]
    assert all(torch.isfinite(g).all() for g in want)
    for memory in (None, "2G"):
        got = trained(mr.ADMMBlock, "cpu", drop=0.3, memory=memory)[0]
        again = trained(mr.ADMMBlock, "cpu", drop=0.3, memory=memory)[0]
        assert all(torch.equal(a, b) for a, b in zip(got, again, strict=True))


def test_the_scans_of_a_batch_share_the_memory():
    plan = _keeping.Keeping(calls=2 * 4, memory=100 * 1000)
    # 100 patches of 1000 bytes, less half of one and 1.5 %; the last ones stay.
    kept = []
    for plan.done in range(1, 9):
        kept.append(plan.grant(60, 1000, 500, image=0, weights=0))
    assert kept == [0] * 6 + [38, 60]
    one = trained(mr.ADMMBlock, "cpu", scans=3, memory="2G")
    want = trained(mr.ADMMBlock, "cpu", scans=3, checkpoint=True)
    for a, b in zip(one[0], want[0], strict=True):
        assert rel(a, b) < 1e-5


class Peeks(Net):
    """Looks at a value, which cannot be followed without running it."""

    def forward(self, x):
        return super().forward(x) if float(x.abs().max()) >= 0 else x


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
@pytest.mark.parametrize("make", [Net, lambda: mr.nets.UNet(2, widths=(8, 16))])
def test_what_a_patch_keeps_is_read_without_running_it(dtype, make, monkeypatch):
    A, found = encoding("cpu"), []
    b = A.N(cplx(N, N, N, seed=4))
    net = make()
    for reads in (True, False):
        if not reads:  # as for a network that cannot be read
            monkeypatch.setattr(_reading, "read", lambda *given: None)
        D = mr.Denoiser(net, 8, device="cpu", dtype=dtype)
        model = mr.Unrolled(mr.ADMMBlock(mr.priors.ImplicitPrior(D)), 2, memory="1G")
        model(A.N, b).abs().square().sum().backward()
        found += D._keeps.values()
    (read, inside, _), (measured, *_) = found
    # The norms' weights, a few numbers, are not told apart there.
    assert measured <= read < 1.01 * measured
    assert inside > 0


def test_a_network_that_looks_at_values_is_measured():
    net = Peeks()
    x = torch.randn(1, 2, 8, 8, 8, requires_grad=True)
    assert _reading.read(net, (x,), list(net.parameters())) is None
    D = mr.Denoiser(net, 6, device="cpu", dtype=None)
    model = mr.Unrolled(mr.ADMMBlock(mr.priors.ImplicitPrior(D)), 2, memory="1G")
    A = encoding("cpu")
    model(A.N, A.N(cplx(N, N, N, seed=4))).abs().square().sum().backward()
    ((cost, inside, _),) = D._keeps.values()
    assert cost > 0 and inside > 0


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_a_network_is_recorded_with_fewer_arrays(dtype):
    def grads(lean):
        torch.manual_seed(0)
        net = mr.nets.UNet(2, widths=(8, 16))
        D = mr.Denoiser(net, None, device="cpu", dtype=dtype, randshift=False)
        x, sizes = cplx(8, 8, 8, seed=1), []
        pack = lambda t: sizes.append(t.numel() * t.element_size()) or t  # noqa: E731
        if lean:
            with _networks.lean() as kept:
                y = D(x)
            size = kept.kept(net.parameters())
        else:
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                y = D(x)
            size = sum(sizes)
        return size, torch.autograd.grad(y.abs().square().sum(), list(net.parameters()))

    (more, want), (less, got) = grads(False), grads(True)
    assert less < 0.7 * more
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


class Watched(torch.utils._python_dispatch.TorchDispatchMode):
    """The most bytes that new arrays held together."""

    def __init__(self):
        super().__init__()
        self.held, self.most, self.seen = 0, 0, {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.device.type != "meta":
                self.seen[t.untyped_storage()._cdata] = t.untyped_storage()._weak_ref()
        alive = {
            k: torch.UntypedStorage._new_with_weak_ptr(ref)
            for k, ref in self.seen.items()
        }
        self.most = max(self.most, sum(s.nbytes() for s in alive.values() if s))
        self.seen = {k: self.seen[k] for k, s in alive.items() if s is not None}
        return out


class Smaller(nn.Module):
    def forward(self, x):
        return 0.9 * x


def steps(block, watched=None, hook=None, **how):
    """An unrolled network whose steps are all there is, and its gradient."""
    D = mr.Denoiser(Smaller(), None, spatial=3, device="cpu", dtype=None, **how)
    if hook is not None:
        D.register_forward_hook(hook)
    model = mr.Unrolled(block(mr.priors.ImplicitPrior(D)), 6)
    A, b = encoding("cpu"), cplx(N, N, N, seed=4)
    A.N(b)
    b.requires_grad_()
    x0 = cplx(N, N, N, seed=6)
    before = x0.clone()
    with watched or contextlib.nullcontext():
        x = model(A.N, b, x0)
        loss = x.abs().square().sum()
        (once,) = torch.autograd.grad(loss, b, retain_graph=True)
        (twice,) = torch.autograd.grad(loss, b)
    assert torch.equal(x0, before) and torch.equal(once, twice)
    return x.detach(), once


def two(prior):
    """A step with a dual for the network and one for the wavelets."""
    waves = mr.priors.Wavelet((0, 1, 2), 1e-3, randshift=False)
    return mr.PRIDUBlock([mr.priors.L1(1e-3), prior, waves])


def fields(prior):
    """The network between two priors that have a field of their own."""
    tgv = mr.priors.TotalGeneralizedVariation
    return mr.PRIDUBlock([tgv(3, 0.02), prior, tgv(3, 0.01)])


BLOCKS = [mr.ADMMBlock, mr.ISTBlock, mr.FISTABlock, mr.PRIDUBlock, two, fields]


@pytest.mark.parametrize("block", BLOCKS)
def test_a_step_takes_the_arrays_of_the_last_one(block, monkeypatch):
    less, more = Watched(), Watched()
    got = steps(block, less)
    monkeypatch.setattr(_tape, "_ALONE", None)
    want = steps(block, more)
    for a, b in zip(got, want, strict=True):
        assert rel(a, b) < 1e-5
    images = (more.most - less.most) / (8 * N**3)
    assert images > {mr.ADMMBlock: 1.5, two: 0.4}.get(block, -0.1)


@pytest.mark.parametrize("block", BLOCKS)
def test_what_a_step_keeps_for_the_gradient_may_wait_elsewhere(block, monkeypatch):
    def learned(prior):  # its settings, whose gradient needs arrays of every step
        made = block(prior)
        for p in made.parameters():
            p.requires_grad_(p.is_floating_point())
        return made

    want, moved = steps(learned), []

    def aside(t, size=None):
        moved.append(t.clone())
        return moved[-1]

    monkeypatch.setattr(_stream, "aside", aside)
    for a, b in zip(steps(learned), want, strict=True):
        assert rel(a, b) < 1e-5
    assert moved and all(torch.isfinite(t.abs()).all() for t in moved)


def test_what_one_recorded_step_keeps_stays_where_there_is_room(monkeypatch):
    """For a fixed point's gradient, which reads it in every turn: a copy in host
    memory and back would only take time.  What many steps keep leaves the card."""

    class OnCard:  # as much of a tensor as ``aside`` asks for before it copies
        is_cuda, device = True, torch.device("cuda")
        shape, dtype = (_stream._LARGE,), torch.uint8
        numel, element_size = (lambda s: s.shape[0]), (lambda s: 1)

    class Copied(Exception):
        pass

    def pinned(*_, **how):
        assert how["pin_memory"]
        raise Copied

    def leaves(room):
        monkeypatch.setattr(_stream, "_roomy", lambda t, device: room)
        try:
            with monkeypatch.context() as m:
                m.setattr(torch, "empty", pinned)
                assert _stream.aside(OnCard()) is None
        except Copied:
            return True
        return False

    seen = []
    real = _stream.aside
    monkeypatch.setattr(
        _stream, "aside", lambda *a: seen.append(_stream._ONE_STEP.get()) or real(*a)
    )
    A, b = encoding("cpu"), cplx(N, N, N, seed=4).requires_grad_()
    mr.pridu(A.N, b, mr.priors.TotalVariation((0, 1, 2), 0.01), iters=4)
    assert seen and all(seen)
    seen.clear()
    unrolled("pridu", "cpu")
    assert seen and not any(seen)

    monkeypatch.setattr(_stream, "aside", real)
    assert leaves(True) and leaves(False)
    with _stream.one_step():
        assert not leaves(True) and leaves(False)


def unrolled(name, device):
    """Eight steps with nothing in between, the image and its gradients."""
    P = mr.priors
    block = {
        "ist": lambda: mr.ISTBlock(P.L1(0.01), eigen=True),
        "fista": lambda: mr.FISTABlock(P.L1(0.01), eigen=True),
        "admm": lambda: mr.ADMMBlock(P.TotalVariation((0, 1, 2), 0.01)),
        "tgv": lambda: mr.ADMMBlock(P.TotalGeneralizedVariation((0, 1, 2), 0.01)),
        "pridu": lambda: mr.PRIDUBlock([P.TotalVariation((0, 1, 2), 0.01), P.L1(0.01)]),
    }[name]()
    A, b = encoding(device), cplx(N, N, N, seed=4).to(device).requires_grad_()
    settings = [p.requires_grad_() for p in block.parameters()]
    x = mr.Unrolled(block, 8)(A.N, b)
    x.abs().square().sum().backward()
    return x.detach(), b.grad, *(p.grad for p in settings if p.grad is not None)


STEPS = ["ist", "fista", "admm", "tgv", "pridu"]


@pytest.mark.parametrize("name", STEPS)
def test_what_waits_elsewhere_comes_back_early(name, monkeypatch):
    want, taken = unrolled(name, "cpu"), []

    class Early:
        def __init__(self, held, device):
            self.t = held.clone()

        def take(self):
            taken.append(self)
            return self.t

    monkeypatch.setattr(_stream, "_LARGE", 0)
    monkeypatch.setattr(_stream, "aside", lambda t, size=None: t.clone())
    monkeypatch.setattr(_stream.Early, "start", Early)
    for a, b in zip(unrolled(name, "cpu"), want, strict=True):
        assert rel(a, b) < 1e-5
    assert len(taken) >= 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")
@pytest.mark.parametrize("roomy", [1, 1 << 40])
@pytest.mark.parametrize("name", STEPS)
def test_copies_beside_the_computing_do_not_meet_it(name, roomy, monkeypatch):
    """Nothing is written over an image before it has left, nor read before it is
    back: with room for that on the card, and with none."""
    want = unrolled(name, "cuda")
    monkeypatch.setattr(_stream, "_LARGE", 0)
    monkeypatch.setattr(_stream, "_ROOMY", roomy)
    for _ in range(3):
        for a, b in zip(unrolled(name, "cuda"), want, strict=True):
            assert rel(a, b) < 1e-5


@pytest.mark.parametrize("block", BLOCKS)
def test_an_array_that_somebody_may_have_is_left_alone(block):
    kept = []

    def hook(module, given, out):
        kept.append((out, out.detach().clone()))

    steps(block, hook=hook)
    assert kept and all(torch.equal(a.detach(), b) for a, b in kept)


@pytest.mark.parametrize("device", DEVICES)
def test_arrays_that_a_solve_does_not_need_wait_on_the_host(device, monkeypatch):
    want = trained(mr.ADMMBlock, device)[0]
    asked = []

    def apart(like, vectors, where, parts):
        asked.append(len(parts))
        return len(parts)

    monkeypatch.setattr(_stream, "apart", apart)
    for a, b in zip(trained(mr.ADMMBlock, device)[0], want, strict=True):
        assert rel(a, b) < 1e-5
    assert asked and max(asked) >= 2


class _Heavy(nn.Module):
    """Far more in its weights than in its results, and one of them used twice."""

    def __init__(self):
        super().__init__()
        self.wide = nn.Conv1d(2, 2048, 1)
        self.deep = nn.ModuleList(nn.Conv1d(2048, 2048, 1, groups=4) for _ in range(8))
        self.back = nn.Conv1d(2048, 2, 1)

    def forward(self, x):
        y = self.wide(x)
        for conv in (*self.deep, self.deep[0]):
            y = conv(y.tanh())
        return x + 0.01 * self.back(y)


def test_the_weights_gradients_are_held_once():
    """Not again for every pass, nor for every iteration; and they are the same."""
    torch.manual_seed(0)
    net = _Heavy()
    size = sum(4 * p.numel() for p in net.parameters())
    x = torch.randn(16, dtype=torch.cfloat)

    def run(**how):
        D = mr.Denoiser(
            net, 8, spatial=1, scale=None, randshift=False, dtype=None, **how
        )
        with _keeping.Keeping(3, 0).active():
            y = D(D(D(x)))
        return y.abs().square().sum()

    seen = []
    hook = net.back.weight.register_hook(lambda g: seen.append(1))
    wanted = torch.autograd.grad(run(recompute=False), [*net.parameters()])
    loss = run()
    seen.clear()
    with _reading._Alive({}) as alive:
        loss.backward(retain_graph=True)
    assert alive.peak < 2.5 * size  # the weights, a sum, and a few of its terms
    for p, g in zip(net.parameters(), wanted, strict=True):
        assert torch.allclose(p.grad, g, rtol=1e-4, atol=1e-6)
    hook.remove()
    # Again, and for some of the weights alone.
    again = torch.autograd.grad(loss, [net.deep[1].weight, net.back.bias])
    assert torch.allclose(again[0], wanted[4], rtol=1e-4, atol=1e-6)
    assert torch.allclose(again[1], wanted[-1], rtol=1e-4, atol=1e-6)


def test_a_pass_too_large_does_not_add_twice(monkeypatch):
    """Memory runs out in the middle of the gradient of three patches: they come again
    one by one, and the weights that had theirs already do not get it again."""
    net, x = Net(), cplx(N, N, N, seed=4)
    whole, full = _denoiser._Job._back, []

    def back(self, net_, units, *given):
        if len(units) == 1 or full:
            return whole(self, net_, units, *given)

        def stop(g):
            full.append(len(units))
            raise torch.OutOfMemoryError("full")

        hook = net.inside.weight.register_hook(stop)
        try:
            return whole(self, net_, units, *given)
        finally:
            hook.remove()

    found = []
    for run in (whole, back):
        monkeypatch.setattr(_denoiser._Job, "_back", run)
        D = mr.Denoiser(net, 6, device="cpu", dtype=None, seed=3, batch=3)
        some = D(x).abs().square().sum()
        found.append(torch.autograd.grad(some, [*net.parameters()]))
    assert full == [3]
    for a, b in zip(*found, strict=True):
        assert rel(a, b) < 1e-5


@pytest.mark.parametrize("memory", [0, 100000, 100000000])
@pytest.mark.parametrize("calls", [1, 3, 7])
def test_unexpected_network_calls_do_not_keep_more_patches(memory, calls):
    plan = _keeping.Keeping(calls, memory)
    plan.done = calls + 1
    assert plan.grant(60, 1000, 500, image=40, weights=120) == 0
    plan.done += 1
    assert plan.grant(60, 1000, 500, image=40, weights=120) == 0
