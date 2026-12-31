"""The splits of total variation in half precision (runtime/common/halves.h): less
memory for ADMM, and the same image to a ten thousandth."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _native, _solvers, _splits, _stream, _tape
from test_generalized_variation import problem
from test_one_array import cards  # noqa: F401

P = mr.priors
AXES = (0, 1, 2)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
LITTLE = 4e-4  # these images are noise, and the weights remove most of it
PRIORS = {
    "tv": lambda w: P.TotalVariation(AXES, 0.1 * w),
    "a direction alone": lambda w: P.TotalVariation(AXES, 0.1 * w, isotropic=False),
    "tgv": lambda w: P.TotalGeneralizedVariation(AXES, 0.1 * w),
    "tv and l1": lambda w: [P.TotalVariation(AXES, 0.1 * w), P.L1(0.05 * w)],
}


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.fixture(autouse=True)
def enable_half_storage(monkeypatch):
    """These controls compare the opt-in codec against full precision."""
    monkeypatch.setenv("MRLANG_HALVES", "1")


@pytest.fixture
def solve(monkeypatch):
    """The image, and how many images the loop holds."""
    monkeypatch.setenv("MRLANG_PLACES", "0")
    held, own = [], _native._launch

    def launch(name, pool, *rest):
        if name == "layer":
            arrays = {t.untyped_storage().data_ptr(): t for t in pool.buffers}
            held.append(sum(t.untyped_storage().nbytes() for t in arrays.values()))
        return own(name, pool, *rest)

    monkeypatch.setattr(_native, "_launch", launch)

    def run(name, halves, scale=1.0, **how):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        normal, b = problem((18, 12, 14))
        given = {"iters": 60, "cg_drop": 0} | how
        with torch.no_grad():
            x = mr.admm(normal, scale * b, PRIORS[name](scale), **given)
        return x, held[-1] / (8 * b.numel())

    return run


@pytest.mark.parametrize("name", list(PRIORS))
def test_halves_change_little_and_save_memory(name, solve):
    want, more = solve(name, False)
    got, less = solve(name, True)
    assert 0 < rel(got, want) < LITTLE
    assert more - less == pytest.approx(4.5 if name == "tgv" else 1.5, abs=0.01)


def test_no_halves_where_digits_are_asked_for(solve):
    many = solve("tv", True, iters=_native.ROUGH + 1)
    assert torch.equal(many[0], solve("tv", False, iters=_native.ROUGH + 1)[0])


@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test_halves_know_no_unit(scale, solve):
    want = solve("tgv", False, scale)[0]
    assert rel(solve("tgv", True, scale)[0], want) < LITTLE


@pytest.mark.parametrize(
    "how", [{"rho": [0.5, 0.3, 0.2]}, {"hogwild": True, "iters": 30}, {"x0": 0.7}]
)
def test_halves_with_other_settings(how, solve):
    if "x0" in how:
        how = {"x0": how["x0"] * problem((18, 12, 14))[1]}
    want = solve("tgv", False, **how)[0]
    assert rel(solve("tgv", True, **how)[0], want) < LITTLE


def test_halves_where_nothing_is_differentiated(solve):
    """Gradients enabled, but nobody can ask for one: the same as without."""
    normal, b = problem((18, 12, 14))
    want, held = solve("tv", True)
    x = mr.admm(normal, b, PRIORS["tv"](1.0), iters=60, cg_drop=0)
    assert torch.equal(x, want)
    prior = P.TotalVariation(AXES, torch.tensor(0.1, requires_grad=True))
    y = mr.admm(normal, b, prior, iters=60, cg_drop=0)
    assert y.requires_grad and 0 < rel(y.detach(), want) < LITTLE


def test_halves_on_a_card(cards, monkeypatch, solve):  # noqa: F811
    """The card's code, built for the CPU."""
    if cards is None:
        pytest.skip("no g++ or no C++ sources")
    shape = (5, 4, 6)
    b, d = problem(shape)[1], torch.rand(shape) + 0.2

    def run(halves):
        monkeypatch.setenv("MRLANG_HALVES", str(halves))
        with torch.no_grad():
            return mr.admm(lambda v: d * v, b, PRIORS["tgv"](1.0), iters=5, cg_iters=3)

    want = run(1)
    monkeypatch.setattr(_native, "solver_library", lambda _, wide=False: cards[wide])
    assert rel(run(1), want) < LITTLE
    assert 0 < rel(run(1), run(0)) < LITTLE


BLOCKS = {
    "ista": lambda: mr.ISTBlock(P.L1(0.1), step=0.3),
    "tv": lambda: mr.ADMMBlock(P.TotalVariation(AXES, 0.1), cg_iters=4),
    "tgv": lambda: mr.ADMMBlock(P.TotalGeneralizedVariation(AXES, 0.1), cg_iters=4),
    "tv by pridu": lambda: mr.PRIDUBlock(
        P.TotalVariation(AXES, 0.1), eigen=False, step=0.1
    ),
}


def gradients(name, monkeypatch, halves, learns, device):
    """Those of six steps, and the images that are kept for them."""
    monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
    monkeypatch.setattr(_tape, "_HALVED", 0)
    monkeypatch.setattr(_stream, "_LARGE", 0)
    maps = [problem((12, 9, 10))[1].to(device).roll(k, 0) for k in range(4)]
    A = mr.Sense(torch.stack(maps[1:]) / maps[0].abs().max())
    normal, b = A.N, A.N(maps[0])
    net, kept = mr.Unrolled(BLOCKS[name]().to(device), 6), {}
    for v in net.parameters():
        v.requires_grad_(learns)
    b.requires_grad_()

    def pack(t):
        kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = net(normal, b).abs().square().sum()
    given = [b, *(v for v in net.parameters() if v.requires_grad)]
    twice = [torch.autograd.grad(loss, given, retain_graph=k == 0) for k in range(2)]
    assert all(map(torch.equal, *twice))
    scalars = [v.norm().cpu() for v in twice[0][1:]] or [torch.zeros(())]
    return twice[0][0], torch.stack(scalars), sum(kept.values())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("learns", [True, False])
@pytest.mark.parametrize("name", list(BLOCKS))
def test_a_step_keeps_halves_for_its_gradient(name, learns, device, monkeypatch):
    if name == "tv by pridu" and not learns:
        pytest.skip("it keeps what is held anyway")
    g, scalars, more = gradients(name, monkeypatch, False, learns, device)
    h, some, less = gradients(name, monkeypatch, True, learns, device)
    assert 0 < rel(h, g) < 3e-3
    assert not learns or rel(some, scalars) < 3e-3
    if device == "cuda":
        return  # they wait on the host, outside of PyTorch's books
    assert less < (0.85 if name == "tv by pridu" else 0.75) * more


@pytest.mark.parametrize("device", DEVICES)
def test_the_gradient_of_a_fixed_point_from_halves(device, monkeypatch):
    """Its last step is transposed for the state in C++, and then once more for the
    data."""

    def gradient(halves):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        maps = [problem((12, 9, 10))[1].to(device).roll(k, 0) for k in range(4)]
        A = mr.Sense(torch.stack(maps[1:]) / maps[0].abs().max())
        b = A.N(maps[0]).requires_grad_()
        x = mr.pridu(A.N, b, P.TotalVariation(AXES, 0.1), iters=30)
        x.abs().square().sum().backward()
        return b.grad

    monkeypatch.setattr(_tape, "_HALVED", 0)
    monkeypatch.setattr(_stream, "_LARGE", 0)
    assert 0 < rel(gradient(True), gradient(False)) < 1e-4


@pytest.mark.parametrize("name", ["tv", "tgv"])
@pytest.mark.parametrize("spent", [True, False])
def test_a_fixed_point_keeps_what_the_threshold_leaves(name, spent, monkeypatch):
    """Not what goes into it, which in halves may lie on the other side: of random
    solves two in a hundred had a gradient that was 1e-3 to 5e-2 off."""
    kept, halve = [], _native.halve

    def seen(t):
        kept.append(t.clone())
        return halve(t)

    monkeypatch.setattr(_native, "halve", seen)
    monkeypatch.setattr(_tape, "_HALVED", 0)
    if not spent:  # its arrays stay with somebody: the result gets one of its own
        monkeypatch.setattr(_tape, "alone", lambda t: False)
    normal, b = problem((12, 9, 10))

    def gradient(halves, weight):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        b.grad = None
        x = mr.pridu(normal, b.requires_grad_(), DUALS[name](weight), iters=60)
        x.abs().square().sum().backward()
        return b.grad

    for weight in (0.01, 0.03, 0.1, 0.3, 1.0):
        assert rel(gradient(True, weight), gradient(False, weight)) < 5e-4
    assert any((t == 0).any() for t in kept)


@pytest.mark.parametrize("name", ["tv", "tgv"])
def test_the_gradient_of_admm_solves_in_halves(name, monkeypatch):
    """The linear solve behind it wants the image alone, unless a weight learns."""
    seen, own = [], _solvers._run_admm

    def run(*args, **how):
        seen.append(how.get("image_only", False))
        return own(*args, **how)

    monkeypatch.setattr(_solvers, "_run_admm", run)
    monkeypatch.setattr(_tape, "_HALVED", 0)
    normal, b = problem((18, 12, 14))

    def gradient(halves, learns=False):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        g, w = b.clone().requires_grad_(), torch.tensor(1.0, requires_grad=learns)
        x = mr.admm(normal, g, PRIORS[name](w), iters=60, cg_drop=0)
        seen.clear()
        x.abs().square().sum().backward()
        return g.grad

    want = gradient(False)
    assert 0 < rel(gradient(True), want) < 3e-3 and seen == [True]
    assert rel(gradient(True, True), want) < 3e-3 and seen == [False]
    monkeypatch.setattr(_tape, "_HALVED", 1 << 20)  # not for images as small as this
    assert rel(gradient(True), want) < 1e-6 and seen == [False]


def test_a_card_makes_the_same_halves(cards, monkeypatch):  # noqa: F811
    if cards is None:
        pytest.skip("no g++ or no C++ sources")
    x = problem((5, 11, 14))[1]
    x[0, 0, :9] *= 1e6
    x[1:3] = 0
    half = _native.halve(x)
    back = _native.unhalve(half, x.shape)
    assert not back[x == 0].any()
    assert ((back - x).abs() <= 7e-4 * x.abs().max()).all()
    assert rel(back[3:], x[3:]) < 3e-4  # beside large ones too
    monkeypatch.setattr(_native, "solver_library", lambda _, wide=False: cards[wide])
    assert torch.equal(_native.halve(x), half)
    assert torch.equal(_native.unhalve(half, x.shape), back)


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e6])
@pytest.mark.parametrize("name", ["tv", "each", "tgv", "infimal", "infimal tgv"])
def test_unrolled_steps_hold_their_splits_in_halves(name, scale, monkeypatch):
    A, b = problem((9, 10, 12))
    b, axes, P = scale * b, (0, 1, 2), mr.priors
    kind = P.TotalGeneralizedVariation if "tgv" in name else P.TotalVariation
    how = {"isotropic": False} if name == "each" else {}
    prior = kind(axes, 0.02 * scale, **how)
    if "infimal" in name:
        other = kind(axes, 0.03 * scale, scales=(1.0, 0.2, 0.2))
        prior = P.InfimalConvolution(prior, other)
    net = mr.Unrolled(mr.ADMMBlock(prior, cg_iters=5, cg_tol=0.0), 12)
    made, repeat = [], _tape.Compiled.repeat

    def spy(self, *args, **more):
        made.append(sum(math.prod(c) for c in self.cells))
        return repeat(self, *args, **more)

    monkeypatch.setattr(_tape.Compiled, "repeat", spy)
    with torch.no_grad():
        got = net(A.N, b)
        monkeypatch.setenv("MRLANG_HALVES", "0")
        want = net(A.N, b)
    split = (9 if "tgv" in name else 3) * b.numel()
    assert made[1] - made[0] == split // 2 * (1 + ("infimal" in name))
    assert 0 < rel(got, want) < LITTLE


def test_long_loops_hold_no_halves(monkeypatch):
    A, b = problem((4, 6, 5))
    net = mr.Unrolled(mr.ADMMBlock(mr.priors.TotalVariation((0, 1, 2), 0.02)), 201)
    with torch.no_grad():
        got = net(A.N, b)
        monkeypatch.setenv("MRLANG_HALVES", "0")
        assert torch.equal(got, net(A.N, b))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixed", [True, False], ids=["fixed point", "unrolled"])
@pytest.mark.parametrize("name", ["ista", "tv", "tv by pridu", "tgv by pridu"])
def test_a_derivative_reads_halves_where_they_lie(name, fixed, device, monkeypatch):
    """What only the derivatives of shrinkages read is not unpacked.  The gradient
    stays the same, to the bit on a processor, and holds a half for the whole array."""
    monkeypatch.setattr(_tape, "_HALVED", 0)
    monkeypatch.setattr(_stream, "_LARGE", 0)
    blocks = BLOCKS | {
        "tgv by pridu": lambda: mr.PRIDUBlock(P.TotalGeneralizedVariation(AXES, 0.1))
    }
    # 1080 voxels: runs of 256 begin at another entry in every direction's part.
    x = problem((12, 9, 10))[1].to(device)
    N = mr.Sense(torch.stack([x.roll(k, 0) for k in range(1, 4)]) / x.abs().max()).N
    whole, unpacked = _native.unhalve, []
    monkeypatch.setattr(
        _native, "unhalve", lambda *a: unpacked.append(a[1]) or whole(*a)
    )

    def gradient():
        unpacked.clear()
        block, b = blocks[name]().to(device), N(x).requires_grad_()
        net = mr.FixedPoint(block, 8, 0.0) if fixed else mr.Unrolled(block, 4)
        out = net(N, b)
        out = (out if isinstance(out, torch.Tensor) else out[0]).abs().square().sum()
        return torch.autograd.grad(out, b)[0]

    got = gradient()
    # ADMM's step looks at the whole of its differences besides.
    assert name == "tv" or not any(len(shape) > 3 for shape in unpacked)
    open_ = _tape.Compiled._open

    def opened(self, inputs):
        for i, t in enumerate(inputs):
            if isinstance(t, _tape._Packed):
                inputs[i] = whole(*t)
        open_(self, inputs)

    monkeypatch.setattr(_tape.Compiled, "_open", opened)
    want = gradient()
    if got.is_cuda:  # rounds once where the other way rounds twice
        assert (got - want).norm() < 1e-6 * want.norm()
    else:
        assert torch.equal(got, want)


def test_thresholded_coefficients_stay_whole_longer(monkeypatch):
    """Rounding takes some of them over the threshold."""
    kept, own = [], _tape._lighter

    def lighter(*args):
        made = own(*args)
        kept.append(any(shape is not None for shape in made[1]))
        return made

    monkeypatch.setattr(_tape, "_lighter", lighter)
    monkeypatch.setattr(_tape, "_HALVED", 0)
    normal, b = problem((18, 12, 14))
    for prior, want in ((PRIORS["tv"](1), True), (P.Wavelet((0, 1), 0.1), False)):
        kept.clear()
        for block in (mr.PRIDUBlock([prior]), mr.ADMMBlock([prior], rho=0.3)):
            mr.Unrolled(block, 3)(normal, b.clone().requires_grad_())
        assert kept and any(kept) == want


@pytest.mark.parametrize("name", ["tv", "a direction alone", "tgv"])
def test_the_gradient_of_admm_keeps_its_point_in_halves(name, monkeypatch):
    """What the solve behind the gradient linearizes at: read where it lies."""
    kept, own = [], P.Tangent.__init__

    def init(self, *args, **how):
        own(self, *args, **how)
        kept.append(self.kept.dtype)

    monkeypatch.setattr(P.Tangent, "__init__", init)
    monkeypatch.setattr(_tape, "_HALVED", 0)
    normal, b = problem((18, 12, 14))

    def gradient(halves, learns=False):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        kept.clear()
        g, w = b.clone().requires_grad_(), torch.tensor(1.0, requires_grad=learns)
        x = mr.admm(normal, g, PRIORS[name](w), iters=60, cg_drop=0)
        x.abs().square().sum().backward()
        assert kept
        return g.grad, set(kept)

    want, seen = gradient(False)
    assert torch.float16 not in seen
    got, seen = gradient(True)
    assert 0 < rel(got, want) < 3e-3 and torch.float16 in seen
    got, seen = gradient(True, True)
    assert rel(got, want) < 3e-3 and torch.float16 not in seen


@pytest.mark.parametrize("name", ["tv", "a direction alone", "tgv"])
def test_the_duals_are_made_some_places_at_a_time(name, monkeypatch):
    """In the memory of the split, and they are those of the whole array."""
    normal, b = problem((18, 12, 14))
    seen, own = [], _splits._along
    monkeypatch.setattr(_splits, "_along", lambda *a: seen.append(own(*a)) or seen[-1])
    prior = PRIORS[name](1.0)

    def gradient():
        seen.clear()
        g = b.clone().requires_grad_()
        mr.admm(normal, g, prior, iters=30, cg_drop=0).abs().square().sum().backward()
        return g.grad

    monkeypatch.setenv("MRLANG_HALVES", "0")
    want = gradient()
    assert set(seen) == {None}
    monkeypatch.setattr(_tape, "_HALVED", 0)
    assert rel(gradient(), want) < 1e-6 and 1 in seen


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_what_is_below_the_threshold_becomes_zero(device, dtype, monkeypatch):
    """Exactly, in the way of a card too: ``t (1 / t)`` is not one for each ``t``."""
    monkeypatch.setattr(_native, "shrink", lambda *_: False)
    random = torch.Generator().manual_seed(1)
    x = torch.randn(2000, dtype=dtype, generator=random).to(device)
    for t in torch.rand(100, generator=random).tolist():
        z = _solvers.soft_threshold(x.clone(), t)
        assert torch.equal(z == 0, x.abs() <= t)


def test_the_gradient_of_admm_with_a_threshold_that_rounds(monkeypatch):
    """As on a card.  Nearly zero in place of zero read as above the threshold, and this
    gradient was wrong by nine tenths."""
    monkeypatch.setattr(_native, "shrink", lambda *_: False)
    monkeypatch.setattr(_tape, "_HALVED", 0)
    normal, b = problem((14, 16, 6))
    prior = P.TotalGeneralizedVariation((0,), 0.1)

    def gradient(halves):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        g = b.clone().requires_grad_()
        x = mr.admm(normal, g, prior, rho=0.1, iters=60, alpha=1.6, cg_iters=10)
        x.abs().square().sum().backward()
        return g.grad

    assert rel(gradient(True), gradient(False)) < 2e-3


DUALS = {
    "tv": lambda w: P.TotalVariation(AXES, w),
    "a direction alone": lambda w: P.TotalVariation(AXES, w, isotropic=False),
    "tgv": lambda w: P.TotalGeneralizedVariation(AXES, w),
    "no threshold": lambda w: P.TotalGeneralizedVariation(AXES, 0.0),
}


@pytest.mark.parametrize("card", [False, True], ids=["plain", "as on a card"])
@pytest.mark.parametrize("name", DUALS)
def test_the_transpose_of_a_primal_dual_solve_holds_its_duals_in_halves(
    name, card, monkeypatch
):
    """From turn to turn, and into the step after the loop, which reads them so."""
    if card:
        monkeypatch.setattr(_tape, "_on_card", lambda device: True)
    normal, b = problem((12, 9, 10))
    seen, last = [], _tape.last

    def noted(made, begin, total):
        seen.append([isinstance(v, _native.Rough) for v in total])
        made = last(made, begin, total)
        assert not any(isinstance(v, _native.Rough) for v in made)
        return made

    monkeypatch.setattr(_tape, "last", noted)

    def gradient(least):
        monkeypatch.setattr(_tape, "_HALVED", least)
        seen.clear()
        # The point of the derivatives is kept as it is: this is about the duals.
        monkeypatch.setattr(_tape, "_halved", lambda *_: 1 << 40)
        g = b.clone().requires_grad_()
        mr.pridu(normal, g, DUALS[name](0.05), iters=60).abs().square().sum().backward()
        return g.grad, any(seen[0])

    want, rough = gradient(1 << 40)
    assert not rough
    got, rough = gradient(0)
    assert rough and rel(got, want) < 1e-4
    assert torch.equal(got, want) == (name == "no threshold")  # its duals are zero


def test_more_turns_or_a_tolerance_take_whole_duals(monkeypatch):
    normal, b = problem((12, 9, 10))
    monkeypatch.setattr(_tape, "_HALVED", 0)
    seen, last = [], _tape.last
    monkeypatch.setattr(_tape, "last", lambda *a: seen.extend(a[2]) or last(*a))
    for how in ({"iters": _native.ROUGH + 1}, {"iters": 50, "tol": 1e-4}):
        g = b.clone().requires_grad_()
        mr.pridu(normal, g, DUALS["tv"](0.05), **how).abs().square().sum().backward()
    assert seen and not any(isinstance(v, _native.Rough) for v in seen)
