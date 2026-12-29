"""Low rank among similar patches (runtime/similar.h) against the same written plainly,
and in reconstructions."""

import ctypes
import itertools
import math

import card_on_host
import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _similar

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

GEN = torch.Generator()
DEVICES = ["cpu", "card on host"] + ["cuda"] * torch.cuda.is_available()


def noise(*shape, dtype=torch.complex64):
    return torch.randn(shape, dtype=dtype, generator=GEN)


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    lib = card_on_host.library("similar", tmp_path_factory.mktemp("similar"))
    lib.mrlang_cuda_similar.argtypes = [ctypes.c_void_p] * 4
    lib.mrlang_cuda_similar.restype = ctypes.c_int64
    lib.mrlang_cuda_similar_room.argtypes = [ctypes.c_void_p]
    lib.mrlang_cuda_similar_room.restype = ctypes.c_int64
    return lib


@pytest.fixture(params=DEVICES)
def device(request, monkeypatch):
    if request.param != "card on host":
        return request.param
    lib = request.getfixturevalue("card")
    on_card = _similar.Search._on_card
    monkeypatch.setattr(
        _similar.Search,
        "_launch",
        staticmethod(lambda _, device, p: on_card(lib, device, p, None)),
    )
    return "cpu"


@pytest.fixture(autouse=True)
def seed():
    GEN.manual_seed(5)


def image(contrasts, space):
    """Smooth contrasts with an edge, and noise."""
    at = torch.meshgrid(*(torch.linspace(0, 1, n) for n in space), indexing="ij")
    edge = (at[-1] + 0.5 * at[0] > 0.7).float()
    rows = [
        (1 + c * edge + torch.sin(3 * at[0] * c)) * torch.exp(1j * c * at[-1])
        for c in range(1, contrasts + 1)
    ]
    return torch.stack(rows) + 0.2 * noise(contrasts, *space)


def references(n, side, step):
    ends = range(0, n - side + step, step)
    return [min(i, n - side) for i in ends]


def lowered(M, t):
    U, s, Vh = torch.linalg.svd(M, full_matrices=False)
    return (U * (s - t).clamp(min=0)) @ Vh


def plainly(x, t, block, reach, step, similar, like=None, found=None):
    """The step on ``(contrasts, *space)``, one group after another, in double
    precision.  ``found``: the places, given or to be filled."""
    x = x.to(torch.complex128)
    space, L = x.shape[1:], len(x)
    like = x if like is None else like
    out, counts = torch.zeros_like(x), torch.zeros(space, dtype=torch.float64)
    V = math.prod(block)
    a, b = similar**0.5 + (L * V) ** 0.5, L**0.5 + (similar * V) ** 0.5
    apart = sorted(  # the nearest places first, as of equally good ones they are taken
        itertools.product(*(range(-r, r + 1) for r in reach)),
        key=lambda by: sum(d * d for d in by),
    )

    def cut(at):
        return tuple(slice(i, i + s) for i, s in zip(at, block, strict=True))

    given = bool(found)
    corners = map(references, space, block, [step] * len(space))
    for number, corner in enumerate(itertools.product(*corners)):
        if given:
            places = found[number]
        else:
            there = [
                tuple(c + d for c, d in zip(corner, by, strict=True)) for by in apart
            ]
            there = [
                at
                for at in there
                if all(
                    0 <= i <= n - s for i, n, s in zip(at, space, block, strict=True)
                )
            ]
            mine = like[(slice(None), *cut(corner))]
            far = [
                float((like[(slice(None), *cut(at))] - mine).abs().square().sum())
                for at in there
            ]
            places = [there[i] for i in sorted(range(len(far)), key=far.__getitem__)]
            places = places[:similar]
            if found is not None:
                found.append(places)
        group = torch.stack([x[(slice(None), *cut(at))].flatten(1) for at in places])
        if similar > 1:
            group = lowered(group.flatten(1), t * a).reshape(group.shape)
        if L > 1:
            rows = group.transpose(0, 1)
            group = lowered(rows.flatten(1), t * b).reshape(rows.shape).transpose(0, 1)
        for at, patch in zip(places, group, strict=True):
            index = (slice(None), *cut(at))
            out = out.index_put(
                tuple(
                    torch.meshgrid(
                        torch.arange(L),
                        *(torch.arange(s.start, s.stop) for s in cut(at)),
                        indexing="ij",
                    )
                ),
                patch.reshape(out[index].shape),
                accumulate=True,
            )
            counts[cut(at)] += 1
    return out / counts


# contrasts, space, block, reach, step, similar
CASES = {
    "2d": (4, (17, 22), (5, 5), (4, 4), 3, 9),
    "3d": (3, (9, 12, 14), (3, 4, 5), (2, 3, 4), 3, 7),
    "one contrast": (1, (19, 16), (4, 3), (5, 5), 2, 12),
    "one patch": (5, (12, 13), (4, 4), (0, 0), 4, 1),
    "more contrasts than voxels": (9, (11, 12), (2, 2), (3, 3), 2, 2),
    "references far apart": (2, (5, 33, 33), (5, 5, 5), (0, 1, 1), 4, 3),
    "a patch as wide as the image": (3, (4, 21), (6, 5), (3, 6), 3, 6),
}


def prior(case, weight, **more):
    contrasts, space, block, reach, step, similar = CASES[case]
    how = {"block": block, "search": reach, "step": step, "similar": similar}
    axes = tuple(range(1, len(space) + 1))
    return mr.priors.SimilarPatches(axes, weight, **{**how, **more})


def reference(case, x, t, **more):
    _, space, block, reach, step, similar = CASES[case]
    block = [min(b, n) for b, n in zip(block, space, strict=True)]
    return plainly(x, t, block, reach, step, similar, **more)


def off(a, b):
    b = b.to(torch.complex128)
    return float(torch.linalg.vector_norm(a.cpu() - b) / torch.linalg.vector_norm(b))


@pytest.mark.parametrize("case", CASES)
def test_the_step_is_the_plain_one(case, device):
    x = image(*CASES[case][:2])
    expected = reference(case, x, 0.12)
    got = prior(case, 0.24).prox(x.clone().to(device), 0.5)
    assert off(got, expected) < 3e-5
    assert off(expected, x) > 0.05  # something was removed


def test_patches_compared_in_another_image(device):
    x, like = image(4, (17, 22)), image(2, (17, 22))
    P = prior("2d", 0.1, like=like)
    expected = reference("2d", x, 0.1, like=like)
    assert off(P.prox(x.clone().to(device), 1.0), expected) < 3e-5
    # The same places for another image, and in more than one of them.
    both = torch.stack([x, 2 * x.flip(0)])
    Q = mr.priors.SimilarPatches(
        *((2, 3), 0.1, 1), block=5, search=4, step=3, similar=9, like=like
    )
    got = Q.prox(both.clone().to(device), 1.0)
    assert off(got[0], expected) < 3e-5
    assert off(got[1], reference("2d", both[1], 0.1, like=like)) < 3e-5


def test_layouts_of_the_image(device):
    """The contrasts last, two axes of them, and a real image."""
    x = image(4, (17, 22))
    expected = prior("2d", 0.1).prox(x.clone().to(device), 1.0).cpu()
    how = {"block": 5, "search": 4, "step": 3, "similar": 9}
    last = mr.priors.SimilarPatches((0, 1), 0.1, **how)
    assert off(last.prox(x.movedim(0, -1).contiguous().clone().to(device), 1.0).movedim(-1, 0), expected) < 1e-5  # fmt: skip # noqa: E501
    P = mr.priors.SimilarPatches((1, 2), 0.1, **how).moved((1, 2, 0))
    assert P.axes == (0, 1)
    square = x.reshape(2, 2, 17, 22).movedim(1, -1).contiguous()
    two = mr.priors.SimilarPatches((1, 2), 0.1, (0, 3), **how)
    assert off(two.prox(square.clone().to(device), 1.0).movedim(-1, 1).flatten(0, 1), expected) < 1e-5  # fmt: skip # noqa: E501
    real = prior("2d", 0.1).prox(x.real.clone().to(device), 1.0)
    assert not real.is_complex()
    assert off(real, reference("2d", x.real, 0.1)) < 3e-5


@pytest.mark.parametrize("case", CASES)
def test_the_gradient_is_that_with_every_patch_in_its_place(case, device):
    x = image(*CASES[case][:2])
    w = noise(*x.shape)
    found = []
    reference(case, x, 0.1, found=found)
    y = x.to(torch.complex128).requires_grad_()
    t = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    out = reference(case, y, t, found=found)
    (out * w.conj()).real.sum().backward()
    a = x.to(device).requires_grad_()
    s = torch.tensor(0.1, requires_grad=True, device=device)
    got = prior(case, s).prox(a, 1.0)
    (got * w.to(device).conj()).real.sum().backward()
    assert off(got.detach(), out.detach()) < 3e-5
    assert off(a.grad, y.grad) < 2e-4
    assert abs(float(s.grad - t.grad)) < 2e-4 * abs(float(t.grad))


def test_forward_and_backward_derivatives_belong_together(device):
    x, d, g = image(4, (17, 22)).to(device), *(
        noise(4, 17, 22).to(device) for _ in "dg"
    )
    P = prior("2d", 0.1)
    with fwAD.dual_level():
        along = fwAD.unpack_dual(P.prox(fwAD.make_dual(x, d), 1.0)).tangent
    a = x.clone().requires_grad_()
    (back,) = torch.autograd.grad(P.prox(a, 1.0), a, g)
    left, right = torch.vdot(g.flatten(), along.flatten()), torch.vdot(back.flatten(), d.flatten())  # fmt: skip # noqa: E501
    assert abs(left.real - right.real) < 1e-4 * abs(left)


def test_nothing_is_removed_without_a_weight(device):
    x = image(3, (9, 12, 14)).to(device)
    assert off(prior("3d", 0.0).prox(x.clone(), 1.0), x.cpu()) < 1e-6


def test_zero_weight_has_identity_image_derivatives():
    x = image(3, (9, 12, 14)).requires_grad_()
    d = noise(*x.shape)
    p = prior("3d", 0.0)
    y = p.prox(x, 1.0)
    torch.testing.assert_close(y, x)
    (back,) = torch.autograd.grad(y, x, d)
    torch.testing.assert_close(back, d)
    with fwAD.dual_level():
        dual = fwAD.make_dual(x.detach(), d)
        along = fwAD.unpack_dual(p.prox(dual, 1.0)).tangent
    torch.testing.assert_close(along, d)


def test_weight_derivative_at_zero_is_refused():
    x = image(4, (17, 22))
    t = torch.tensor(0.0, requires_grad=True)
    y = prior("2d", t).prox(x, 1.0)
    with pytest.raises(NotImplementedError, match="weight derivative at zero"):
        torch.autograd.grad(y.real.sum(), t)


@pytest.mark.parametrize("by_weight", [False, True])
def test_second_derivative_cannot_drop_the_patch_step(by_weight):
    x = image(4, (17, 22)).requires_grad_()
    t = torch.tensor(0.1, requires_grad=True)
    y = prior("2d", t).prox(x, 1.0)
    # A separate path through x can hide an unsupported derivative: grad
    # used to return the identity contribution alone for the image.
    loss = (x.abs().square() + y.abs().square()).sum() / 2
    (g,) = torch.autograd.grad(loss, x, create_graph=True)
    with pytest.raises(RuntimeError, match="first derivative only"):
        torch.autograd.grad(g.real.sum(), t if by_weight else x)


def test_what_cannot_be_done_is_said():
    x = image(4, (17, 22))
    with pytest.raises(ValueError, match="further apart"):
        prior("2d", 0.1, step=6).prox(x, 1.0)
    with pytest.raises(ValueError, match="fewer places"):
        prior("2d", 0.1, search=1, similar=5).prox(x, 1.0)
    with pytest.raises(ValueError, match="at most 48"):
        prior("2d", 0.1, similar=49).prox(x, 1.0)


def test_the_value_goes_down():
    x = image(4, (17, 22))
    P = prior("2d", 0.1)
    before, after = P(x), P(P.prox(x.clone(), 1.0))
    assert 0 < float(after) < float(before)


def test_contrasts_of_a_brain_from_few_lines():
    """Six inversion times with a sixth of the lines each, and four coils: HD-PROST's
    kind of problem.  The structures repeat, as gyri do."""
    n, contrasts, coils = 64, 6, 4
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij")
    r, angle = torch.hypot(x / 0.8, y / 0.9), torch.atan2(y, x)
    folds = (r < 0.95) & (r > 0.5) & (torch.sin(10 * angle + 4 * r) > 0)
    T1 = torch.where(folds, 800.0, 1300.0)
    times = torch.tensor([50.0, 250, 600, 1100, 2000, 4000])
    truth = torch.stack([(r < 1) * (1 - 1.9 * torch.exp(-t / T1)) for t in times])
    truth = truth * torch.exp(1j * (0.8 * x + 0.5 * y * y))
    at = torch.arange(coils) * 2 * math.pi / coils
    maps = torch.stack(
        [
            torch.exp(-((x - a.cos()) ** 2 + (y - a.sin()) ** 2) / 1.2 + 1j * a)
            for a in at
        ]
    )
    maps = (maps / maps.abs().square().sum(0).sqrt()).to(torch.complex64)
    lines = torch.zeros(contrasts, n)
    density = torch.exp(-(((torch.arange(n) - n / 2) / (n / 5)) ** 2)) + 0.15
    for one in lines:
        one[torch.multinomial(density, n // 6, generator=GEN)] = 1
        one[n // 2 - 2 : n // 2 + 2] = 1
    mask = lines[:, :, None].expand(contrasts, n, n)
    A = mr.Sense(maps, (contrasts, n, n), mask=mask)
    y = A(truth.to(torch.complex64))
    b = A.H(y + 0.05 * noise(*y.shape) * mask)

    def off_with(P):
        x = mr.admm(A.N, b, P, iters=15)
        return float(
            torch.linalg.vector_norm(x - truth) / torch.linalg.vector_norm(truth)
        )

    blocks = min(
        off_with(mr.priors.LocallyLowRank((1, 2), w, block=5, overlapping=True))
        for w in (0.004, 0.008, 0.016)
    )
    similar = off_with(mr.priors.SimilarPatches((1, 2), 0.006, search=8))
    assert similar < 0.125
    assert similar < 0.85 * blocks
