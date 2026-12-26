"""Several priors as one: the mean of their proximal steps."""

import copy

import mrlang as mr
import pytest
import torch
from mrlang import _native, _solvers, _tape
from mrlang import priors as P
from mrlang._runtime import solver_library

SHAPE = 3, 24, 20
AXES = -2, -1


def built() -> bool:
    return solver_library("cpu") is not None


compiled = pytest.mark.skipif(not built(), reason="the solvers are not built")


def noise(*shape, seed=0, dtype=torch.complex64):
    return torch.randn(
        shape, dtype=dtype, generator=torch.Generator().manual_seed(seed)
    )


def several(name, shift=True):
    low = P.LocallyLowRank(AXES, 0.02, 0, block=4, randshift=shift)
    waves = P.Wavelet(AXES, 0.05, 0, family="haar", randshift=shift)
    return {
        "simple": lambda: [P.L1(0.1), P.L2(0.3)],
        "CLEAR": lambda: [
            low,
            P.LocallySparse(AXES, 0.05, 0, block=4, randshift=shift),
        ],
        "two transforms": lambda: [waves, P.Wavelet(AXES, 0.03, randshift=shift)],
        "four": lambda: [low, waves, P.L1(0.05), P.Wavelet(-1, 0.03, randshift=shift)],
        "overlapping": lambda: [
            P.LocallyLowRank(AXES, 0.02, 0, block=4, overlapping=True),
            waves,
            P.LocallySparse(AXES, 0.03, block=4, overlapping=True),
        ],
        "one inside another": lambda: [
            waves,
            P.Average(P.L1(0.1), P.Successive(low, P.NonNegative())),
        ],
        "one": lambda: [waves],
    }[name]()


NAMES = [
    *("simple", "CLEAR", "two transforms", "four", "overlapping"),
    *("one inside another", "one"),
]


class CalledBack(P.Average):
    """The same, which the C++ solvers do not know."""


def encoding(seed=3):
    """A Fourier transform with half of its lines."""
    mask = torch.rand(SHAPE[-2], generator=torch.Generator().manual_seed(seed)) < 0.6
    A = mr.FFT(SHAPE, AXES)
    return mr.Diagonal(mask[:, None].expand(SHAPE).to(torch.complex64)) @ A


@pytest.mark.parametrize("name", NAMES)
def test_it_is_the_mean_of_the_steps(name):
    each, v = several(name), noise(*SHAPE)
    n = len(each)
    want = sum(copy.deepcopy(p).prox(v.clone(), n * 0.7) for p in each) / n
    given = v.clone()
    out = P.Average(*copy.deepcopy(each)).prox(given, 0.7)
    assert torch.allclose(out, want, atol=1e-6)


@compiled
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_the_solvers_in_cpp_do_the_same(name, solver):
    A, prior = encoding(), several(name)
    b = A.H(noise(*SHAPE))
    pool = _native.Pool([b])
    c = pool.new(_native.coefficients(P.Average(*prior), SHAPE))
    assert _native.ProxStep(P.Average(*prior), SHAPE, pool, coefficients=c).native
    run = getattr(mr, solver)
    x0 = noise(*SHAPE, seed=5)
    found = [
        run(A.N, b, kind(*copy.deepcopy(prior)), iters=7, x0=x0)
        for kind in (P.Average, CalledBack)
    ]
    assert torch.allclose(*found, atol=2e-5)


@compiled
def test_in_double_and_on_parts_of_the_unknown():
    prior = P.Parts((1, None), (2, P.Average(P.L1(0.1), P.L2(0.3), P.NonNegative())))
    back = P.Parts((1, None), (2, CalledBack(*prior.parts[1][1].priors)))
    b = noise(*SHAPE, dtype=torch.complex128)

    def normal(x):
        return 0.5 * x + 0.1 * x.roll(1, -1) + 0.1 * x.roll(-1, -1)

    pool = _native.Pool([b])
    c = pool.new(_native.coefficients(prior, SHAPE))
    assert _native.ProxStep(prior, SHAPE, pool, coefficients=c).native
    found = [mr.fista(normal, b, p, iters=20) for p in (prior, back)]
    assert torch.allclose(*found, atol=1e-10)


def test_fista_keeps_its_own_momentum():
    # The step of an average belongs to another function for every length.
    assert not _solvers._proximal(P.Average(P.L1(0.1), P.L2(0.1)))


def test_with_short_steps_it_is_the_sum():
    A = encoding()
    waves = P.Wavelet(AXES, 0.2, family="haar", randshift=False, edges="periodic")
    b, priors = A.H(noise(*SHAPE)), [P.L1(0.3), waves]
    exact = mr.admm(A.N, b, priors, iters=400)
    far = []
    for s, n in ((1.0, 400), (0.1, 1500), (0.02, 4000)):
        x = mr.fista(A.N, b, P.Average(*priors), iters=n, step=s)
        far.append(
            torch.linalg.vector_norm(x - exact) / torch.linalg.vector_norm(exact)
        )
    # About in proportion to the step.
    assert far[1] < 0.3 * far[0] and far[2] < 0.3 * far[1]


@pytest.mark.parametrize("name", ["simple", "CLEAR", "four", "one inside another"])
def test_gradients_of_a_layer(name):
    """By the image and by every weight, against PyTorch's own."""
    A = encoding()
    b = A.H(noise(*SHAPE))
    found = []
    for kind in (P.Average, CalledBack):
        each = several(name, shift=False)
        weights = []
        for p in each:
            for q in getattr(p, "priors", [p]):
                if hasattr(q, "weight"):
                    q.weight = torch.nn.Parameter(torch.tensor(float(q.weight)))
                    weights.append(q.weight)
        block = mr.FISTABlock(kind(*each))
        if kind is P.Average:
            assert len(list(block.weights)) == len(weights)
        x = b.clone().requires_grad_()
        state = block.start(A.N, x)
        for _ in range(3):
            state = block(state, A.N)
        out = block.output(state)
        loss = (out * noise(*SHAPE, seed=9).conj()).real.sum()
        found.append([out, *torch.autograd.grad(loss, [x, *weights])])
    for mine, theirs in zip(*found, strict=True):
        assert torch.allclose(mine, theirs, rtol=2e-3, atol=2e-4)


def test_an_average_of_simple_priors_stays_in_the_list():
    b = noise(*SHAPE)
    t = _tape.Native(encoding().N, b, {})
    z = t.prox(P.Average(P.L1(0.1), P.L2(0.2), P.NonNegative()), b, 0.5)
    assert isinstance(z, _tape.Value) and z.tensor is None


def test_gradient_of_a_whole_solve():
    """By both weights, against finite differences."""
    b = noise(6, 6, dtype=torch.complex128)

    def normal(x):
        return 0.6 * x + 0.1 * x.roll(1, -1) + 0.1 * x.roll(-1, -1)

    def solve(one, two):
        prior = P.Average(P.L1(one, joint_axes=0), P.L1(two))
        return mr.fista(normal, b, prior, iters=600, tol=0).abs().square().sum()

    at = [torch.tensor(w, dtype=torch.float64, requires_grad=True) for w in (0.2, 0.1)]
    found = torch.autograd.grad(solve(*at), at)
    one, two = (w.item() for w in at)
    h = 1e-5
    want = [
        (solve(one + h, two) - solve(one - h, two)) / (2 * h),
        (solve(one, two + h) - solve(one, two - h)) / (2 * h),
    ]
    for g, w in zip(found, want, strict=True):
        assert abs(g - w) < 1e-4 * abs(w)


def test_a_network_may_be_among_them():
    levels = []

    def network(x, sigma):
        levels.append(sigma)
        return 0.5 * x

    prior = P.Average(P.ImplicitPrior(network, (0.3, 0.2, 0.1)), P.L2(0.1))
    A = encoding()
    b = A.H(noise(*SHAPE))
    x = mr.fista(A.N, b, prior, iters=4)
    assert levels[:3] == [0.3, 0.2, 0.1] and set(levels[3:]) == {0.1}
    block = mr.FISTABlock(prior)
    levels.clear()
    state = block.start(A.N, b)
    for _ in range(3):
        state = block(state, A.N)
    assert levels == [0.3, 0.2, 0.1] and block.output(state).shape == x.shape


@pytest.mark.parametrize(
    "among",
    [
        lambda p: P.Successive(p, P.NonNegative()),
        lambda p: P.Parts((2, p), (1, None)),
        lambda p: P.Average(P.Normalized(p), P.L2(0.1)),
        lambda p: P.Average(p, P.LocallyLowRank(AXES, 0.1, 0, block=4)),
    ],
)
def test_levels_of_a_network_inside_another_prior(among):
    """One level a step, and the last one for the derivative."""
    levels = []

    def network(x, sigma):
        levels.append(sigma)
        return 0.5 * x

    prior = among(P.ImplicitPrior(network, (0.3, 0.2, 0.1)))
    A = encoding()
    b = A.H(noise(*SHAPE)).requires_grad_()
    x = mr.fista(A.N, b, prior, iters=4)
    assert levels[:4] == [0.3, 0.2, 0.1, 0.1]
    x.abs().square().sum().backward()
    assert len(levels) > 4 and set(levels[4:]) == {0.1}


def test_a_prior_with_a_transform_is_refused():
    b = noise(*SHAPE)
    prior = P.Average(P.L1(0.1), P.TotalVariation(AXES, 0.1))
    with pytest.raises(ValueError, match="mr.admm"):
        mr.fista(encoding().N, b, prior, iters=2)
    with pytest.raises(ValueError, match="no priors"):
        P.Average()


def test_it_works_in_one_image_beside_the_solver_s():
    n = 3 * 24 * 20
    assert _native.coefficients(P.Average(P.L1(1.0), P.L2(1.0)), SHAPE) == (n,)
    three = P.Average(P.L1(1.0), P.L2(1.0), P.NonNegative())
    assert _native.coefficients(three, SHAPE) == (2 * n,)
    assert _native.coefficients(P.Average(P.L1(1.0)), SHAPE) is None


def test_moved_and_steady():
    prior = P.Average(P.L1(0.1, joint_axes=0), P.Wavelet(AXES, 0.1))
    v = noise(*SHAPE)
    steady = prior._steady()
    turned = steady.moved((2, 0, 1)).prox(v.permute(2, 0, 1).contiguous(), 0.5)
    assert torch.allclose(turned.permute(1, 2, 0), steady.prox(v, 0.5), atol=1e-6)


@compiled
@pytest.mark.parametrize("name", ["CLEAR", "four"])
@pytest.mark.parametrize("search", [False, True])
def test_in_gauss_newton(name, search):
    """On some of the maps, with constraints on others; nothing of it is called back."""
    M = mr.LookLocker(torch.linspace(0.1, 3, 5), (24, 20))
    size = torch.tensor([0.2, 1.0, 1.4])[:, None, None]
    y = M(size * (1 + 0.3 * noise(*SHAPE).real) + 0j)
    x0 = size.expand(SHAPE) + 0j

    def solve(kind):
        prior = P.Successive(kind(*several(name)), P.RealAbove(1e-3))
        how = {"cg_iters": 10, "alpha_min": 1e-3, "search": search}
        return mr.irgnm(M, y, x0, iters=4, prior=prior, **how)

    x = solve(P.Average)
    assert torch.allclose(x, solve(CalledBack), atol=2e-4)
    assert float((x - x0).norm() / x0.norm()) > 0.05
