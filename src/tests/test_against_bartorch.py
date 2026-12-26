"""The priors and solvers against bartorch: its priors run BART's own code, its
solvers BART's own or a port of it that follows BART step by step."""

from inspect import signature

import mrlang as mr
import pytest
import torch

bartorch = pytest.importorskip("bartorch")
from bartorch import linop  # noqa: E402
from bartorch import priors as ref  # noqa: E402


@pytest.fixture(autouse=True)
def single_precision(monkeypatch):
    """BART's iterates are compared to more digits than halves have."""
    monkeypatch.setenv("MRLANG_HALVES", "0")


S = (-2, -1)


def cplx(*shape, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def check(ours, theirs, x, step=0.7, tol=2e-6):
    want = theirs.prox(x, step)
    assert 0.05 < float(want.norm() / x.norm()) < 0.99  # something is shrunk
    assert rel(ours.prox(x.clone(), step), want) < tol


def test_thresholds():
    x = cplx(3, 16, 16)
    check(mr.priors.L1(0.5), ref.L1(0.5), x)
    check(mr.priors.L1(0.5, 0), ref.L1(0.5, 0), x)
    check(mr.priors.L2(0.5), ref.L2(0.5), x)
    check(mr.priors.NonNegative(), ref.NonNegative(), x)


def test_total_variation():
    x = cplx(16, 24)
    ours, theirs = mr.priors.TotalVariation(S, 0.5), ref.TotalVariation(S, 0.5)
    G = ours.transform(x.shape)
    # BART stacks the differences in the other order of the axes.
    d = theirs.apply_transform(x).reshape(G.oshape)
    assert rel(G(x), d.flip(0)) < 1e-6
    assert rel(G.N(x), theirs.apply_transform(x, mode="normal")) < 1e-6
    want = theirs.prox(theirs.apply_transform(x), 0.7, image_shape=x.shape)
    assert rel(ours.prox(G(x), 0.7), want.reshape(G.oshape).flip(0)) < 1e-6


@pytest.mark.parametrize("family", ["haar", "dau2", "cdf44"])
@pytest.mark.parametrize(
    "shape", [(16, 16), (64, 64), (101, 101), (37, 150), (256, 33), (16, 200)]
)
def test_wavelet(shape, family):
    make = dict(family=family, randshift=False)
    x = cplx(*shape)
    check(mr.priors.Wavelet(S, 0.5, **make), ref.Wavelet(S, 0.5, **make), x)
    x = cplx(3, *shape)
    check(mr.priors.Wavelet(S, 0.5, 0, **make), ref.Wavelet(S, 0.5, 0, **make), x)


def test_wavelet_volume():
    V = (-3, -2, -1)
    x = cplx(33, 20, 47)
    ours, theirs = (m.Wavelet(V, 0.5, randshift=False) for m in (mr.priors, ref))
    check(ours, theirs, x)


@pytest.mark.parametrize(
    "shape, block",
    [
        ((4, 32, 32), 8),
        ((20, 16, 24), 4),  # more frames than voxels
        ((4, 30, 21), 8),  # sizes the block does not divide
        ((4, 32, 6), 8),  # an axis shorter than the block
    ],
)
def test_locally_low_rank(shape, block):
    make = dict(block=block, randshift=False)
    # In bartorch the blocks extend over joint_axes.
    theirs = ref.LocallyLowRank(S, 0.3, S, **make)
    check(mr.priors.LocallyLowRank(S, 0.3, **make), theirs, cplx(*shape), tol=5e-6)


def test_locally_low_rank_volume():
    make = dict(block=4, randshift=False)
    axes = (-3, -2, -1)
    theirs = ref.LocallyLowRank(axes, 0.3, axes, **make)
    check(mr.priors.LocallyLowRank(axes, 0.3, **make), theirs, cplx(5, 8, 12, 16))


@pytest.mark.parametrize("shape", [(4, 32, 40), (20, 16, 24), (3, 30, 21)])
def test_overlapping_low_rank_blocks(shape):
    """Equal wherever all the blocks a voxel is in lie inside the image."""
    make = dict(block=4, overlapping=True)
    x = cplx(*shape)
    want = ref.LocallyLowRank(S, 0.3, S, **make).prox(x, 0.7)
    out = mr.priors.LocallyLowRank(S, 0.3, **make).prox(x.clone(), 0.7)
    inside = (slice(None), slice(3, -6), slice(3, -6))
    assert 0.05 < float(want[inside].norm() / x[inside].norm()) < 0.9
    assert rel(out[inside], want[inside]) < 5e-6


# --- solvers: the iterates of BART's algorithms, step by step -----------------------


def _problem():
    g = torch.Generator().manual_seed(3)
    shape = (32, 24)
    w = torch.rand(shape, generator=g) + 0.1
    y = torch.randn(shape, dtype=torch.complex64, generator=g)
    ours = mr.Diagonal(w.to(torch.complex64), shape)
    theirs = linop.Diagonal(w.to(torch.complex64), shape)
    return ours, theirs, y


@pytest.mark.parametrize(
    "options",
    [{}, {"hogwild": True}, {"pqr": (1 / 20, 1 / 2, 4.0)}],
    ids=["plain", "hogwild", "ravine_mod"],
)
@pytest.mark.parametrize("warm", [False, True])
def test_fista_iterates(options, warm):
    optim = pytest.importorskip("bartorch.optim")
    A, B, y = _problem()
    x0 = y.flip(0) if warm else None
    want = optim.fista(y, B, ref.L1(0.05), x0=x0, maxiter=25, step=0.7, **options)
    got = mr.fista(
        A.N, A.H(y), mr.priors.L1(0.05), x0=x0, iters=25, step=0.7, **options
    )
    assert rel(got, want) < 3e-6


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"alpha": 1.0},
        {"hogwild": True},
        {"rho": (0.5, 0.5, 1.0, 2.0)},
        {"dynamic_rho": True},
        {"dynamic_rho": True, "relative_norm": True},
        {"dynamic_rho": True, "dynamic_tau": True},
        {"abstol": 1e-3, "reltol": 0.5},
    ],
    ids=lambda o: "-".join(o) or "plain",
)
def test_admm_iterates(options):
    optim = pytest.importorskip("bartorch.optim")
    A, B, y = _problem()
    axes = (-2, -1)
    rule = [ref.TotalVariation(axes, 0.05), ref.L1(0.02)]
    block = optim.ADMMBlock(rule, **options)
    state = block.start(y, B)
    limit, steps = (40 if "abstol" in options else 12), 0
    while steps < limit and not state.done:
        state = block(state, B)
        steps += 1
    seen = []
    got = mr.admm(
        A.N,
        A.H(y),
        [mr.priors.TotalVariation(axes, 0.05), mr.priors.L1(0.02)],
        cg_drop=0,
        iters=limit,
        cg_tol=1e-3,  # BART's; mrlang's default is lower
        monitor=lambda i, x: seen.append(i),
        **({"rho": 0.5} | options),
    )
    assert len(seen) == steps
    if "abstol" in options:
        assert steps < limit
    assert rel(got, block.output(state, B)) < 1e-5


def test_total_generalized_variation():
    """The solution: BART finds the image and the field together, here they
    take turns."""
    optim = pytest.importorskip("bartorch.optim")
    A, B, y = _problem()
    want = optim.admm(y, B, ref.TotalGeneralizedVariation(S, 0.05), maxiter=3000)
    prior = mr.priors.TotalGeneralizedVariation(S, 0.05)
    got = mr.admm(A.N, A.H(y), prior, iters=300, rho=0.05)
    assert rel(got, want) < 1e-5
    assert rel(mr.pridu(A.N, A.H(y), prior, iters=5000), want) < 1e-4
    less = mr.admm(A.N, A.H(y), mr.priors.TotalVariation(S, 0.05), iters=300, rho=0.05)
    assert rel(less, want) > 1e-3


def _damp(v, *_):
    return v / (1 + 0.1 * v.abs().square())


def _sides(kind, learned):
    """A step of each package for the same problem.  bartorch has no gradient
    through BART's proximal steps, so with one the prior is a function."""
    optim = pytest.importorskip("bartorch.optim")
    axes = (-2, -1)
    if learned:
        rules = [
            [mr.priors.ImplicitPrior(_damp)],
            [ref.ImplicitPrior(_damp)],
        ]
    else:
        rules = [[p.L1(0.05)] for p in (mr.priors, ref)]
        if kind in ("admm", "pridu"):
            for rule, p in zip(rules, (mr.priors, ref), strict=True):
                rule.append(p.TotalVariation(axes, 0.05))
    if kind == "admm":
        a = mr.ADMMBlock(rules[0], cg_iters=30, cg_tol=1e-6)
        return a, optim.ADMMBlock(rules[1], cg_maxiter=30, cg_tol=1e-6)
    if kind == "pridu":
        a = mr.PRIDUBlock(rules[0], eigen=False, step=0.1, ratio=2.0)
        return a, optim.PRIDUBlock(rules[1], step=0.1, step_ratio=2.0)
    a = {"ist": mr.ISTBlock, "fista": mr.FISTABlock}[kind]
    b = {"ist": optim.ISTBlock, "fista": optim.FISTABlock}[kind]
    return a(rules[0][0], step=0.7), b(rules[1][0], step=0.7)


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("kind", ["ist", "fista", "admm", "pridu"])
def test_the_steps_as_layers(kind, learned):
    """The images after six steps, and the gradients through them."""
    A, B, y = _problem()
    ours, theirs = _sides(kind, learned)
    y1, y2 = (y.clone().requires_grad_(learned) for _ in range(2))
    s1, s2 = ours.start(A.N, A.H(y1)), theirs.start(y2, B)
    for _ in range(6):
        s1, s2 = ours(s1, A.N), theirs(s2, B)
    got, want = ours.output(s1), theirs.output(s2, B)
    assert rel(got.detach(), want.detach()) < 1e-5
    if learned:
        g = cplx(*y.shape, seed=8)
        got.backward(g)
        want.backward(g)
        assert rel(y1.grad, y2.grad) < 1e-4


@pytest.mark.parametrize("kind", ["ist", "admm", "pridu"])
def test_the_fixed_point_of_a_step(kind):
    optim = pytest.importorskip("bartorch.optim")
    A, B, y = _problem()
    ours, theirs = _sides(kind, True)
    g = cplx(*y.shape, seed=8)
    y1, y2 = (y.clone().requires_grad_() for _ in range(2))
    got = mr.FixedPoint(ours, 2000, 1e-6)(A.N, A.H(y1))
    want = optim.FixedPoint(theirs, max_iter=2000, tol=1e-6)(y2, B)
    assert rel(got.detach(), want.detach()) < 1e-4
    got.backward(g)
    want.backward(g)
    assert rel(y1.grad, y2.grad) < 1e-3


# --- operators that rearrange, and convolution ---------------------------------------


def same_operator(ours, theirs, tol=2e-6):
    assert (ours.ishape, ours.oshape) == (theirs.ishape, theirs.oshape)
    x, y = cplx(*ours.ishape), cplx(*ours.oshape, seed=4)
    assert rel(ours(x), theirs(x)) < tol
    assert rel(ours.H(y), theirs.H(y)) < tol
    assert rel(ours.N(x), theirs.H(theirs(x))) < tol


def test_rearrangements():
    same_operator(mr.Permute((3, 4, 5), (2, 0, 1)), linop.Permute((3, 4, 5), (2, 0, 1)))
    same_operator(mr.Reshape((12, 5), (3, 4, 5)), linop.Reshape((12, 5), (3, 4, 5)))
    args = ((1, 0, 2), (2, 4, 3), (3, 4, 5))
    same_operator(mr.Extract(*args), linop.Extract(*args))


@pytest.mark.parametrize("mode", ["wrap", "constant", "symmetric", "reflect"])
@pytest.mark.parametrize("shift", [-3, -1, 0, 2, 5])
def test_roll(mode, shift):
    for axis in (0, 1):
        args = ((7, 6), shift, axis, mode)
        same_operator(mr.Roll(*args), linop.Roll(*args))


@pytest.mark.parametrize("key", [0, -1, (slice(None), 2), (..., slice(1, 4))])
def test_indexing(key):
    shape = (3, 8, 6)
    ours, theirs = mr.FFT(shape, (-2, -1)), linop.FFT(shape, (-2, -1))
    same_operator(ours[key], theirs[key])


CONVOLUTIONS = [("valid", None), ("full", None)] + [
    (mode, direction)
    for mode in ("wrap", "same")
    for direction in ("symmetric", "causal", "anticausal")
]


@pytest.mark.parametrize("mode,direction", CONVOLUTIONS)
def test_convolution(mode, direction):
    for k, shape, axes in (
        ((1, 5, 4), (3, 16, 15), (-2, -1)),
        ((3, 1, 4), (3, 9, 11), -1),
        ((3, 2, 3), (6, 7, 8), (0, 1, 2)),
    ):
        kernel = cplx(*k, seed=9)
        same_operator(
            mr.Convolve(kernel, shape, axes, mode, direction),
            linop.Convolve(kernel, shape, axes, mode, direction),
        )


def _decay():
    """Eight samples of ``exp(-t p)`` in each of 6 voxels, twice."""
    from bartorch import nlop

    t = torch.linspace(0.2, 3.0, 8).to(torch.complex64)[:, None].expand(8, 6)
    F = mr.TorchFunction(lambda p: torch.exp(-t * p), (6,), (8, 6))
    G = nlop.Exp((8, 6)) @ nlop.Multiply((8, 6), (1, 6)).partial(0, -t.contiguous())
    y = torch.exp(-t * torch.linspace(0.4, 1.2, 6)) + 0.02 * cplx(8, 6)
    return F, G, y, torch.full((6,), 0.3 + 0j)


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("form", ["cg", "inner cg", "inner fista"])
def test_irgnm(form, centred):
    from bartorch import nlop, optim

    if form != "cg" and "inner_settings" not in signature(nlop.irgnm).parameters:
        pytest.skip("this bartorch's irgnm takes no settings of the inner solver")
    F, G, y, x0 = _decay()
    xref = 0.5 * torch.ones(6, dtype=torch.complex64) if centred else None
    settings = dict(alpha=0.8, redu=3.0, alpha_min=0.01)
    ours, theirs = dict(settings, iters=5), dict(settings, iterations=5)
    if form == "inner cg":
        ours["inner"] = lambda N, b: mr.cg(N, b, iters=30)
        theirs |= dict(inner=optim.cg, inner_settings=dict(maxiter=30))
    elif form == "inner fista":
        prior, other = mr.priors.L1(0.02), ref.L1(0.02)
        ours["inner"] = lambda N, b: mr.fista(N, b, prior, iters=200)
        theirs |= dict(
            inner=optim.fista,
            inner_settings=dict(maxiter=200, regularizers=[other]),
        )
    got = mr.irgnm(F, y, x0, xref, **ours)
    want = nlop.irgnm(y, G, x0=x0, xref=xref, **theirs)
    assert rel(got, want) < 1e-5


@pytest.mark.parametrize("kind", ["TV", "TGV"])
def test_infimal_convolution_with_scales(kind):
    """BART's ``pics -RC`` and ``-RV`` with ``--tvscales`` and ``--tvscales2``."""
    from bartorch import _reference

    T, C, Y, X = 4, 3, 8, 9
    maps = cplx(C, Y, X, seed=1)
    maps = maps / maps.abs().square().sum(0).sqrt()
    g = torch.Generator().manual_seed(2)
    mask = (torch.rand((T, 1, Y, X), generator=g) < 0.5).float()

    def fourier(x, inverse=False):
        change = torch.fft.ifft2 if inverse else torch.fft.fft2
        y = change(torch.fft.ifftshift(x, dim=S), norm="ortho")
        return torch.fft.fftshift(y, dim=S)

    def back(y):
        return (maps.conj() * fourier(mask * y, True)).sum(1)

    y = mask * fourier(maps * (cplx(T, Y, X).cumsum(-1) / 5)[:, None])
    one, two = (3.0, 1.0, 2.0), (0.5, 1.0, 1.5)  # in time, y and x
    name, term = {
        "TV": ("TotalVariation", ref.InfimalConvolutionTV),
        "TGV": ("TotalGeneralizedVariation", ref.InfimalConvolutionTGV),
    }[kind]
    prior = getattr(mr.priors, name)
    prior = mr.priors.InfimalConvolution(
        prior((0, 1, 2), 0.05, scales=one), prior((0, 1, 2), 0.08, scales=two)
    )
    with torch.no_grad():
        got = mr.admm(
            lambda x: back(fourier(maps * x[:, None])), back(y), prior, iters=300
        )
    # BART numbers the axes from the last, and its iterations are linear steps.
    want = _reference.pics(
        y.view(T, 1, C, 1, Y, X),
        maps.view(1, 1, C, 1, Y, X),
        pattern=mask.view(T, 1, 1, 1, Y, X),
        regularizers=term((0, 4, 5), 0.05, gamma=(1.0, 1.6)),
        **dict(solver="admm", maxiter=5000, admm_rho=0.5, cg_maxiter=20),
        **dict(tvscales=one[::-1], tvscales2=two[::-1], data_scaling=1.0),
    )
    assert rel(got, want.reshape(got.shape)) < 2e-4
