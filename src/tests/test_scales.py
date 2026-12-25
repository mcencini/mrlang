"""A scale for the differences along each axis, and infimal convolution."""

import mrlang as mr
import pytest
import torch
from mrlang import _native
from test_generalized_variation import problem, python, rel
from test_one_array import cards  # noqa: F401

P = mr.priors
KINDS = {"tv": P.TotalVariation, "tgv": P.TotalGeneralizedVariation}


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_differences_with_scales(dtype):
    x = torch.randn(4, 5, 6, dtype=dtype)
    G = mr.Gradient(x.shape, (2, 0), scales=(0.5, 3.0))
    want = [3.0 * (x.roll(-1, 0) - x), 0.5 * (x.roll(-1, 2) - x)]
    assert rel(G(x), torch.stack(want)) < 1e-6
    y = torch.randn(G.oshape, dtype=dtype)
    a = torch.vdot(y.flatten(), G(x).flatten())
    b = torch.vdot(G.H(y).flatten(), x.flatten())
    assert abs(a - b) < 1e-3
    assert rel(G.N(x), G.H(G(x))) < 1e-6
    assert rel(G.H.H(x), G(x)) < 1e-6


@pytest.mark.parametrize("scales", [(1.0,), (1.0, 0.0), (1.0, -2.0)])
def test_scales_that_are_refused(scales):
    with pytest.raises(ValueError, match="scales"):
        P.TotalVariation((0, 1), 0.1, scales=scales)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("axes", [(-1, 0), (-3, -2, -1), (3, 0, 2)])
def test_solves_with_scales(kind, axes, monkeypatch):
    normal, b = problem()
    prior = KINDS[kind](axes, 0.03, scales=(0.4, 2.5, 1.5)[: len(axes)])
    assert _native.one_array(prior, prior.transform(b.shape), None, b)

    def run():
        v = b.clone().requires_grad_()
        x = mr.admm(normal, v, prior, iters=8)
        x.abs().square().sum().backward()
        return x.detach(), v.grad

    for a, c in zip(run(), python(monkeypatch, run), strict=True):
        assert rel(a, c) < 5e-6


@pytest.mark.parametrize("kind", KINDS)
def test_a_scale_for_all_is_a_weight(kind):
    """Of the two parts of TGV the second has the scale twice, once in the field."""
    normal, b = problem()
    how = dict(iters=2000, cg_iters=20, cg_tol=1e-7)
    a = KINDS[kind]((-2, -1), 0.02, scales=(2.0, 2.0))
    more = {} if kind == "tv" else dict(alpha=(1.0, 3.0**0.5))
    c = KINDS[kind]((-2, -1), 0.04, **more)
    if kind == "tgv":  # |2 grad x + v| + a0 |2 E v| with v = 2 v'
        c = KINDS[kind]((-2, -1), 0.04, alpha=(1.0, 2 * 3.0**0.5))
    with torch.no_grad():
        assert rel(mr.admm(normal, b, a, **how), mr.admm(normal, b, c, **how)) < 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_layers_with_scales(kind):
    b = torch.randn(2, 5, 6, 7, dtype=torch.complex64)
    d = torch.rand(5, 6, 7) + 0.3
    A = mr.Diagonal(d, b.shape)
    w = torch.tensor(0.03, requires_grad=True)
    found = []
    for native in (True, False):
        prior = KINDS[kind]((0, 2, 3), w, scales=(3.0, 0.5, 1.0))
        block = mr.ADMMBlock(prior, rho=0.4)
        block.native = native
        v = b.clone().requires_grad_()
        x = mr.Unrolled(block, 3)(A.N, v)
        c = x.abs().square().sum()
        found.append((x.detach(), *torch.autograd.grad(c, (v, w))))
    for a, c in zip(*found, strict=True):
        assert rel(a, c) < 1e-5


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_scales_on_a_card(kind, dtype, cards, monkeypatch):  # noqa: F811
    if cards is None:
        pytest.skip("no g++ or no C++ sources")
    b = torch.randn(3, 4, 5, 6, dtype=dtype)
    d = torch.rand(b.shape, dtype=b.real.dtype) + 0.2

    def run():
        v = b.clone().requires_grad_()
        prior = KINDS[kind]((0, 2, 3), 0.05, scales=(3.0, 0.5, 1.0))
        x = mr.admm(lambda v: d * v, v, prior, iters=3, cg_iters=3, cg_tol=0.0)
        x.abs().square().sum().backward()
        return x.detach(), v.grad

    want = python(monkeypatch, run)
    library = lambda _, wide=False: cards[wide]  # noqa: E731
    monkeypatch.setattr(_native, "solver_library", library)
    bound = 1e-11 if dtype == torch.complex128 else 2e-5
    for a, c in zip(run(), want, strict=True):
        assert rel(a, c) < bound


# --- infimal convolution --------------------------------------------------------------

SLOW, QUICK = (5.0, 1.0, 1.0), (0.5, 1.0, 1.0)


def convolved(kind, weights=(0.03, 0.05), axes=(0, 2, 3)):
    K = KINDS[kind]
    a, b = weights
    return P.InfimalConvolution(K(axes, a, scales=SLOW), K(axes, b, scales=QUICK))


def in_pytorch(run, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(mr.ADMMBlock, "native", False)
        return run()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "options", [{}, {"hogwild": True}, {"x0": 0.5}, {"cg_iters": 3}]
)
def test_infimal_convolution_in_cpp_is_that_in_pytorch(kind, options, monkeypatch):
    normal, b = problem((4, 6, 6, 7))
    options = {k: v * b if k == "x0" else v for k, v in options.items()}

    def run():
        with torch.no_grad():
            return mr.admm(normal, b, convolved(kind), iters=8, **options)

    assert rel(run(), in_pytorch(run, monkeypatch)) < 5e-6


def test_no_better_image_is_near(monkeypatch):
    """The objective for both images, with one more unknown for the second."""
    normal, b = problem((4, 6, 6, 7), dtype=torch.complex128)
    prior = convolved("tv")
    first, second = prior.convolved
    block = mr.ADMMBlock(prior, rho=0.1, cg_iters=30, cg_tol=1e-12)
    with torch.no_grad():
        state = block.start(normal, b)
        for _ in range(3000):
            state = block(state, normal)
        x = state.x
        pair = state.linear.pairs[0]
        # The second image, from the splits: at the solution z_j = G_j of its image.
        one, two = block._duals(mr._tape.Plain(normal), state, 1.0)
        z = pair.rest(pair.second.H(two[0]) - pair.first.H(one[0] - pair.first(x)))

        def value(x, z):
            data = 0.5 * torch.vdot(x.flatten(), normal(x).flatten()).real
            return data - torch.vdot(b.flatten(), x.flatten()).real + prior(x, z)

        assert rel(pair.second(z), two[0]) < 1e-5
        least = value(x, z)
        g = torch.Generator().manual_seed(3)
        for size in (1e-2, 1e-3):
            for _ in range(20):
                dx, dz = torch.randn(2, *b.shape, dtype=b.dtype, generator=g) * size
                assert value(x + dx, z) > least - 1e-9
                assert value(x, z + dz) > least - 1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_the_same_scales_twice_are_one_prior(kind):
    normal, b = problem((4, 6, 6, 7))
    K, how = KINDS[kind], dict(iters=1500, cg_iters=20, cg_tol=1e-7, rho=0.3)
    one = K((0, 2, 3), 0.03, scales=SLOW)
    two = P.InfimalConvolution(one, K((0, 2, 3), 0.05, scales=SLOW))
    with torch.no_grad():
        assert (
            rel(mr.admm(normal, b, two, **how), mr.admm(normal, b, one, **how)) < 2e-3
        )


@pytest.mark.parametrize("other", ["L1", "LocallyLowRank"])
def test_with_a_prior_on_the_image(other):
    """Low rank plus sparse differences, and the like."""
    normal, b = problem((4, 6, 6, 7))
    second = P.L1(0.05) if other == "L1" else P.LocallyLowRank((1, 2, 3), 0.01, block=3)
    prior = P.InfimalConvolution(P.TotalVariation((0,), 0.03, scales=(3.0,)), second)
    with torch.no_grad():
        both = mr.admm(normal, b, prior, iters=300)
        one = mr.admm(normal, b, prior.convolved[0], iters=300)
    assert torch.isfinite(both).all() and rel(both, one) > 1e-4


@pytest.mark.parametrize("kind", KINDS)
def test_infimal_convolution_as_layers(kind):
    b = torch.randn(3, 5, 6, 7, dtype=torch.complex64)
    A = mr.Diagonal(torch.rand(5, 6, 7) + 0.3, b.shape)
    w = torch.tensor(0.03, requires_grad=True)
    found = []
    for native in (True, False):
        block = mr.ADMMBlock([convolved(kind, (w, 0.05)), P.L1(0.01)], rho=0.4)
        block.native = native
        block.rho.requires_grad_()
        v = b.clone().requires_grad_()
        x = mr.Unrolled(block, 3)(A.N, v)
        c = x.abs().square().sum()
        found.append((x.detach(), *torch.autograd.grad(c, (v, w, block.rho))))
    for a, c in zip(*found, strict=True):
        assert rel(a, c) < 2e-5


@pytest.mark.parametrize("kind", KINDS)
def test_the_gradient_of_a_solve(kind):
    normal, b = problem((3, 3, 4, 4), dtype=torch.complex128)
    g = torch.Generator().manual_seed(5)
    db = 0.1 * torch.randn(b.shape, dtype=b.dtype, generator=g)
    c = torch.randn(b.shape, dtype=b.dtype, generator=g)
    h = 1e-5

    def solve(b, iters=250):
        how = dict(rho=0.3, iters=iters, cg_iters=25, cg_tol=1e-12)
        return mr.admm(normal, b, convolved(kind, (0.05, 0.08)), **how)

    with torch.no_grad():
        dx = (solve(b + h * db) - solve(b - h * db)) / (2 * h)
    v = b.clone().requires_grad_()
    torch.vdot(c.flatten(), solve(v).flatten()).real.backward()
    want = torch.vdot(c.flatten(), dx.flatten()).real
    got = torch.vdot(v.grad.flatten(), db.flatten()).real
    assert abs(got - want) < 1e-3 * abs(want)


def test_where_it_is_refused():
    normal, b = problem((4, 6, 6, 7))
    prior = convolved("tv")
    for solve in (mr.fista, mr.pridu):
        with pytest.raises(ValueError, match="mr.admm"):
            solve(normal, b, prior)
    with pytest.raises(ValueError, match="residuals"):
        mr.admm(normal, b, prior, reltol=1e-3)
    wavelets = P.InfimalConvolution(prior.convolved[0], P.ImplicitPrior(lambda v: v))
    assert wavelets.transform(b.shape).second is None
