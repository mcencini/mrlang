"""Total generalized variation: the C++ loop against the one in PyTorch, both
against bartorch, and the derivatives against finite differences."""

import math

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _layout, _native, _pridu, _solvers, _tape
from test_one_array import cards  # noqa: F401


@pytest.fixture(autouse=True)
def single_precision(request, monkeypatch):
    """What these compare to a loop in Python is held as that holds it."""
    if "halves" not in request.node.name:
        monkeypatch.setenv("MRLANG_HALVES", "0")


P = mr.priors


def rel(a, b):
    return float((a - b).norm() / b.norm())


def problem(shape=(2, 9, 6, 7), coils=3, dtype=torch.complex64):
    g = torch.Generator().manual_seed(4)
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    maps = torch.randn(coils, *shape[-3:], dtype=dtype, generator=g)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(shape[-3:], generator=g) < 0.5).to(real)
    A = mr.Sense(maps, mask=mask) if len(shape) == 3 else None
    space = (-3, -2, -1)

    def normal(x):
        y = torch.fft.fftn(maps * x.unsqueeze(-4), dim=space, norm="ortho")
        y = torch.fft.ifftn(mask * y, dim=space, norm="ortho")
        return (maps.conj() * y).sum(-4)

    x = torch.randn(shape, dtype=dtype, generator=g).cumsum(-1).cumsum(-2) / 5
    return normal if A is None else A.N, normal(x)


def python(monkeypatch, run):
    with monkeypatch.context() as m:
        m.setattr(_native, "library", lambda *_: None)
        return run()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"cg_iters": 3, "cg_tol": 0.0},
        {"hogwild": True},
        {"rho": [0.5, 0.3, 0.2], "alpha": 1.0},
        {"x0": 0.5},
    ],
    ids=lambda o: "-".join(o) or "plain",
)
@pytest.mark.parametrize("joint", [(), (0,)])
@pytest.mark.parametrize("axes", [-1, (-2, -1), (-1, -3), (-3, -2, -1), (0, 1, 2, 3)])
def test_the_loop_in_cpp_is_that_in_pytorch(axes, joint, options, monkeypatch):
    if joint and axes == (0, 1, 2, 3):
        pytest.skip("an axis is differentiated or joint")
    normal, b = problem()
    options = dict(options)
    if "x0" in options:
        options["x0"] = options["x0"] * b
    prior = P.TotalGeneralizedVariation(axes, 0.03, joint)
    assert _native.one_array(prior, prior.transform(b.shape), None, b)

    def run():
        with torch.no_grad():
            return mr.admm(normal, b, prior, iters=8, **options)

    assert rel(run(), python(monkeypatch, run)) < 3e-6


def test_beside_other_priors(monkeypatch):
    normal, b = problem()
    priors = [
        P.TotalGeneralizedVariation((-2, -1), 0.02),
        P.TotalVariation((-3,), 0.02),
        P.L1(0.01),
        P.TotalGeneralizedVariation((-3, -1), 0.02, alpha=(1.0, 2.0)),
    ]

    def run():
        with torch.no_grad():
            return mr.admm(normal, b, priors, iters=8)

    assert rel(run(), python(monkeypatch, run)) < 3e-6


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    "shape, axes, joint",
    [
        ((40,), 0, ()),
        ((9, 14), (0, 1), ()),
        ((1, 2, 9), (0, 1, 2), ()),
        ((3, 5, 8), (1, 2), (0,)),
        ((3, 4, 5, 3), (0, 2, 3), ()),
        ((3, 4, 3, 2), (0, 1, 2, 3), ()),
    ],
)
def test_on_a_card(shape, axes, joint, dtype, cards, monkeypatch):  # noqa: F811
    """The card's code, built for the CPU: the solve and its gradient."""
    if cards is None:
        pytest.skip("no g++ or no C++ sources")
    g = torch.Generator().manual_seed(6)
    b = torch.randn(shape, dtype=dtype, generator=g)
    d = torch.rand(shape, dtype=b.real.dtype, generator=g) + 0.2

    def run():
        v = b.clone().requires_grad_()
        prior = P.TotalGeneralizedVariation(axes, 0.05, joint)
        x = mr.admm(lambda v: d * v, v, prior, iters=3, cg_iters=3, cg_tol=0.0)
        x.abs().square().sum().backward()
        return x.detach(), v.grad

    want = python(monkeypatch, run)
    library = lambda _, wide=False: cards[wide]  # noqa: E731
    monkeypatch.setattr(_native, "solver_library", library)
    bound = 1e-11 if dtype == torch.complex128 else 2e-5
    for a, c in zip(run(), want, strict=True):
        assert rel(a, c) < bound


@pytest.mark.parametrize("joint", [(), (0,)])
def test_a_gradient(joint, monkeypatch):
    """Backward and forward, in the data and in the weight, both loops."""
    normal, b = problem((2, 4, 6, 5), dtype=torch.complex128)
    g = torch.Generator().manual_seed(5)
    w = torch.tensor(0.05, dtype=torch.float64)
    db, h = 0.1 * torch.randn(b.shape, dtype=b.dtype, generator=g), 1e-5
    c = torch.randn(b.shape, dtype=b.dtype, generator=g)

    def solve(b, w):
        prior = P.TotalGeneralizedVariation((-2, -1), w, joint)
        how = dict(rho=0.1, iters=3000, cg_iters=40, cg_tol=1e-13)
        return mr.admm(normal, b, prior, **how)

    with torch.no_grad():
        dx = (solve(b + h * db, w + h) - solve(b - h * db, w - h)) / (2 * h)
    bg, wg = b.clone().requires_grad_(), w.clone().requires_grad_()
    torch.vdot(c.flatten(), solve(bg, wg).flatten()).real.backward()
    want = float(torch.vdot(c.flatten(), dx.flatten()).real)
    got = float(torch.vdot(bg.grad.flatten(), db.flatten()).real + wg.grad)
    assert math.isclose(got, want, rel_tol=1e-3)
    with fwAD.dual_level():
        x = solve(fwAD.make_dual(b, db), fwAD.make_dual(w, torch.ones_like(w)))
        assert rel(fwAD.unpack_dual(x).tangent, dx) < 1e-3


def test_a_gradient_in_single_precision(monkeypatch):
    normal, b = problem((9, 6, 7))

    def run():
        v = b.clone().requires_grad_()
        w = torch.tensor(0.05, requires_grad=True)
        prior = P.TotalGeneralizedVariation((-3, -2, -1), w)
        x = mr.admm(normal, v, prior, iters=60, rho=0.1)
        x.abs().square().sum().backward()
        return x.detach(), v.grad, w.grad

    for a, c in zip(run(), python(monkeypatch, run), strict=True):
        assert rel(a, c) < 1e-3


def test_as_a_layer():
    """The steps are those of ``admm``, and so is the fixed point's gradient."""
    normal, b = problem((9, 6, 7))
    prior = P.TotalGeneralizedVariation((-3, -2, -1), 0.05)
    solve = {"rho": 0.1, "cg_iters": 30, "cg_tol": 0.0}
    block = mr.ADMMBlock(prior, **solve)
    with torch.no_grad():
        x = mr.Unrolled(block, 6)(normal, b)
        assert rel(x, mr.admm(normal, b, prior, iters=6, **solve)) < 2e-6

    def gradient(run):
        v = b.clone().requires_grad_()
        run(v).abs().square().sum().backward()
        return v.grad

    want = gradient(lambda v: mr.admm(normal, v, prior, iters=300, **solve))
    fixed = mr.FixedPoint(block, 1000, 1e-6)
    assert rel(gradient(lambda v: fixed(normal, v)), want) < 1e-3
    unrolled = mr.Unrolled(block, 200)
    assert rel(gradient(lambda v: unrolled(normal, v)), want) < 1e-3


def test_primal_dual():
    """Image and field as one unknown: the image and gradients of ``admm``."""
    normal, b = problem((9, 6, 7))

    def run(solve):
        v = b.clone().requires_grad_()
        w = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
        x = solve(v, P.TotalGeneralizedVariation((-3, -2, -1), w))
        x.abs().square().sum().backward()
        return x.detach(), v.grad, w.grad

    got = run(lambda v, prior: mr.pridu(normal, v, prior, iters=5000, tol=1e-7))
    want = run(lambda v, prior: mr.admm(normal, v, prior, iters=600, rho=0.1))
    for a, c, bound in zip(got, want, (1e-4, 2e-3, 2e-3), strict=True):
        assert rel(a, c) < bound


def test_where_a_field_comes_back_from_another_order():
    a = P.TotalGeneralizedVariation((0, 1, 2), 1.0)
    order = (2, 0, 1)
    x = torch.randn(4, 5, 6, dtype=torch.complex64)
    v = torch.randn(3, 4, 5, 6, dtype=torch.complex64)
    G = a.transform(x.shape)
    there = a.moved(order).transform([x.shape[i] for i in order])
    at = [there.axes.index(order.index(k)) for k in G.axes]
    turned = torch.empty(3, *there.ishape, dtype=torch.complex64)
    turned[at] = v.permute(0, 1 + 2, 1, 2)
    y = there.add(turned, there(x.permute(order).contiguous()))
    layout = _layout.Order(order, None)
    assert rel(layout.back_split(y, G, there), G.add(v, G(x))) < 1e-6


def test_what_cannot_take_it_says_so():
    normal, b = problem((9, 6, 7))
    prior = P.TotalGeneralizedVariation((-2, -1), 0.1)
    for run in (
        lambda: mr.fista(normal, b, prior, step=0.5),
        lambda: mr.admm(normal, b, prior, abstol=1e-3),
        lambda: P.TotalGeneralizedVariation(0, 0.1, alpha=(1.0, 0.0)),
    ):
        with pytest.raises(ValueError):
            run()
    assert "stays in C++" in _solvers.solver_plan(normal, prior, b)


@pytest.mark.parametrize("scales", [None, (1.0, 0.2), (0.1, 0.3)])
@pytest.mark.parametrize("beside", [(), ("tv",), ("tv", "tgv", "l1")])
def test_where_the_largest_eigenvalue_with_a_field_lies(beside, scales):
    """The steps of the primal-dual algorithm come from the frequencies of the
    differences and the operator's own eigenvalue, where that is close enough."""
    shape, axes = (6, 8), (0, 1)
    made = {
        "tv": lambda: P.TotalVariation(axes, 0.1),
        "tgv": lambda: P.TotalGeneralizedVariation(axes, 0.1),
        "l1": lambda: P.L1(0.1),
    }
    priors = [made[name]() for name in beside]
    priors.append(P.TotalGeneralizedVariation(axes, 0.1, scales=scales))
    G = [p.transform(shape) for p in priors]
    g = torch.Generator().manual_seed(3)
    d = torch.rand(shape, generator=g)
    fields = [t for t in G if _pridu._strained(t)]
    size = math.prod(shape)
    basis = torch.eye(size * (1 + 2 * len(fields)), dtype=torch.complex64)
    columns = []
    for e in basis:
        x, *v = e.view(-1, *shape).split([1, *[2] * len(fields)])
        x, image, out = x[0], d**2 * x[0], []
        for t in G:
            if t is None:
                image = image + x
            elif not _pridu._strained(t):
                image = image + t.N(x)
        for t, one in zip(fields, v, strict=True):
            both = t.gram(x, one)
            image = image + both[0]
            out.append(both[1:])
        columns.append(torch.cat([image[None], *out]).reshape(-1))
    exact = float(torch.linalg.eigvalsh(torch.stack(columns, 1))[-1])
    least, most = _pridu._between(float(d.max() ** 2), G)
    assert least * (1 - 1e-5) <= exact <= most * (1 + 1e-5)
    assert least > 0.4 * most


def test_an_eigenvalue_is_found_once():
    """Not again because a product added what it made of the weights, but after they
    were written into."""
    weights, seen = torch.rand(6, 7), []
    N = mr.Diagonal(weights).N

    def make():
        seen.append(1)
        for f in N._factors():
            vars(_solvers._plain(f)[0])["made"] = torch.ones(3)
        return 2.0

    for count, change in ((1, 0), (1, 0), (2, 1), (2, 0)):
        if change:
            weights.add_(1)
        assert _solvers.kept(N, ("image",), make) == 2.0
        assert len(seen) == count


@pytest.mark.parametrize("prior", [P.TotalVariation, P.TotalGeneralizedVariation])
def test_a_gradient_holds_the_duals_twice(monkeypatch, prior):
    """Those of the point and their gradient, which each step of the backward pass moves
    in its own memory.  The step before it makes the image alone."""
    normal, b = problem((9, 6, 7))
    prior, made, init = prior((-3, -2, -1), 0.05), [], _tape.Compiled.__init__

    def seen(self, *args, **how):
        init(self, *args, **how)
        made.append(self)

    monkeypatch.setattr(_tape.Compiled, "__init__", seen)
    duals = prior.transform(tuple(b.shape)).oshape
    want = b.clone().requires_grad_()
    x = mr.pridu(normal, want, prior, iters=12)
    ahead = len(made)
    assert [run.cells.count(tuple(duals)) for run in made] == [1] * ahead
    (got,) = torch.autograd.grad(x.abs().square().sum(), want)
    assert len(made) > ahead
    assert all(run.cells.count(tuple(duals)) <= 2 for run in made)
    block = mr.PRIDUBlock(prior)
    block.native = False
    x = mr.FixedPoint(block, 12, 0.0)(normal, want)
    (whole,) = torch.autograd.grad(x.abs().square().sum(), want)
    assert rel(got, whole) < 1e-4


@pytest.mark.parametrize("weight", [0.0, 0.05])
def test_what_a_dual_takes_has_its_gradient(weight):
    """With a weight that is learned, and one at which nothing is taken off."""
    normal, b = problem((9, 6, 7))
    found = []
    for native in (True, False):
        lam = torch.tensor(weight, requires_grad=True)
        at = b.clone().requires_grad_()
        block = mr.PRIDUBlock(P.TotalGeneralizedVariation((-3, -2, -1), lam))
        block.native = native
        x = mr.Unrolled(block, 3)(normal, at)
        found.append(
            torch.autograd.grad(x.abs().square().sum(), (at, lam), allow_unused=True)
        )
    (got, by), (want, more) = found
    assert rel(got, want) < 1e-5
    # Without a weight PyTorch's way has no step that the weight is in.
    assert (weight == 0 and more is None) or abs(by - more) < 1e-3 * want.norm()
