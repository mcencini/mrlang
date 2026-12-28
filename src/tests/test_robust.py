"""Weights by place in total variation and L1, edges from an image, and reweighted
solves, against the same iterations written out in double precision."""

import mrlang as mr
import pytest
import torch
from mrlang import _solvers, tools
from test_solver_kernels_on_host import card, library  # noqa: F401

P = mr.priors
SHAPE = (3, 14, 12)


def image(real=False, seed=0, shape=SHAPE):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    return x.real + 0j if real else x


def factors(kind, shape, seed=1):
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(shape, generator=g)
    if kind == "bool":
        return w > 0.4
    w[w < 0.2] = 0.0
    return w.to(torch.bfloat16) if kind == "half" else w


def differences(x, axes):
    return torch.stack([torch.roll(x, -1, a) - x for a in axes])


def back(d, axes):
    return sum(torch.roll(v, 1, a) - v for v, a in zip(d, axes, strict=True))


def denoised(b, axes, weight, where, joint, rho, iters):
    """min_x 1/2 |x - b|^2 + weight sum where |grad x|, ADMM in double precision, the
    linear system solved exactly by a transform."""
    b = b.to(torch.complex128)
    symbol = torch.zeros(b.shape, dtype=torch.float64)
    for a in axes:
        n = b.shape[a]
        k = 2 - 2 * torch.cos(2 * torch.pi * torch.arange(n, dtype=torch.float64) / n)
        symbol = symbol + k.view([n if d == a else 1 for d in range(b.dim())])
    z = u = torch.zeros((len(axes), *b.shape), dtype=torch.complex128)
    for _ in range(iters):
        rhs = torch.fft.fftn(b + rho * back(z - u, axes))
        x = torch.fft.ifftn(rhs / (1 + rho * symbol))
        v = differences(x, axes) + u
        size = torch.linalg.vector_norm(v, dim=joint, keepdim=True) if joint else abs(v)
        t = weight / rho * where.to(torch.float64)
        z = v * (1 - t / torch.maximum(size, t).clamp(min=1e-300))
        u = v - z
    return x


CASES = [  # axes, isotropic, joint axes of the image, shape of the factors
    ((1, 2), True, (), (14, 12)),
    ((1, 2), True, (), SHAPE),
    ((1, 2), True, (0,), (14, 12)),
    ((1, 2), False, (), (14, 12)),
    ((1, 2), False, (), (2, *SHAPE)),
    ((0, 1, 2), True, (), SHAPE),
    ((0, 1, 2), False, (), (3, 1, 14, 12)),
    ((2,), True, (), (14, 1)),
    ((1,), True, (), (3, 1, 1)),
]


def solve(case, kind, real=False, iters=60, cg_iters=30):
    axes, isotropic, joint, shape = case
    where = factors(kind, shape)
    b = image(real)
    prior = P.TotalVariation(axes, 0.4, joint, isotropic=isotropic, where=where)
    normal = (
        mr.RealImage(torch.ones(b.shape) + 0j).N
        if real
        else mr.Diagonal(torch.ones(b.shape))
    )
    rho = 0.7
    x = mr.admm(
        normal,
        b,
        prior,
        rho=rho,
        iters=iters,
        cg_iters=cg_iters,
        cg_tol=1e-7,
        alpha=1.0,
    )
    front = (0, *(1 + a for a in joint)) if isotropic else tuple(1 + a for a in joint)
    return x, lambda: denoised(b, axes, 0.4, where, front, rho, iters)


@pytest.mark.parametrize("kind", ["bool", "half", "single"])
@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("case", CASES, ids=str)
def test_total_variation_with_a_weight_by_place(case, real, kind, monkeypatch):
    x, known = solve(case, kind, real)
    x_ = known()
    assert (x - x_).norm() < 1e-3 * x_.norm()  # differences in half precision
    monkeypatch.setenv("MRLANG_HALVES", "0")
    assert (solve(case, kind, real)[0] - x_).norm() < 1e-5 * x_.norm()


@pytest.mark.parametrize("name", ["l1", "total variation", "directions apart"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_real_image_goes_two_voxels_at_a_time(name, device, monkeypatch):
    """What a card does by itself: two neighbours along the last axis are one entry,
    each with a factor of its own."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no card")
    shape = (6, 8, 12)
    where = factors("half", (3, *shape) if name == "directions apart" else shape)
    axes = (0, 1, 2)
    prior = {
        "l1": lambda: P.L1(0.2, where=where),
        "total variation": lambda: P.TotalVariation(axes, 0.2, where=where),
        "directions apart": lambda: P.TotalVariation(
            axes, 0.2, isotropic=False, where=where
        ),
    }[name]()
    lines = factors("bool", (*shape[:2], 1)).float().to(device)
    phase = mr.RealImage(torch.ones(shape, device=device) + 0j, shape)
    N = (mr.Sampling(lines, shape) @ mr.FFT(shape, axes=axes) @ phase).N
    b = N(image(True, shape=shape).to(device))
    seen, inner = [], _solvers._in_pairs

    def spy(*given):
        seen.append(inner(*given))
        return seen[-1]

    monkeypatch.setattr(_solvers, "_in_pairs", spy)
    found = []
    for kinds in ((), (device,)):
        monkeypatch.setattr(_solvers, "PAIRED", kinds)
        how = {"rho": 0.7, "iters": 30, "cg_iters": 20, "cg_tol": 1e-7}
        found.append(mr.admm(N, b, prior, **how))
    assert seen[0] is None and seen[1] is not None
    x, y = found
    assert (x - y).norm() < 1e-3 * x.norm()


@pytest.mark.parametrize("case", CASES, ids=str)
@pytest.mark.parametrize("real", [False, True])
def test_a_card_does_the_same(card, case, real, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MRLANG_HALVES", "0")
    x = card(lambda: solve(case, "half", real, 3, 2)[0])
    y = solve(case, "half", real, 3, 2)[0]
    assert (x - y).norm() < 1e-5 * y.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")
@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("case", CASES, ids=str)
def test_on_a_card(case, real):
    """An image, and the gradient of a solve by its data."""
    axes, isotropic, joint, shape = case
    found = []
    for device in ("cpu", "cuda"):
        b = image(real).to(device).requires_grad_()
        how = {"isotropic": isotropic, "where": factors("half", shape)}
        prior = P.TotalVariation(axes, 0.4, joint, **how)
        phase = torch.ones(SHAPE, dtype=b.dtype, device=device)
        N = mr.RealImage(phase, SHAPE).N if real else mr.Diagonal(phase.real)
        x = mr.admm(N, b, prior, rho=0.7, iters=100, cg_iters=20, cg_tol=1e-7)
        (x * image(seed=3).to(device).conj()).real.sum().backward()
        found.append((x.detach().cpu(), b.grad.cpu()))
    for a, c in zip(*found, strict=True):
        assert (a - c).norm() < 2e-3 * a.norm()


@pytest.mark.parametrize("shape", [SHAPE, (14, 12), (3, 1, 1), (1, 12)])
def test_l1_with_a_weight_by_place(shape):
    b, w = image(), factors("single", shape)
    prior = P.L1(0.6, where=w)
    x = mr.fista(mr.Diagonal(torch.ones(SHAPE)), b, prior, step=1.0, iters=3)
    t = 0.6 * w.expand(SHAPE)
    expected = b * (1 - t / torch.maximum(abs(b), t).clamp(min=1e-30))
    torch.testing.assert_close(x, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(prior.prox(b.clone(), 1.0), expected)
    torch.testing.assert_close(prior(b), (t * abs(b)).sum())


def test_one_everywhere_is_no_factor():
    b, ones = image(shape=(24, 20)), torch.ones(24, 20)
    N = mr.Diagonal(torch.ones(24, 20))
    a = mr.admm(N, b, P.TotalVariation((0, 1), 0.3), rho=1.0, iters=30)
    c = mr.admm(N, b, P.TotalVariation((0, 1), 0.3, where=ones), rho=1.0, iters=30)
    torch.testing.assert_close(a, c, atol=1e-6, rtol=1e-5)


def test_the_gradient_through_a_solve():
    """By the data and by the weight, against finite differences."""
    where = factors("single", (10, 8))
    g = torch.Generator().manual_seed(4)
    b, d, c = (torch.randn(10, 8, dtype=torch.complex64, generator=g) for _ in range(3))
    N = mr.Diagonal(torch.ones(10, 8))

    def loss(b, weight):
        prior = P.TotalVariation((0, 1), weight, where=where)
        x = mr.admm(N, b, prior, rho=1.0, iters=600, cg_iters=30, cg_tol=1e-7)
        return (x * c.conj()).real.sum()

    given, weight = b.clone().requires_grad_(), torch.tensor(0.3, requires_grad=True)
    loss(given, weight).backward()
    h = 1e-2
    along = (loss(b + h * d, 0.3) - loss(b - h * d, 0.3)) / (2 * h)
    found = (given.grad.conj() * d).real.sum()
    assert abs(found - along) < 2e-2 * abs(along) + 1e-3
    along = (loss(b, 0.3 + h) - loss(b, 0.3 - h)) / (2 * h)
    assert abs(weight.grad - along) < 3e-2 * abs(along) + 1e-3


def test_what_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="from 0 to 1"):
        P.L1(1.0, where=torch.tensor([0.5, 2.0]))
    prior = P.TotalVariation((0, 1), 1.0, where=torch.ones(2, 8, 8))
    with pytest.raises(ValueError, match="have one factor"):
        prior.prox(torch.ones(2, 8, 8) + 0j, 1.0)
    prior = P.L1(1.0, where=torch.ones(5, 8))
    with pytest.raises(ValueError, match="do not fit"):
        prior.prox(torch.ones(8, 8) + 0j, 1.0)


def test_edges_of_an_image():
    m = torch.zeros(16, 16)
    m[4:12, 4:12] = 1.0
    each = tools.smooth_where(m, (0, 1), 32 / 512, isotropic=False)
    assert each.shape == (2, 16, 16) and int((~each).sum()) == 32
    assert torch.equal(each, differences(m, (0, 1)) == 0)
    assert tools.smooth_where(m, (0, 1), 0.0).all()
    assert not tools.smooth_where(m, (0, 1), 1.0).any()


def phantom(n=64):
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij")
    parts = torch.zeros(n, n, dtype=torch.long)
    for i, (a, b, r, s) in enumerate(
        [(0, 0, 0.85, 0.7), (0.2, 0.25, 0.25, 0.2), (-0.3, -0.2, 0.2, 0.3)]
    ):
        parts[((y - a) / r) ** 2 + ((x - b) / s) ** 2 < 1] = i + 1
    return parts


def test_edges_of_another_contrast_help():
    """Few noisy lines of an image whose edges a full image of another contrast has."""
    parts = phantom()
    truth = torch.tensor([0.0, 1.0, 0.7, 1.3])[parts] + 0j
    other = torch.tensor([0.0, 0.5, 1.0, 0.2])[parts]
    g = torch.Generator().manual_seed(0)
    mask = (torch.rand(64, 1, generator=g) < 0.3).float()
    mask[28:36] = 1
    A = mr.Sampling(mask, (64, 64)) @ mr.FFT((64, 64), axes=(0, 1))
    y = A(truth)
    y = y + 0.03 * mask * torch.randn(64, 64, dtype=torch.complex64, generator=g)
    where = tools.smooth_where(other, (0, 1), 0.06)

    def error(**how):
        prior = P.TotalVariation((0, 1), 0.02, **how)
        x = mr.admm(A.N, A.H(y), prior, iters=100)
        return float((x - truth).norm() / truth.norm())

    assert error(where=where) < 0.7 * error()


def test_reweighting_is_iteratively_reweighted_least_squares():
    """A line through points, some of them far off, against the same in doubles."""
    g = torch.Generator().manual_seed(1)
    M = torch.randn(40, 3, dtype=torch.complex64, generator=g)
    truth = torch.tensor([1.0, -2.0, 0.5]) + 0j
    y = M @ truth + 0.01 * torch.randn(40, dtype=torch.complex64, generator=g)
    y[::7] += 5.0
    A = _Dense(M)
    fit = tools.reweighted(lambda A, y, x: A.solve(y), A, y, turns=8)
    x, m = None, M.to(torch.complex128)
    w = torch.ones(40, dtype=torch.float64)
    for _ in range(8):
        r = w.sqrt()[:, None]
        x = torch.linalg.lstsq(r * m, r[:, 0] * y).solution
        size = (m @ x - y).abs()
        last, w = w, (2.0 * size.median() / size).clamp(max=1.0)
    assert (fit.x - x).norm() < 1e-4
    assert (fit.weights - last).abs().max() < 1e-3
    assert (fit.x - truth).norm() < 0.05 < (_Dense(M).solve(y) - truth).norm()


class _Dense:
    """A matrix as an operator, which ``Diagonal`` may stand in front of."""

    def __init__(self, m):
        self.m = m

    def __call__(self, x):
        return self.m @ x

    def __rmatmul__(self, d):
        return _Dense(d.weights[:, None] * self.m)

    def solve(self, y):
        return torch.linalg.lstsq(self.m, y).solution


def test_shots_with_motion_lose_their_weight():
    truth = phantom() + 0j
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(6, 8, 8, dtype=torch.complex64, generator=g)
    maps = mr.FFT((6, 64, 64), axes=(1, 2)).H(torch.nn.functional.pad(maps, [28] * 4))
    maps = maps / maps.abs().square().sum(0).sqrt()
    S = mr.Coils(maps, (64, 64))
    A = mr.FFT(S.oshape, axes=(1, 2)) @ S
    y, moved = A(truth), A(torch.roll(truth, (4, 3), (0, 1)))
    bad = torch.zeros(64, dtype=torch.bool)
    bad[5::8] = True  # one shot of eight
    y[:, bad] = moved[:, bad]
    y = y + 0.05 * torch.randn(y.shape, dtype=y.dtype, generator=g)

    def solve(A, y, x):
        return mr.cg(A.N, A.H(y), x0=x, iters=20)

    plain = solve(A, y, None)
    fit = tools.reweighted(solve, A, y, turns=6, limit=1.5, joint_axes=(0, 2))
    assert fit.weights.shape == (1, 64, 1)
    w = fit.weights[0, :, 0]
    assert w[bad].min() < 0.3 and w[bad].mean() < 0.8 and w[~bad].median() == 1
    assert (fit.x - truth).norm() < 0.6 * (plain - truth).norm()


def test_reweighting_takes_a_nonlinear_model():
    """An exponential decay with an echo that is wrong in some voxels."""
    te = torch.arange(1, 9) * 5e-3
    model = mr.SignalModel(lambda x: x[..., :1] * torch.exp(-te * x[..., 1:] * 10))
    g = torch.Generator().manual_seed(2)
    truth = 0.5 + torch.rand(20, 16, 2, generator=g)
    start = torch.ones_like(truth)
    y = model(truth)
    spoiled = torch.rand(y.shape, generator=g) < 0.05
    y = y + 0.5 * spoiled + 1e-3 * torch.randn(y.shape, generator=g)

    def solve(M, y, x):
        return mr.gauss_newton(M, y, start if x is None else x, iters=8)

    fit = tools.reweighted(solve, model, y, turns=8, limit=3.0)
    plain = solve(model, y, None)
    assert (fit.x - truth).norm() < 0.6 * (plain - truth).norm()
