"""Solvers on a stack of images (frames, repetitions) with the encoding of one:
the problem of the stack, and not of its first image."""

import mrlang as mr
import pytest
import torch


@pytest.fixture(autouse=True)
def single_precision(monkeypatch):
    """Two ways to one image are compared to more digits than halves have."""
    monkeypatch.setenv("MRLANG_HALVES", "0")


P = mr.priors
FRAMES = 3


def _problem(pattern="random", shape=(8, 16, 12)):
    g = torch.Generator().manual_seed(7)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(8, 16, 1, generator=g) < 0.6).float()
    if pattern == "regular":
        mask = torch.zeros(8, 16, 1)
        mask[::2, 4::2] = 1
    A = mr.Sense(maps, mask=mask)
    x = torch.randn(FRAMES, *shape, dtype=torch.complex64, generator=g)
    x *= torch.tensor([1.0, 3.0, 0.2])[:, None, None, None]
    return A, x, A.H(A(x))


SOLVERS = {
    "fista": lambda N, b: mr.fista(N, b, P.L1(0.01), step=0.9, iters=8),
    "fista, step found": lambda N, b: mr.fista(N, b, P.L1(0.01), iters=60),
    "admm": lambda N, b: mr.admm(N, b, P.L1(0.01), rho=0.5, iters=8, cg_iters=30),
    "admm, differences": lambda N, b: mr.admm(
        N, b, P.TotalVariation((-2, -1), 0.01), rho=0.5, iters=8, cg_iters=30
    ),
    "pridu": lambda N, b: mr.pridu(N, b, P.L1(0.01), iters=300),
}


def _far(got, want):
    return (got - want).norm() / want.norm()


@pytest.mark.parametrize("pattern", ["random", "regular"])
@pytest.mark.parametrize("name", SOLVERS)
def test_a_stack_is_solved_as_its_images_are(name, pattern):
    A, _, b = _problem(pattern)
    solve = SOLVERS[name]
    got = solve(A.N, b)
    limit = 1e-2 if name in ("fista, step found", "pridu") else 1e-3
    for one, image in zip(b, got, strict=True):
        assert _far(image, solve(A.N, one)) < limit


@pytest.mark.parametrize("pattern", ["random", "regular"])
@pytest.mark.parametrize("start", [False, True])
def test_conjugate_gradients_take_every_image_by_itself(pattern, start):
    A, x, b = _problem(pattern)
    x0 = 0.5 * x if start else None
    got = mr.cg(A.N, b[None], lam=0.05, x0=x0, iters=7)
    assert got.shape == (1, *b.shape)
    for i in range(FRAMES):
        at = None if x0 is None else x0[i]
        assert torch.equal(got[0, i], mr.cg(A.N, b[i], lam=0.05, x0=at, iters=7))


def test_with_a_preconditioner():
    A, _, b = _problem()
    got = mr.cg(A.N, b, lam=0.05, iters=60, precond=mr.Circulant(A))
    assert _far(got, mr.cg(A.N, b, lam=0.05, iters=60)) < 1e-4


def test_the_gradient_of_a_stack():
    A, _, b = _problem()
    b.requires_grad_()
    w = torch.randn(b.shape, dtype=torch.complex64)
    got, one = (
        torch.autograd.grad((v * w[: len(v)].conj()).real.sum(), b)[0]
        for v in (
            mr.cg(A.N, b, lam=0.1, iters=40),
            mr.cg(A.N, b[0], lam=0.1, iters=40)[None],
        )
    )
    assert _far(got[0], one[0]) < 1e-4 and got[1].any()


def test_the_largest_eigenvalue_is_that_of_one():
    A, _, b = _problem()
    assert mr.max_eig(A.N, b) == pytest.approx(mr.max_eig(A.N, b[0]), rel=0.03)


def test_images_of_another_size_are_refused():
    """The same number of voxels in another order of the axes is another size."""
    A, _, b = _problem()
    solvers = (mr.cg, lambda N, b: mr.fista(N, b, P.L1(0.1), step=0.5), mr.max_eig)
    solvers = (*solvers, lambda N, b: mr.admm(N, b, P.L1(0.1)))
    for solve in solvers:
        for image in (b[..., :-1], b[0].permute(2, 1, 0), b[0].flatten()):
            with pytest.raises(ValueError, match="takes images of"):
                solve(A.N, image)


@pytest.mark.parametrize("name", ["fista", "admm"])
def test_the_gradient_of_the_maps_sees_every_image(name):
    A, x, b = _problem()
    grads = []
    for stacked in (True, False):
        maps = torch.ones(4, 8, 16, 12, dtype=torch.complex64).mul_(0.5)
        N = mr.Sense(maps.requires_grad_(), mask=torch.ones(8, 16, 1)).N

        def solve(b, N=N):
            if name == "fista":
                return mr.fista(N, b, P.L2(0.1), step=0.9, iters=100)
            return mr.admm(N, b, P.L2(0.1), rho=0.5, iters=40, cg_iters=30)

        out = solve(b) if stacked else torch.stack([solve(one) for one in b])
        grads.append(torch.autograd.grad((out * x.conj()).real.sum(), maps)[0])
    assert _far(*grads) < 1e-4


TIED = {
    "groups over the frames": P.L1(0.05, joint_axes=(0,)),
    "differences between the frames": P.TotalVariation((0, -1), 0.05),
    "the same, from the back": P.TotalVariation((-4, -1), 0.05),
}


@pytest.mark.parametrize("name", TIED)
def test_a_prior_over_the_frames_sees_all_of_them(name):
    A, _, b = _problem()
    assert mr._places.images(A.N, [TIED[name]], b) is None
    how = {"rho": 0.5, "iters": 10, "cg_iters": 30}
    got = mr.admm(A.N, b, TIED[name], **how)
    want = mr.admm(lambda x: torch.stack([A.N(v) for v in x]), b, TIED[name], **how)
    assert _far(got, want) < 1e-4
    alone = torch.stack([mr.admm(A.N, v, P.L1(0.05), **how) for v in b])
    assert _far(got, alone) > 1e-3


@pytest.mark.parametrize("places", ["0", "3"])
@pytest.mark.parametrize("solver", ["cg", "fista", "admm"])
def test_the_frames_share_the_maps(solver, places, monkeypatch):
    """A few places at a time or all: the images, starts and random shifts of
    every frame are those of its own solve."""
    A, x, b = _problem("regular")
    monkeypatch.setenv("MRLANG_PLACES", places)

    def solve(b, x0):
        if solver == "cg":
            return mr.cg(A.N, b, lam=0.05, x0=x0, iters=7)
        prior = P.Wavelet((-3, -2), 0.02)
        if solver == "fista":
            return mr.fista(A.N, b, prior, x0=x0, step=0.9, iters=7, tol=1e-9)
        return mr.admm(A.N, b, prior, x0=x0, rho=0.5, iters=4, cg_iters=5)

    seen = []
    run = mr._each.solve

    def watched(parts, solver, make, stack, *rest):
        seen.append((parts.size, parts.count, len(stack)))
        return run(parts, solver, make, stack, *rest)

    monkeypatch.setattr(mr._each, "solve", watched)
    got = solve(b, 0.5 * x)
    # 12 places, 3 at a time, once for all the frames.
    assert seen == ([(3, 12, len(b))] if places == "3" else [])
    want = torch.stack([solve(one, 0.5 * at) for one, at in zip(b, x, strict=True)])
    assert _far(got, want) < 1e-5
