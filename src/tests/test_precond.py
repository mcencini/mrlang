"""Preconditioners: what they hold, against brute force, and what they do to
the solvers: fewer steps, the same solutions and the same gradients."""

import contextlib
import math

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _lattice, _precond, _solvers

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def rel(a, b):
    return float((a - b).norm() / b.norm())


def random(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def spokes(n, count, first=0, samples=None):
    angle = (torch.arange(count) + first) * math.pi * (math.sqrt(5) - 1) / 2
    r = torch.linspace(-n / 2, n / 2, samples or 2 * n)
    return torch.stack([r * angle.cos()[:, None], r * angle.sin()[:, None]], -1)


def smooth_maps(coils, *shape):
    axes = [torch.linspace(-1, 1, n) for n in shape]
    y, x = torch.meshgrid(*axes, indexing="ij")
    out = []
    for c in range(coils):
        a = 2 * math.pi * c / coils
        far = (y - math.sin(a)) ** 2 + (x - math.cos(a)) ** 2
        out.append(torch.exp(-far / 1.2 + 1j * (a + y * math.cos(a))))
    maps = torch.stack(out)
    return maps / maps.abs().square().sum(0).sqrt()


def disc(n):
    r = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(r, r, indexing="ij")
    out = (y**2 + x**2 < 0.7).float() - 0.5 * ((y - 0.2) ** 2 + x**2 < 0.1).float()
    return out.to(torch.complex64)


def points(*shape):
    g = torch.Generator().manual_seed(3)
    return (torch.rand(*shape, 20, 2, generator=g) - 0.5) * 5


def stack_of_stars():
    kz = torch.arange(4).repeat_interleave(3) - 2.0
    plane = points(3).repeat(4, 1, 1)
    return torch.cat([plane, kz[:, None, None].expand(12, 20, 1)], -1)


def turned(*shape):
    """What gradients across the slices do to the samples of each."""
    return torch.exp(1j * random(*shape, seed=4).real)


MAPS = random(3, 6, 5)
B, B2 = random(2, 5, seed=1).real, random(2, 4, seed=2)
GRIDDED = torch.stack(
    [torch.arange(60).reshape(5, 12) % 6, torch.arange(60).reshape(5, 12) ** 2 % 5], -1
)
ENCODINGS = {
    "radial": lambda: mr.Sense(MAPS, traj=points(3)),
    "one coil": lambda: mr.NUFFT(points(3), (6, 5)),
    "weights": lambda: mr.Sense(MAPS, traj=points(3), weights=torch.rand(3, 20)),
    "frames": lambda: mr.Sense(MAPS, (2, 6, 5), mask=torch.eye(6)[:, :5]),
    "basis": lambda: mr.Sense(MAPS, traj=points(5), basis=B),
    "complex basis": lambda: mr.Sense(MAPS, traj=points(4), basis=B2),
    "gridded basis": lambda: mr.Sense(MAPS, positions=GRIDDED, basis=B),
    "mask basis": lambda: mr.Sense(MAPS, mask=torch.rand(5, 6, 5) < 0.3, basis=B),
    "items": lambda: mr.Sense(MAPS, traj=points(2, 3), basis=(None, None)),
    "items basis": lambda: mr.Sense(MAPS, traj=points(5, 3), basis=(B, None)),
    "two bases": lambda: mr.Sense(MAPS, traj=points(5, 4), basis=(B, B2)),
    "stack": lambda: mr.Sense(random(3, 4, 6, 5), traj=stack_of_stars()),
    "3-D": lambda: mr.Sense(random(3, 4, 6, 5), traj=stack_of_stars(), stack=False),
    "slices": lambda: mr.Sense(
        random(3, 4, 6, 5), traj=points(3), slice_phase=turned(3, 3, 20), sets=True
    ),
    "slices, basis": lambda: mr.Sense(
        random(3, 4, 6, 5),
        traj=points(4),
        slice_phase=turned(3, 4, 20),
        sets=True,
        basis=B2,
    ),
    "slices, one coil": lambda: mr.Sense(
        random(3, 1, 6, 5), traj=points(3), slice_phase=turned(3, 3, 20), sets=True
    ),
}


@pytest.mark.parametrize("name", ENCODINGS)
def test_it_is_the_inverse_of_the_nearest_circulant(name):
    """F A^H A F^H, written out, with all but its diagonal (or for coupled
    coefficients its diagonal blocks) dropped, plus lam, inverted."""
    torch.manual_seed(0)
    A = ENCODINGS[name]()
    M = mr.Circulant(A, floor=1e-6)
    lam = 0.05 * M.largest
    op = M.inverse(lam)
    count = math.prod(A.ishape)
    rank = len(A.ishape)
    voxels = math.prod(A.ishape[rank - M.ndim :])
    F = mr.FFT(A.ishape, axes=tuple(range(rank - M.ndim, rank)))
    eye = torch.eye(count, dtype=torch.complex64).reshape(count, *A.ishape)
    full = torch.stack([F(A.N(F.H(e))) for e in eye]).reshape(count, count).T
    at = torch.arange(count) % voxels
    kept = torch.where(at[:, None] == at, full, 0) + lam * torch.eye(count)
    want = torch.linalg.inv(kept.to(torch.complex128)).to(torch.complex64)
    got = torch.stack([F(op(F.H(e))) for e in eye]).reshape(count, count).T
    assert float((got - want).abs().max() / want.abs().max()) < 1e-5


def problem(name, device, n=48):
    maps = smooth_maps(6, n, n).to(device)
    if name == "radial":
        A, x = mr.Sense(maps, traj=spokes(n, 24).to(device)), disc(n)
    else:
        traj = torch.stack([spokes(n, 4, 4 * t) for t in range(12)]).to(device)
        t = torch.linspace(0, 1, 12)
        basis = torch.linalg.qr(torch.stack([t**0, t, t**2], 1))[0].T.contiguous()
        A = mr.Sense(maps, traj=traj, basis=basis.to(device))
        x = torch.stack([disc(n), 0.3 * disc(n).flip(0), 0.1 * disc(n)])
    b = A.H(A(x.to(device)))
    return A, b, float(mr.max_eig(A.N, b))


@pytest.mark.parametrize("name", ["radial", "basis"])
def test_cg_reaches_the_same_solution_in_fewer_steps(name, device):
    A, b, top = problem(name, device)
    lam, M = 1e-3 * top, mr.Circulant(A)
    exact = mr.cg(A.N, b, lam=lam, iters=2000, tol=1e-7, precond=M)
    assert rel(mr.cg(A.N, b, lam=lam, iters=2000, tol=1e-7), exact) < 1e-3
    plain = rel(mr.cg(A.N, b, lam=lam, iters=20, tol=0.0), exact)
    # 12 spokes per coefficient are close to enough, and leave less to gain.
    gain = 8 if name == "radial" else 2.5
    x = mr.cg(A.N, b, lam=lam, iters=20, tol=0.0, precond=M)
    assert rel(x, exact) < plain / gain
    # The C++ loop against the Python one, and against a fixed operator.
    x = mr.cg(A.N, b, lam=lam, iters=8, tol=0.0, precond=M)
    bound = M._bind((), b)
    assert rel(_solvers._cg_in_python(A.N, b, lam, None, 8, 0.0, 5, bound), x) < 1e-4
    assert rel(mr.cg(A.N, b, lam=lam, iters=8, tol=0.0, precond=M.inverse(lam)), x) == 0


def test_cg_stops_at_the_tolerance_of_the_residual(device):
    A, b, top = problem("radial", device)
    lam, M = 1e-3 * top, mr.Circulant(A)
    for tol in (1e-2, 1e-4):
        x = mr.cg(A.N, b, lam=lam, iters=500, tol=tol, check=1, precond=M)
        assert 0.02 * tol < rel(A.N(x) + lam * x, b) < 1.5 * tol


def test_weights_that_are_set_later_are_not_read_as_a_pattern():
    """Before the first ``set`` they are what the memory held, which may be regular."""
    W, F = torch.zeros(16, 16), mr.FFT((16, 16), axes=(0, 1), centred=True)
    W[::2] = 1.0
    D = mr.Diagonal(W, F.ishape)
    assert _lattice._pattern(D) is not None
    A, b, top = problem("radial", "cpu")
    used = _precond.bind(mr.Circulant(A), (), b)
    seen = [f for f in used.op._factors() if isinstance(f, mr.Diagonal)]
    assert seen and all(_lattice._pattern(f) is None for f in seen)


@pytest.mark.parametrize("name", ["radial", "basis"])
def test_two_inner_steps_do_for_admm(name, device):
    """What ADMM makes of 2 preconditioned steps is what it makes of a linear
    solve to convergence; 2 plain steps are further from it."""
    A, b, top = problem(name, device)
    M, size = mr.Circulant(A), float(b.abs().max())
    priors = [mr.priors.TotalVariation((-2, -1), 1e-3 * size)]
    how = {"rho": 0.01 * top, "iters": 30}
    exact = mr.admm(A.N, b, priors, cg_iters=60, cg_tol=1e-7, precond=M, **how)
    plain = rel(mr.admm(A.N, b, priors, cg_iters=2, **how), exact)
    assert rel(mr.admm(A.N, b, priors, precond=M, **how), exact) < plain / 5
    # With enough iterations it does not matter how the solves were done.
    how["iters"] = 600
    want = mr.admm(A.N, b, priors, cg_iters=30, **how)
    assert rel(mr.admm(A.N, b, priors, precond=M, **how), want) < 1e-3


@pytest.mark.parametrize("dynamic", [False, True])
def test_admm_in_cpp_follows_rho_as_the_python_loop_does(dynamic, device, monkeypatch):
    A, b, top = problem("radial", device)
    size = float(b.abs().max())
    priors = [
        mr.priors.TotalVariation((-2, -1), 1e-3 * size),
        mr.priors.L1(1e-4 * size),
    ]
    how = {"rho": 0.05 * top, "iters": 15, "dynamic_rho": dynamic}
    M = mr.Circulant(A)
    x = mr.admm(A.N, b, priors, precond=M, **how)
    monkeypatch.setattr(_solvers._native, "library", lambda *_: None)
    assert rel(mr.admm(A.N, b, priors, precond=M, **how), x) < 1e-3


class Smooth(mr.priors.L2):
    """The squared norm of the image's differences.  Total variation will not
    do for comparing gradients: where a difference sits at the threshold its
    derivative jumps, and one such voxel, which rounding decides, moved the
    gradient by up to 3 % from run to run of the same solve."""

    def transform(self, shape):
        return mr.Gradient(shape)


def test_gradients_are_those_of_the_solution(device):
    """Implicit rules with the preconditioned solve: the same as those of a
    long solve without."""
    A, b, top = problem("radial", device)
    M, goal = mr.Circulant(A), random(48, 48).to(device)

    def grads(solve):
        rhs = b.clone().requires_grad_()
        lam = torch.tensor(1e-2, device=device, requires_grad=True)
        (solve(rhs, lam) * goal.conj()).real.sum().backward()
        return rhs.grad, lam.grad

    def cg(precond, iters):
        return lambda rhs, lam: mr.cg(
            A.N, rhs, lam=lam * top, iters=iters, tol=1e-7, precond=precond
        )

    for got, want in zip(grads(cg(M, 60)), grads(cg(None, 1000)), strict=True):
        assert rel(got, want) < 1e-3

    def admm(precond, cg_iters):
        def solve(rhs, w):
            prior = Smooth(w * top)
            return mr.admm(
                A.N,
                rhs,
                prior,
                rho=0.05 * top,
                iters=400,
                cg_iters=cg_iters,
                precond=precond,
            )

        return solve

    for got, want in zip(grads(admm(M, 4)), grads(admm(None, 30)), strict=True):
        assert rel(got, want) < 1e-3


def test_forward_derivative(device):
    A, b, top = problem("radial", device)
    M, db = mr.Circulant(A), random(48, 48).to(device)
    how = {"lam": 1e-2 * top, "iters": 100, "tol": 1e-7, "precond": M}
    with fwAD.dual_level():
        tangent = fwAD.unpack_dual(mr.cg(A.N, fwAD.make_dual(b, db), **how)).tangent
    assert rel(tangent, mr.cg(A.N, db, **how)) < 1e-4


def test_unrolled_admm_block(device):
    A, b, top = problem("radial", device)
    M, size = mr.Circulant(A), float(b.abs().max())
    prior = mr.priors.TotalVariation((-2, -1), 1e-3 * size)
    how = {"rho": 0.05 * top, "precond": M}
    block = mr.ADMMBlock(prior, **how)
    state = block.start(A.N, b)
    for _ in range(6):
        state = block(state, A.N)
    assert rel(state.x, mr.admm(A.N, b, prior, iters=6, cg_drop=0, **how)) < 1e-3


def layers(blocks, normal, b):
    state = blocks[0].start(normal, b)
    for block in blocks:
        state = block(state, normal)
    return state


@pytest.mark.parametrize("kind", ["radial", "basis"])
def test_admm_blocks_make_it_themselves(device, kind):
    """Layers with a learned rho each: the images and gradients of exact solves,
    which ten plain steps do not reach."""
    A, b, top = problem(kind, device, 72)
    N, b = (1 / top) * A.N, b / top
    prior = mr.priors.TotalVariation((-2, -1), 1e-3 * float(b.abs().max()))

    def run(**how):
        blocks = [mr.ADMMBlock(prior, rho=r, **how) for r in (0.5, 0.2, 1.0, 0.5)]
        for block in blocks:
            block.rho.requires_grad_()
        state = layers(blocks, N, b)
        state.x.abs().square().sum().backward()
        return state, torch.stack([block.rho.grad for block in blocks])

    state, by_rho = run()
    assert isinstance(state.linear.precond, _precond._Bound)
    exact, want = run(precond=None, cg_iters=200, cg_tol=1e-7)
    assert exact.linear.precond is None
    assert rel(state.x.detach(), exact.x.detach()) < 5e-3
    assert rel(by_rho, want) < 2e-2
    # The part without rho is made once, and the inverse is the state's own.
    again = run()[0].linear.precond
    assert again.c is state.linear.precond.c
    assert again.weights is not state.linear.precond.weights
    assert not again.c.once
    taken = again.weights.nbytes + again.spectrum.nbytes
    assert taken <= _precond.held(N, b, once=False) <= 2 * taken


def test_blocks_without_one(device):
    """Where it does not pay, or its memory is given away."""
    from mrlang._keeping import Keeping

    prior = mr.priors.L2(0.1)

    def made(normal, b, block=None):
        return (block or mr.ADMMBlock(prior)).start(normal, b).linear.precond

    A, b, _ = problem("radial", device, 72)
    assert made(A.N, b) is not None
    assert made(A.N, b, mr.ADMMBlock(prior, precond=None)) is None
    assert made(A.N, b, mr.ADMMBlock(prior).settled()) is None
    with Keeping(1, b.nbytes).active():
        assert made(A.N, b) is None
    grid = mr.Coils(smooth_maps(4, 96, 96).to(device), (96, 96))
    grid = mr.FFT((4, 96, 96), axes=(-2, -1)) @ grid
    assert made(grid.N, random(96, 96).to(device)) is None
    small = ENCODINGS["radial"]()
    assert made(small.N, random(6, 5)) is None
    with pytest.raises(ValueError, match="auto"):
        mr.ADMMBlock(prior, precond="none")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("real", [False, True])
def test_every_frequency_of_a_large_image_is_inverted(device, real):
    """256 x 256 matrices, some of them singular, where a batched eigenvalue
    solver runs out of workspace on a card, and none is left out."""
    from mrlang._precond import _Bound, _upper

    k, count = 4, 256 * 256
    g = torch.Generator().manual_seed(2)
    a = torch.randn(count, k, k, dtype=torch.complex64, generator=g)
    a = a.real.contiguous() if real else a
    a[::7, 1:] = 0  # one direction sampled
    a[::1001] = 0  # nothing sampled
    Q = a.mH @ a
    i, j = _upper(k, "cpu")
    flat, out = Q[:, i, j].T.to(device), torch.empty_like(Q[:, i, j].T).to(device)
    least = 1e-4 * float(Q.diagonal(dim1=1, dim2=2).real.max())
    bound = object.__new__(_Bound)
    bound.c = type("Image", (), {"shape": (k, 256, 256)})
    bound._invert(flat, out, None, 0.1, least)
    eye = torch.eye(k, dtype=torch.float64)
    want = torch.linalg.inv(
        Q.to(eye.dtype if real else torch.complex128) + (0.1 + least) * eye
    )
    want = want[:, i, j].T
    assert (out.cpu() - want).abs().max() < 1e-4 * want.abs().max()
    # A matrix that rounding left short of positive.
    flat[:, 5] = 0
    flat[0, 5] = -1.0
    bound._invert(flat, out, None, 0.0, least)
    assert out.isfinite().all() and float(out[0, 5].real) > 0


def test_what_it_refuses():
    A = ENCODINGS["radial"]()
    b = torch.ones(6, 5, dtype=torch.complex64)
    with pytest.raises(TypeError, match="Circulant"):
        mr.cg(A.N, b, precond=torch.ones(6, 5))
    with pytest.raises(ValueError, match="images of"):
        mr.cg(ENCODINGS["basis"]().N, b.expand(2, 6, 5), precond=mr.Circulant(A))
    with pytest.raises(ValueError, match="itself"):
        mr.cg(A.N, b, precond=A)
    with pytest.raises(ValueError, match="no transform"):
        mr.Circulant(mr.Coils(MAPS, (6, 5)))


def fingerprinting(device, n=32):
    """An undersampled radial fit of T1, T2 and a complex amplitude."""
    frames, r = 40, torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(r, r, indexing="ij")
    flips = 10 + 40 * torch.sin(torch.arange(frames) * math.pi / 20).abs()
    seq = mr.MRF(flips, TR=12.0, TI=20.0)
    t1, t2 = torch.linspace(300, 2500, 60), torch.linspace(20, 200, 60)
    grid = seq.operator((60, 60), "T1", "T2")
    series = grid(
        grid.initial(1.0, T1=t1[:, None].expand(60, 60), T2=t2.expand(60, 60))
    )
    basis = torch.linalg.svd(series.flatten(1).real, full_matrices=False)[0][:, :4].T
    M = seq.operator((n, n), "T1", "T2", basis=basis.contiguous())
    traj = torch.stack([spokes(n, 3, 3 * t) for t in range(frames)])
    E = mr.Sense(smooth_maps(6, n, n), traj=traj, basis=basis.contiguous())
    amplitude = disc(n) * torch.exp(1j * x)
    true = M.initial(amplitude, T1=900 + 500 * x, T2=60 + 30 * y)
    data = E(M(true))
    return E, M, true, data


def test_the_circulant_around_a_signal_model():
    """Fewer steps for the linear solve near the solution, the same step."""
    E, M, x, _ = fingerprinting("cpu")
    C, J = mr.Circulant(E), M.linearize(x)
    normal = J.H @ E.N @ J
    rhs = J.H(random(4, 32, 32))
    lam = 1e-3 * float(mr.max_eig(normal, rhs))
    P = C._around(J, lam)
    exact = mr.cg(normal, rhs, lam=lam, iters=3000, tol=1e-7)
    assert (
        rel(mr.cg(normal, rhs, lam=lam, iters=400, tol=1e-7, precond=P), exact) < 1e-3
    )
    plain = rel(mr.cg(normal, rhs, lam=lam, iters=25, tol=0.0), exact)
    assert (
        rel(mr.cg(normal, rhs, lam=lam, iters=25, tol=0.0, precond=P), exact)
        < plain / 5
    )
    # Symmetric and positive, for the real inner product.
    a, b = J.H(random(4, 32, 32, seed=5)), J.H(random(4, 32, 32, seed=6))
    dot = lambda u, v: float((u.conj() * v).real.sum())  # noqa: E731
    assert abs(dot(P(a), b) - dot(a, P(b))) < 1e-4 * abs(dot(P(a), a))
    assert dot(P(a), a) > 0
    # The encoding in front of the derivative, as the gradients have it.
    assert rel((C._around(E @ J, lam))(a), P(a)) < 1e-6


def test_orthonormal_columns():
    from mrlang._precond import _orthonormal

    for real in (2, 3):  # with and without a complex amplitude
        w = random(5, 3, 4, 6)
        S, R = _orthonormal(w, real, 1e-9)
        u = torch.einsum("mp...,pq...->mq...", w, S).flatten(2)
        parts = list(u[:, :real].unbind(1))
        if real == 2:
            parts += [u[:, 2], 1j * u[:, 2]]
        columns = torch.stack(parts, 1)
        gram = torch.einsum("mpv,mqv->pqv", columns.conj(), columns).real
        eye = torch.eye(len(parts))[..., None].expand_as(gram)
        assert float((gram - eye).abs().max()) < 1e-3
        assert abs(float(R.diagonal().real.sum()) - 1) < 1e-6


def test_gauss_newton_and_irgnm_take_it():
    E, M, true, y = fingerprinting("cpu")
    C, x0 = mr.Circulant(E), M.initial(1.0, T1=1000.0, T2=80.0)

    def misfit(x):
        return float((E(M(x)) - y).norm() / y.norm())

    how = {"iters": 12, "cg_iters": 8}
    plain = misfit(mr.gauss_newton(E @ M, y, x0, **how))
    assert misfit(mr.gauss_newton(E @ M, y, x0, precond=C, **how)) < plain / 2
    how = {"iters": 12, "cg_iters": 8, "alpha": 1.0}
    plain = misfit(mr.irgnm(E @ M, y, x0, **how))
    assert misfit(mr.irgnm(E @ M, y, x0, precond=C, **how)) < plain
    with pytest.raises(ValueError, match="inner"):
        mr.IRGNMBlock(inner=lambda N, b: b, precond=C)


def test_gradients_of_a_fit():
    E, M, true, y = fingerprinting("cpu")
    C, goal = mr.Circulant(E), random(3, 32, 32)

    def gradient(cg_iters, precond):
        data = y.clone().requires_grad_()
        how = {"iters": 1, "cg_iters": cg_iters, "lam": 1e-1, "precond": precond}
        x = mr.gauss_newton(E @ M, data, true, **how)
        (x * goal.conj()).real.sum().backward()
        return data.grad

    assert rel(gradient(150, C), gradient(2000, None)) < 1e-2


def test_coils_kept_as_kernels():
    """The preconditioner makes a coil's map when it reads it, and is the one
    that full maps give, also with a basis and a scale."""
    g = torch.Generator().manual_seed(5)
    n = (16, 18)
    k = torch.randn(3, 5, 5, dtype=torch.complex64, generator=g)
    scale = 1 / mr.kernels_to_maps(k, n, oversampling=2.0).norm(dim=0)
    basis = torch.linalg.qr(torch.randn(6, 2, generator=g))[0].T.contiguous()
    traj = (torch.rand(6, 100, 2, generator=g) - 0.5) * 16
    kept = mr.CoilKernels(k, (2, *n), oversampling=2.0, scale=scale)
    full = mr.kernels_to_maps(k, n, oversampling=2.0, scale=scale)
    b = torch.randn(2, *n, dtype=torch.complex64, generator=g)
    x = []
    for maps in (kept, full):
        A = mr.Sense(maps, (2, *n), traj=traj, basis=basis)
        x.append(mr.cg(A.N, b, lam=0.1, iters=4, precond=mr.Circulant(A)))
    assert (x[0] - x[1]).norm() <= 1e-4 * x[1].norm()


def test_the_symbol_of_differences():
    """Written down for them, against the answer to one voxel."""
    for axes, scales in (((-1, -2), None), ((0, -1), (0.5, 2.0))):
        g = mr.Gradient((3, 7, 8), axes, scales)
        plain = g.H @ g if g.scaled else g.N
        got = _precond._symbol(g, g.ishape, 2, "cpu")
        x = torch.zeros(g.ishape, dtype=torch.complex64)
        x[1, 3, 4] = 1.0
        y = torch.fft.fft2(torch.fft.ifftshift(plain(x)[1])).real
        assert rel(got, torch.fft.fftshift(y)) < 1e-5


def test_the_correlation_of_smooth_maps_on_a_coarser_grid():
    """Which serves one solve; of rough maps it is taken in full."""
    A, _, _ = problem("radial", "cpu", 64)
    got, want = _precond.Circulant._of_normal(A.N), mr.Circulant(A)
    assert not torch.equal(got.spectrum, want.spectrum)
    assert rel(got.spectrum, want.spectrum) < 5e-3
    A = mr.Sense(random(3, 32, 32), traj=points(3))
    got, want = _precond.Circulant._of_normal(A.N), mr.Circulant(A)
    assert torch.equal(got.spectrum, want.spectrum)


CHOSEN = [
    "radial",
    "one coil",
    "weights",
    "basis",
    "complex basis",
    "mask basis",
    "3-D",
    "items",
    "items basis",
    "two bases",
    "slices",
    "slices, basis",
    "slices, one coil",
]


@pytest.mark.parametrize("name", CHOSEN)
@pytest.mark.parametrize("sets", [False, True])
def test_admm_makes_it_from_the_normal_operator(name, sets, monkeypatch):
    """Also of one that is split into frequency sets."""
    monkeypatch.setattr(_precond, "_SMALL", 0)
    with mr.memory(budget=1 << 10) if sets else contextlib.nullcontext():
        A = ENCODINGS[name]()
        N = A.N
    like = torch.zeros(A.ishape, dtype=torch.complex64)
    got, want = _precond.chosen(N, like, "cpu", 30), mr.Circulant(A)
    assert got.once and got.coupled == want.coupled
    assert float((got.spectrum - want.spectrum).abs().max()) < 1e-5 * want.largest
    assert _precond.chosen(N, like, "cpu", 3) is None  # too few iterations


@pytest.mark.parametrize("rank", [1, 2])
def test_admm_makes_it_of_two_transforms_too(rank, monkeypatch):
    """In 3-D ``A^H A`` can be a NUFFT and its adjoint, with no Toeplitz function."""
    n, g = 16, torch.Generator().manual_seed(3)
    way = torch.nn.functional.normalize(
        torch.randn(rank * 80, 1, 3, generator=g), dim=2
    )
    traj = torch.linspace(-n / 2, n / 2, 2 * n)[:, None] * way
    how = {}
    if rank > 1:
        traj = traj.unflatten(0, (rank, 80))
        how["basis"] = torch.linalg.qr(random(rank, rank, seed=1))[0]
    maps, found = random(3, n, n, n) / 4 + 1, []
    for grids in (False, True):
        monkeypatch.setattr(mr.NUFFT, "_grids", lambda self, grids=grids: grids)
        N = mr.Sense(maps, traj=traj, **how).N
        same = [isinstance(f, mr.NUFFT) for f in N._factors()]
        assert any(same) == grids
        like = torch.zeros(N.ishape, dtype=torch.complex64)
        found.append(_precond.chosen(N, like, "cpu", 30))
    want, got = found
    # The transform is good to 1e-3.
    assert float((got.spectrum - want.spectrum).abs().max()) < 5e-3 * want.largest


@pytest.mark.parametrize("name", ["frames", "segments"])
def test_admm_makes_none_where_it_does_not_help_or_fit(name, monkeypatch):
    monkeypatch.setattr(_precond, "_SMALL", 0)
    A = ENCODINGS.get(name, ENCODINGS["radial"])()
    if name == "segments":  # phases in the image: no shift leaves it as it is
        A = mr.Segmented(A, random(2, 1, 20), random(2, 6, 5))
    like = torch.zeros(A.ishape, dtype=torch.complex64)
    assert _precond.chosen(A.N, like, "cpu", 30) is None


@pytest.mark.parametrize("name, weight", [("radial", 5e-3), ("basis", 8e-3)])
def test_the_one_admm_makes_leaves_the_solution(name, weight, device):
    """And its gradient, which jumps where a wavelet coefficient reaches or leaves the
    threshold.  With a weight of 3e-3 the radial problem lies at such a jump: data that
    differ by 1e-5 of their size, or another number of threads, moved the gradient by
    4.3 %.  So the problem is held to have none nearby."""
    A, b, top = problem(name, device, 64)
    A, b, W = (1 / top) * A.N, b / top, random(*A.ishape, seed=5).to(device)

    def solved(b, precond):
        given = b.clone().requires_grad_()
        # Total variation's gradient takes thousands of iterations.
        prior = mr.priors.Wavelet((-2, -1), weight, randshift=False)
        x = mr.admm(A, given, prior, iters=200, precond=precond)
        (x.conj() * W).sum().real.backward()
        return x.detach(), given.grad

    want = solved(b, None)
    noise = random(*A.ishape, seed=9).to(device)
    near = solved(b + 1e-5 * b.norm() / noise.norm() * noise, None)
    assert rel(near[1], want[1]) < 5e-3, "the problem lies at a jump of the gradient"
    for one, other in zip(solved(b, "auto"), want, strict=True):
        assert rel(one, other) < 5e-3
    made = _precond.chosen(A, b, device, 30)
    assert made is not None and made.once


def test_a_training_step_counts_what_its_blocks_make(monkeypatch):
    """Of the memory that is given to an unrolled network."""
    from mrlang._keeping import Keeping

    monkeypatch.setattr(_precond, "_SMALL", 0)
    A = ENCODINGS[CHOSEN[0]]()
    b = torch.zeros(A.ishape, dtype=torch.complex64)
    block = mr.ADMMBlock(mr.priors.L1(0.1))
    size = _precond.held(A.N, b, once=False)
    assert size > 0
    for memory, made in ((8 * size, True), (8 * size - 8, False)):
        plan = Keeping(4, memory)
        with plan.active():
            state = block.start(A.N, b)
        assert (state.linear.precond is not None) == made
        assert plan.memory == memory - made * size


def test_a_spent_spectrum_is_not_read_again(monkeypatch):
    monkeypatch.setattr(_precond, "_SMALL", 0)
    A, b, top = problem("radial", torch.device("cpu"))
    M = _precond.chosen(A.N, b, b.device)
    assert M.once
    mr.cg(A.N, b, lam=0.01 * top, iters=3, precond=M)
    with pytest.raises(RuntimeError, match="one linear system"):
        mr.cg(A.N, b, lam=0.01 * top, iters=3, precond=M)


@pytest.mark.parametrize(
    "how, made",
    [({}, True), ({"cg_iters": 5}, True), ({"cg_iters": 5, "cg_tol": 0.0}, False)],
)
def test_layers_with_a_fixed_number_of_steps_make_no_preconditioner(
    how, made, monkeypatch
):
    monkeypatch.setattr(_precond, "_SMALL", 0)
    A, b, _ = problem("radial", torch.device("cpu"))
    N = A.N
    mr.Unrolled(mr.ADMMBlock(mr.priors.L1(0.01), rho=0.5, **how), 2)(N, b)
    assert any("circulant" in k for k in N._kept if isinstance(k, tuple)) == made
