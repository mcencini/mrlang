"""What an operator holds is freed when it is dropped, without the garbage
collector: nothing an operator keeps leads back to it."""

import contextlib
import copy
import gc
import weakref

import mrlang as mr
import pytest
import torch
from mrlang._apply import Plan
from mrlang._linop import LinearOperator, _Compose, adjoint_pair, bare, same
from mrlang._runtime import rigid_library
from mrlang._stream import Split
from mrlang._wavelet import AnyWavelet
from test_algebra import DEVICES, cplx
from test_native_gauss_newton import fit

COILS, N = 4, 16


def maps(device, *shape):
    return cplx(COILS, *(shape or (N, N)), seed=1).to(device)


def mask(device, *shape):
    return (torch.rand(*(shape or (N, N))) > 0.5).float().to(device)


def spokes(device, ndim=2, frames=()):
    generator = torch.Generator().manual_seed(3)
    k = torch.rand((*frames, 60, ndim), generator=generator) * N - N / 2
    return k.to(device)


def on_grid(device):
    return torch.randint(0, N, (40, 2), device=device)


def function(device):
    w = cplx(N, N, seed=4).to(device)
    return mr.TorchOp(lambda x: w * x, (N, N), (N, N))


def one_run(device):
    """A normal operator of factors the catalog has no single kernel for."""
    D = mr.Diagonal(cplx(N, N, seed=5).to(device))
    F = mr.FFT((N, N), axes=(0, 1))
    return D @ F @ D @ F.H @ D @ F


def streamed(A):
    A._stream_sets = True
    return A


OPERATORS = {
    "maps": lambda d: mr.Coils(maps(d), (N, N)),
    "diagonal": lambda d: mr.Diagonal(cplx(N, N, seed=2).to(d)),
    "transform": lambda d: mr.FFT((N, N), axes=(0, 1)),
    "inverse transform": lambda d: mr.FFT((N, N), axes=(0, 1), inverse=True),
    "odd transform": lambda d: mr.FFT((N, N - 1), axes=(0, 1)),
    "resize": lambda d: mr.Resize((2 * N, 2 * N), (N, N)),
    "gradient": lambda d: mr.Gradient((N, N)),
    "matrix": lambda d: mr.Mix(cplx(5, 3, seed=6).to(d), (3, N, N)),
    "number": lambda d: 2j * mr.Identity((N, N)),
    "zero": lambda d: mr.Zero((N, N)),
    "moves": lambda d: mr.Roll((N, N), 3, 0) @ mr.Permute((N, N), (1, 0)),
    "extract": lambda d: mr.FFT((N, N), axes=(0, 1))[2:7],
    "convolution": lambda d: mr.Convolve(cplx(3, 3, seed=7).to(d), (N, N), axes=(0, 1)),
    "function": function,
    "pieces": one_run,
    "Cartesian": lambda d: mr.Sense(maps(d), mask=mask(d)),
    "Cartesian subspace": lambda d: mr.Sense(
        maps(d), mask=mask(d, 6, N, N), basis=cplx(3, 6, seed=8).to(d)
    ),
    "radial": lambda d: mr.Sense(maps(d), traj=spokes(d)),
    "NUFFT": lambda d: mr.NUFFT(spokes(d), (N, N)),
    "NUFFT, gridded normal": lambda d: mr.NUFFT(spokes(d), (N, N), toeplitz=False),
    "radial subspace": lambda d: mr.Sense(
        maps(d), traj=spokes(d, frames=(6,)), basis=cplx(3, 6, seed=8).to(d)
    ),
    "on the grid": lambda d: mr.Sampled(on_grid(d), (N, N)),
    "items": lambda d: mr.Sense(maps(d), traj=spokes(d, frames=(3,)), basis=(None,)),
    "items and a basis": lambda d: mr.Sense(
        maps(d), mask=mask(d, 3, 6, N, N), basis=(None, cplx(2, 6, seed=8).to(d))
    ),
    "sum": lambda d: mr.Sense(maps(d), mask=mask(d)).N + 0.1 * mr.Identity((N, N)),
    "stack": lambda d: mr.stack(
        [mr.Diagonal(cplx(N, N, seed=2).to(d)), mr.FFT((N, N), axes=(0, 1))]
    ),
    "blocks": lambda d: mr.block_diag(
        [mr.Sense(maps(d), mask=mask(d)), mr.Coils(maps(d), (N, N))]
    ),
    "wave": lambda d: mr.Wave(maps(d, 8, N, N), 2 * N, cplx(8, N, 2 * N, seed=9).to(d)),
    "segments in one loop": lambda d: mr.Segmented(
        mr.Sense(maps(d), mask=mask(d)),
        cplx(3, N, seed=8).to(d),
        cplx(3, N, N, seed=9).to(d),
        form="basis",
    ),
    "segments in chains": lambda d: mr.Segmented(
        mr.Sense(maps(d), mask=mask(d)),
        cplx(3, N, seed=8).to(d),
        cplx(3, N, N, seed=9).to(d),
        form="chains",
    ),
    "maps as kernels": lambda d: mr.Sampling(mask(d), (COILS, N, N))
    @ mr.FFT((COILS, N, N), axes=(1, 2))
    @ mr.CoilKernels(cplx(COILS, 5, 5, seed=1).to(d), (N, N)),
    "streamed sets": lambda d: streamed(mr.NUFFT(spokes(d), (N, N))),
    "wavelet": lambda d: AnyWavelet((N, N), (0, 1), 1),
    "inverse wavelet": lambda d: AnyWavelet((N, N), (0, 1), 1).inverse,
    "live maps": lambda d: mr.Sense(maps(d).requires_grad_(), mask=mask(d)),
    "live trajectory": lambda d: mr.Sense(maps(d), traj=spokes(d).requires_grad_()),
}


def posed(device, live=False, **more):
    turns, shifts = torch.eye(3).repeat(2, 1, 1), torch.ones(2, 3)
    lines = torch.arange(N * N).reshape(N, N) % 3
    masks = torch.stack([lines == 0, lines == 1])
    E = mr.ShotSense(cplx(3, N, N, N).to(device), masks, **more)
    return E.posed(turns, shifts.requires_grad_(live))


# As every other module that is not built yet: without its tests.
if rigid_library("cuda" if torch.cuda.is_available() else "cpu") is not None:
    OPERATORS |= {
        "rigid transform": lambda d: mr.RigidTransform(
            (N, N, N), (1, 1, 1), shift=torch.ones(3)
        ),
        "a pose per shot": posed,
        "poses with a gradient": lambda d: posed(d, live=True),
        "coils that move": lambda d: posed(d, coil_frame="object"),
    }


def alive():
    """The operators, plans and tensors there are, whoever holds them."""
    kinds = LinearOperator, Plan, Split, torch.Tensor
    return [o for o in gc.get_objects() if issubclass(type(o), kinds)]


@contextlib.contextmanager
def nothing_left():
    gc.collect()
    before = {id(o) for o in alive()}
    gc.disable()
    try:
        yield
        left = [o for o in alive() if id(o) not in before]
        what = sorted(
            {f"{type(o).__name__} {tuple(getattr(o, 'shape', ()))}" for o in left}
        )
        assert not left, f"{len(left)} objects, such as {what[:6]}"
    finally:
        gc.enable()


def use(op, device):
    x, y = cplx(*op.ishape).to(device), cplx(*op.oshape, seed=1).to(device)
    for _ in range(2):  # the second application goes the short way
        op(x)
        op.H(y)
        op.N(x)
        op.H.N(y)
    op.H.H(x)
    op.N.N(x)
    (op.H @ op)(x)
    op.plan(device), op.N.plan(device)
    x.requires_grad_()
    op.H(op(x)).abs().square().sum().backward()
    with mr.memory(slab=1):
        op(x.detach())
        op.N(x.detach())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPERATORS)
def test_nothing_is_left_of_an_operator(name, device):
    make = OPERATORS[name]
    use(make(device), device)  # what modules load and keep for all operators
    with nothing_left():
        op = make(device)
        use(op, device)
        del op
    for part in ("H", "N"):  # and when something made from it is all there is
        with nothing_left():
            op = getattr(make(device), part)
            use(op, device)
            del op


def cg(A, b, precond=False):
    with_one = {"precond": mr.Circulant(A)} if precond else {}
    return mr.cg(A.N, b, lam=0.1, iters=5, **with_one)


def unrolled(A, b, block, prior):
    net = mr.Unrolled(block(prior), 3)
    return net(A.N, b) + net(A.N, b)  # the second with the plans of the first


def convolved():
    total = mr.priors.TotalGeneralizedVariation
    return mr.priors.InfimalConvolution(
        total((-2, -1), 0.01, scales=(3.0, 1.0)), total((-2, -1), 0.02)
    )


SOLVES = {
    "cg": cg,
    "preconditioned cg": lambda A, b: cg(A, b, True),
    "fista": lambda A, b: mr.fista(
        A.N, b, mr.priors.Wavelet((-2, -1), 0.01, levels=1), iters=3
    ),
    "admm": lambda A, b: mr.admm(
        A.N, b, [mr.priors.TotalVariation((-2, -1), 0.01), mr.priors.L1(0.01)], iters=3
    ),
    "low rank": lambda A, b: (
        mr.fista(A.N, b, mr.priors.LocallyLowRank((-2, -1), 0.01, block=4), iters=3)
        if b.dim() > 2
        else b
    ),
    "admm as layers": lambda A, b: unrolled(
        A, b, mr.ADMMBlock, mr.priors.TotalVariation((-2, -1), 0.01)
    ),
    "admm as layers, a field": lambda A, b: unrolled(
        A, b, mr.ADMMBlock, mr.priors.TotalGeneralizedVariation((-2, -1), 0.01)
    ),
    "infimal convolution": lambda A, b: mr.admm(A.N, b, convolved(), iters=3),
    "infimal convolution as layers": lambda A, b: unrolled(
        A, b, mr.ADMMBlock, convolved()
    ),
    "ist as layers": lambda A, b: unrolled(A, b, mr.ISTBlock, mr.priors.L1(0.01)),
    "largest eigenvalue": lambda A, b: b * mr.max_eig(A.N, b, iters=3),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("data", ["Cartesian", "radial", "radial subspace"])
@pytest.mark.parametrize("solver", SOLVES)
def test_nothing_is_left_of_a_solve(solver, data, device):
    def once():
        A = OPERATORS[data](device)
        b = cplx(*A.ishape, seed=2).to(device).requires_grad_()
        SOLVES[solver](A, b).abs().square().sum().backward()

    once()
    with nothing_left():
        once()


@pytest.mark.parametrize("device", DEVICES)
def test_nothing_is_left_of_a_fit(device):
    def once():
        E, M, y, x0 = fit(device, n=8)
        mr.gauss_newton(E @ M, y, x0, iters=2, cg_iters=3)

    once()
    with nothing_left():
        once()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("coefficients", [5, 12])
def test_a_temporal_basis_is_freed(device, coefficients):
    """What a model keeps on its basis does not hold it."""
    basis = cplx(coefficients, 40).to(device)
    s = mr.MRF([10.0] * 40, 12.0)
    M = s.operator((2, 2), "T1", "T2", basis=basis)
    x = M.initial(1.0, T1=torch.full((2, 2), 800.0), T2=torch.full((2, 2), 80.0))
    M(x.to(device))
    held = [weakref.ref(t) for t in (basis, M.basis)]
    del basis, s, M
    assert [t() for t in held] == [None, None]


def test_two_handles_are_one_operator():
    A = mr.Sense(maps("cpu"), traj=spokes("cpu"))
    C = A.factors[-1]
    assert same(bare(C), C) and bare(C) is not C
    assert bare(C).weights is C.weights and not bare(C)._kept
    for op in (C, A.factors[0], A):
        assert op.H is op.H and op.H.H is op and op.N is op.N
        assert adjoint_pair(op.H, op) and adjoint_pair(op, op.H)
        assert adjoint_pair(bare(op.H), bare(op)) and not adjoint_pair(op, op)
        assert not adjoint_pair(copy.copy(op.H), op) or op is C


def test_what_is_kept_outlives_the_wrapper():
    """A loop that writes ``A.H(..)`` plans the adjoint once, also where it
    was given only the adjoint."""
    A = mr.Sense(maps("cpu"), mask=mask("cpu"))
    y = cplx(*A.oshape)
    want = A.H(y)
    plan = A.H._kept["plans"][torch.complex64][y.device]
    back = A.H
    del A  # what ``back`` came from is made again when it is asked for
    assert back._kept["plans"][torch.complex64][y.device] is plan
    forward = back.H
    assert forward is back.H and forward.H is back
    assert torch.equal(forward.H(y), want)


def test_products_of_what_is_kept_still_simplify():
    """Handles do not get in the way of recognising ``A^H A``."""
    A = mr.Sense(maps("cpu"), traj=spokes("cpu"))
    F, C = A.factors
    x = cplx(N, N)
    names = [type(f).__name__ for f in A.N._factors()]
    assert [type(f).__name__ for f in (A.H @ A)._factors()] == names
    assert "NUFFT" not in names
    assert isinstance((C.H @ C), mr.Diagonal)
    assert isinstance((bare(C).H @ C), mr.Diagonal)
    assert not isinstance(F.H.N, _Compose) or "NUFFT" in repr(F.H.N)
    torch.testing.assert_close(A.N(x), (A.H @ A)(x))


def test_the_other_normal_of_samples_on_the_grid():
    S = mr.Sampled(on_grid("cpu"), (N, N))
    y = cplx(*S.oshape)
    torch.testing.assert_close(S.H.N(y), S(S.H(y)))
