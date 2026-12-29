"""Steps on image blocks written in PyTorch (priors.Blockwise, runtime/block_steps.h):
against the same function run by PyTorch, on a processor and in the card's kernels."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _priors, _steps
from mrlang._equation import Unreadable
from mrlang._priors import LOWER, SOFTEN, TURN
from mrlang._runtime import block_steps_library

P = mr.priors
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
S = (-2, -1)

pytestmark = pytest.mark.skipif(
    block_steps_library("cpu") is None,
    reason="the module is not built: tools/build_modules.py",
)


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def rel(a, b):
    return float((a - b).detach().norm() / b.detach().norm())


class InPyTorch(P.Blockwise):
    """The same without being read."""

    def _read(self, shape, t=None):
        return P.BlockSteps(self, None)


def cosine(x, side=-2):
    D = _priors.cosines(x.shape[side]).to(x)
    return D @ x if side == -2 else x @ D.mT


def back(x, side=-2):
    D = _priors.cosines(x.shape[side]).to(x)
    return D.mT @ x if side == -2 else x @ D


def values(x, change):
    """``change`` of the singular values of joint entries by voxels."""
    u, s, v = torch.linalg.svd(x.flatten(1), full_matrices=False)
    return ((u * change(s)) @ v).view(x.shape)


def low(x, t):
    return values(x, lambda s: (s - t).clamp(min=0))


def each(x, t):
    return torch.sgn(x) * torch.relu(x.abs() - t)


def joint(x, t):
    return x * (1 - t / torch.linalg.vector_norm(x, dim=0)).clamp(min=0)


STEPS = {
    "turned, then low rank": lambda x, t: back(low(cosine(x), t)),
    "low rank, then turned": lambda x, t: cosine(low(x, t), -1),
    "every threshold": lambda x, t: low(joint(each(cosine(x), t / 5), t / 2), 3 * t),
    "low rank twice": lambda x, t: low(each(low(x, t), 0.2 * t), t),
    "a matrix that is not orthonormal": lambda x, t: joint(cosine(2 * x + 0 * x), t),
    "hard": lambda x, t: torch.where(x.abs() > t, x, 0),
    "hard, of singular values": lambda x, t: values(
        x, lambda s: torch.where(s > 7 * t, s, 0)
    ),
    "none larger": lambda x, t: values(cosine(x), lambda s: s.clamp(max=5 * t)),
    "firm": lambda x, t: (
        x * torch.where(x.abs() > 2 * t, 1.0, (2 - 2 * t / x.abs()).clamp(min=0))
    ),
    "garrote": lambda x, t: back(
        values(cosine(x), lambda s: torch.relu(s - (4 * t) ** 2 / s))
    ),
}
GRIDS = [
    ((5, 16, 24), S, 0, dict(block=8)),
    ((3, 14, 11), S, 0, dict(block=(5, 4))),  # sizes the block does not divide
    ((2, 9, 3, 12), (1, 3), 2, dict(block=(3, 4))),  # an axis on its own
    ((3, 8, 12), S, 0, dict(block=4, overlapping=True)),
]


def both(step, x, t, axes, joint_axes, options, g):
    """The result, and the gradients by the image and the threshold."""
    for kind in (P.Blockwise, InPyTorch):
        prior = kind(step, axes, 1.0, joint_axes, seed=3, **options)
        leaf = x.clone().requires_grad_()
        limit = torch.tensor(t, requires_grad=True)
        out = prior.prox(leaf, limit)
        yield out, *torch.autograd.grad(out, (leaf, limit), g, materialize_grads=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape, axes, joint_axes, options", GRIDS)
@pytest.mark.parametrize("name", STEPS)
def test_it_is_what_pytorch_does(device, name, shape, axes, joint_axes, options):
    x, g = cplx(*shape).to(device), cplx(*shape, seed=1).to(device)
    given = STEPS[name], x, 0.6, axes, joint_axes, options, g
    (out, grad, slope), (want, grad_, slope_) = both(*given)
    assert type(out.grad_fn).__name__.startswith("_BlockListStep")
    assert not type(want.grad_fn).__name__.startswith("_BlockListStep")
    assert rel(out, want) < 3e-6 and rel(grad, grad_) < 3e-5
    assert abs(float(slope - slope_)) < 1e-4 * (1 + abs(float(slope_)))
    prior = P.Blockwise(STEPS[name], axes, 1.0, joint_axes, seed=3, **options)
    assert rel(prior.prox(x.clone(), 0.6), want) < 3e-6
    assert 0.02 < float(out.norm() / x.norm()) < 3


def test_ways_to_write_the_same():
    def read(step, t=None):
        return [(s.what, s.together, s.per, s.shape) for s in _steps.read(step, (5,), (4, 6), t)]  # fmt: skip # noqa: E501

    def norm(x):
        return x.abs().square().sum(0, keepdim=True).sqrt()

    voxels = [
        joint,
        lambda x, t: x - x * torch.clamp(t / norm(x), max=1),
        lambda x, t: x / norm(x) * torch.relu(norm(x) - t),
        lambda x, t: torch.where(norm(x) > t, x * (1 - t / norm(x)), 0),
        lambda x, t: joint(x.permute(0, 2, 1), t).permute(0, 2, 1),
    ]
    for step in voxels:
        ((what, together, per, shape),) = read(step)
        assert (what, together, shape) == (SOFTEN, True, None) and abs(per - 1) < 1e-6

    # A bound that is no multiple of t: known for one t only.
    def guarded(x, t):
        return x * (1 - t / norm(x).clamp(min=1e-12)).clamp(min=0)

    with pytest.raises(Unreadable):
        read(guarded)
    assert abs(read(guarded, 0.3)[0][2] - 0.3) < 1e-6

    def transposed(x, t):
        u, s, v = torch.linalg.svd(x.flatten(1).mT, full_matrices=False)
        s = torch.maximum(s - 2 * t, torch.zeros_like(s))
        return (u @ torch.diag(s).to(x.dtype) @ v).mT.reshape(x.shape)

    ((what, _, per, shape),) = read(transposed)
    assert (what, shape) == (LOWER, None) and abs(per - 2) < 1e-6


def test_matrices_and_their_order():
    A, B = _priors.cosines(4), torch.randn(6, 6, dtype=torch.float64)
    c = torch.complex64
    a, b = A.to(c), B.to(c)
    steps = [
        lambda x, t: a.mT @ each(a @ x @ b, t) @ b.mT,
        lambda x, t: torch.einsum(
            "ia,bj,lij->lab", a, b, each(torch.einsum("ai,jb,lij->lab", a, b, x), t)
        ),
        lambda x, t: torch.einsum(
            "ia,lib->lab", a, each((x.flip(1).mT @ a.flip(1).mT).mT @ b, t) @ b.mT
        ),
    ]
    for step in steps:
        found = _steps.read(step, (5,), (4, 6))
        assert [s.what for s in found] == [TURN, TURN, SOFTEN, TURN, TURN]
        assert _priors.mirrored(found)
        x = cplx(5, 8, 12)
        kinds = P.Blockwise, InPyTorch
        out = [k(step, S, 1.0, 0, block=(4, 6)).prox(x.clone(), 0.5) for k in kinds]
        assert rel(*out) < 1e-6
    assert not _priors.mirrored(_steps.read(lambda x, t: each(a @ x, t), (5,), (4, 6)))


def test_low_rank_alone_is_the_prior_for_it():
    x = cplx(5, 24, 32)
    for overlapping in (False, True):
        how = dict(seed=4, overlapping=overlapping)
        ours = P.Blockwise(lambda x, t: low(x, 2 * t), S, 0.4, 0, **how)
        assert type(ours._read(x.shape)) is P.LocallyLowRank
        want = P.LocallyLowRank(S, 0.8, 0, scaled=False, **how)
        for _ in range(2):  # the same shifts, too
            assert torch.equal(ours.prox(x.clone(), 1.0), want.prox(x.clone(), 1.0))


@pytest.mark.parametrize(
    "step",
    [
        lambda x, t: torch.fft.ifft2(each(torch.fft.fft2(x), t)),
        lambda x, t: x + each(x, t).flip(-1),
        lambda x, t: x * torch.exp(-x.abs() / t),
        lambda x, t: low(x[:, :4], t).repeat(1, 2, 1),
        lambda x, t: each(x, t * torch.arange(8)),
        lambda x, t: low(x, t) + each(x, t),
    ],
)
def test_other_functions_run_in_pytorch(step):
    x, t = cplx(3, 16, 16), torch.tensor(0.7)
    with pytest.raises(Unreadable):
        _steps.read(step, (3,), (8, 8), 0.7)
    out = P.Blockwise(step, S, 1.0, 0, randshift=False).prox(x.clone(), 0.7)
    for i in range(0, 16, 8):
        for j in range(0, 16, 8):
            at = slice(None), slice(i, i + 8), slice(j, j + 8)
            assert rel(out[at], step(x[at], t)) < 1e-6


def test_axes_in_another_order():
    """The function has the joint axes and the block's as they are named."""
    x = cplx(3, 8, 5, 12)
    a, b = _priors.cosines(4).to(x), _priors.cosines(8).to(x)

    def step(x, t):  # (3, 5, 4, 8)
        assert x.shape == (3, 5, 4, 8)
        return a.mT @ low((a @ x @ b).flatten(0, 1), t).view(x.shape) @ b.mT

    how = dict(block=(4, 8), randshift=False)
    prior = P.Blockwise(step, (3, 1), 1.0, **how)
    out = prior.prox(x.clone(), 1.0)
    assert rel(out, InPyTorch(step, (3, 1), 1.0, **how).prox(x.clone(), 1.0)) < 2e-6
    order = (2, 1, 3, 0)
    moved = prior.moved(order).prox(x.permute(order).contiguous(), 1.0)
    assert rel(moved, out.permute(order)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["every threshold", "hard"])
@pytest.mark.parametrize("overlapping", [False, True])
def test_solvers_run_it_in_cpp(device, name, overlapping):
    maps = cplx(4, 16, 24).to(device) / 2
    mask = torch.rand(16, 24, generator=torch.Generator().manual_seed(1)) > 0.4
    A = mr.Sense(maps, (5, 16, 24), mask=mask.to(device))
    b = A.H(A(cplx(5, 16, 24, seed=2).to(device)))

    def prior(kind):
        return kind(STEPS[name], S, 0.05, 0, overlapping=overlapping, seed=5)

    assert "calls Python" not in mr.solver_plan(A.N, [prior(P.Blockwise)], b)
    assert "calls Python" in mr.solver_plan(A.N, [prior(InPyTorch)], b)
    for solve, how in (
        (mr.fista, dict(iters=8, pqr=(1, 1, 4))),
        (mr.admm, dict(iters=5, rho=0.5)),
    ):
        found = [solve(A.N, b, prior(kind), **how) for kind in (P.Blockwise, InPyTorch)]
        assert rel(*found) < 5e-6


def test_the_gradient_of_a_solve():
    A = mr.Sense(cplx(4, 16, 24) / 2, (5, 16, 24))
    given = A.H(A(cplx(5, 16, 24, seed=2)))
    found = []
    for kind in (P.Blockwise, InPyTorch):
        b, weight = given.clone().requires_grad_(), torch.tensor(
            0.05, requires_grad=True
        )
        prior = kind(STEPS["turned, then low rank"], S, weight, 0, randshift=False)
        x = mr.fista(A.N, b, prior, iters=100)
        found.append(torch.autograd.grad(x.abs().square().sum(), (b, weight)))
    assert rel(found[0][0], found[1][0]) < 1e-4
    assert abs(float(found[0][1] / found[1][1]) - 1) < 1e-4


def test_it_has_no_value():
    with pytest.raises(NotImplementedError):
        P.Blockwise(low, S, 1.0, 0)(cplx(3, 8, 8))


# --- the card's kernels on the CPU ----------------------------------------------------


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    lib = card_on_host.library("block_steps", tmp_path_factory.mktemp("block_steps"))
    lib.mrlang_cuda_block_steps.restype = ctypes.c_char_p
    lib.mrlang_cuda_block_steps_derivative.restype = ctypes.c_char_p
    lib.mrlang_cuda_block_steps_room.restype = ctypes.c_int64
    return lib


@pytest.mark.parametrize("shape, axes, joint_axes, options", GRIDS)
@pytest.mark.parametrize("name", STEPS)
def test_the_kernels_of_a_card(card, name, shape, axes, joint_axes, options):
    x, g = cplx(*shape), cplx(*shape, seed=1)
    prior = P.Blockwise(STEPS[name], axes, 1.0, joint_axes, **options)._read(shape)
    table = prior._table(shape, "cpu", None, None if prior.overlapping else [1] * 2)
    if table is None:
        pytest.skip("PyTorch's")
    rank, lib = len(shape), block_steps_library("cpu")
    size = card.mrlang_cuda_block_steps_room(rank, table, 1)
    assert size >= 0
    room = torch.zeros(max(size, 1), dtype=torch.complex64)
    at = [ctypes.c_void_p(room.data_ptr()), 4], [ctypes.c_void_p(room.data_ptr()), None]
    each = (lib, "cpu"), (card, "cuda")
    results = []
    for (module, kind), last in zip(each, at, strict=True):
        out, grad, slope = x.clone(), g.clone(), ctypes.c_double()
        run = getattr(module, f"mrlang_{kind}_block_steps")
        t = ctypes.c_float(0.6)
        assert not run(ctypes.c_void_p(out.data_ptr()), rank, table, t, *last)
        run = getattr(module, f"mrlang_{kind}_block_steps_derivative")
        given = ctypes.c_void_p(x.data_ptr()), rank, table, t
        back_ = ctypes.c_void_p(grad.data_ptr()), ctypes.byref(slope)
        assert not run(*given, *back_, *last)
        results.append((out, grad, slope.value))
    (want, grad_, slope_), (out, grad, slope) = results
    assert rel(out, want) < 2e-6 and rel(grad, grad_) < 2e-5
    assert abs(slope - slope_) < 1e-4 * (1 + abs(slope_))
