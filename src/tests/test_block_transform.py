"""Thresholds of transformed image blocks (runtime/block_transform.h): against the same
in PyTorch, a global wavelet, and the card's kernels run on the CPU."""

import ctypes
import itertools
import math

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _priors
from mrlang._runtime import block_transform_library

P = mr.priors
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
S = (-2, -1)

pytestmark = pytest.mark.skipif(
    block_transform_library("cpu") is None,
    reason="the module is not built: tools/build_modules.py",
)


def cplx(*shape, seed=0, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def rel(a, b):
    return float((a - b).detach().norm() / b.detach().norm())


CASES = [
    ((3, 16, 24), S, 0, dict(block=8)),
    ((3, 16, 24), S, (), dict(block=8)),
    ((4, 12, 20), S, 0, dict(block=(4, 5))),
    ((6, 16, 16), (0, 1, 2), (), dict(block=(6, 8, 8))),  # along the echoes, too
    ((2, 5, 8, 9, 12), (1, 2, 3, 4), 0, dict(block=(5, 4, 3, 4))),
    ((16, 24, 7), (1, 0), 2, dict(block=(6, 4))),  # axes in another order
    ((40, 16, 16), S, 0, dict(block=8)),  # one joint entry at a time
    ((20, 8, 12), S, 0, dict(block=4)),  # more joint entries than voxels
    ((3, 14, 11), S, 0, dict(block=(5, 4))),  # sizes the block does not divide
    ((2, 9, 11, 7), (1, 2, 3), 0, dict(block=(4, 3, 2))),
    ((5, 13, 6), (0, 1, 2), (), dict(block=(5, 4, 8))),
    ((3, 8, 12), S, 0, dict(block=4, overlapping=True)),
    ((3, 8, 10), S, 0, dict(block=4, overlapping=True)),  # in PyTorch
    ((4, 8, 8), (0, 1, 2), (), dict(block=(4, 4, 2), overlapping=True)),
]


def by_hand(x, t, axes, joint, block, shift):
    """One block after the other, with the matrices written out."""
    x, out = x.to(torch.complex128), torch.empty(x.shape, dtype=torch.complex128)
    rank = x.dim()
    axes = [a % rank for a in axes]
    joint = [a % rank for a in ((joint,) if isinstance(joint, int) else joint)]
    block = [min(b, x.shape[a]) for a, b in zip(axes, block, strict=True)]
    counts = [math.ceil(x.shape[a] / b) for a, b in zip(axes, block, strict=True)]
    for corner in itertools.product(*map(range, counts)):
        part, places = x, []
        for a, b, c, n, s in zip(axes, block, corner, counts, shift, strict=False):
            full = b * n
            i = (torch.arange(b) + c * b + s) % full
            places.append((a, i))
            part = part.index_select(a, i % x.shape[a])
        bases = [
            (a, _priors.cosines(b).to(x.dtype))
            for a, b in zip(axes, block, strict=False)
        ]
        for a, m in bases:
            part = torch.movedim(torch.movedim(part, a, -1) @ m.T, -1, a)
        size = part.abs()
        if joint:
            size = torch.linalg.vector_norm(part, dim=joint, keepdim=True)
        part = part * (1 - t / size.clamp(min=t))
        for a, m in bases:
            part = torch.movedim(torch.movedim(part, a, -1) @ m, -1, a)
        at = [torch.arange(n) for n in x.shape]
        for a, i in places:
            keep = torch.nonzero(i < x.shape[a])[:, 0]
            part, at[a] = part.index_select(a, keep), i[keep]
        out[torch.meshgrid(*at, indexing="ij")] = part
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape, axes, joint, options", CASES)
def test_the_step_is_that_of_every_block(device, shape, axes, joint, options):
    x = cplx(*shape).to(device)
    prior = P.LocallySparse(axes, 1.0, joint, seed=3, **options)
    out = prior.prox(x.clone(), 0.9)
    assert 0.02 < float(out.norm() / x.norm()) < 0.95
    block, _, _ = prior._grid(shape)
    if prior.overlapping:
        rank, places = len(shape), []
        for a, b in zip(prior.axes, block, strict=True):
            places.append(torch.arange(b if b < shape[a % rank] else 1))
        grids = torch.cartesian_prod(*places).tolist()
        if any(shape[a] % b for a, b in zip(prior.axes, block, strict=True)):
            want = prior._mean(x.to(torch.complex128), 0.9, block)
        else:
            each = (by_hand(x.cpu(), 0.9, axes, joint, block, s) for s in grids)
            want = sum(each) / len(grids)
    else:
        prior._generator.manual_seed(3)
        shift = [-s for s in prior._shifts(block, shape)]
        want = by_hand(x.cpu(), 0.9, axes, joint, block, shift)
    assert rel(out.cpu(), want.cpu()) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape, axes, joint, options", CASES)
def test_gradients(device, shape, axes, joint, options):
    x, g = cplx(*shape).to(device), cplx(*shape, seed=1).to(device)
    x[..., : shape[-1] // 3] = 0.0
    found = []
    for dtype in (torch.complex64, torch.complex128):
        prior = P.LocallySparse(axes, 1.0, joint, seed=3, **options)
        leaf = x.to(dtype).requires_grad_()
        t = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        out = prior.prox(leaf, t)
        found.append((out, *torch.autograd.grad(out, (leaf, t), g.to(dtype))))
        compiled = type(out.grad_fn).__name__.startswith("_BlockTransformStep")
        exists = prior._table(shape, device) is not None
        assert compiled == (exists and dtype == torch.complex64)
    (out, slope, along), (want, slope_, along_) = found
    assert rel(out, want) < 2e-6 and rel(slope, slope_) < 3e-6
    assert abs(float(along - along_)) < 1e-5 * (1 + abs(float(along_)))


def test_haar_blocks_are_a_global_haar_wavelet():
    x = cplx(3, 32, 24)
    make = dict(family="haar", levels=1, randshift=False, edges="periodic")
    want = P.Wavelet(S, 0.8, 0, **make).prox(x.clone(), 1.0)
    haar = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / 2**0.5
    ours = P.LocallySparse(S, 0.8, 0, block=2, basis=(haar, haar), randshift=False)
    assert rel(ours.prox(x.clone(), 1.0), want) < 1e-6


def test_the_step_is_proximal():
    """No other image has a smaller sum of the prior's value and the distance."""
    x = cplx(3, 16, 16)
    for options in ({}, dict(joint_axes=0)):
        prior = P.LocallySparse(S, 0.7, randshift=False, **options)
        z = prior.prox(x.clone(), 1.0)

        def cost(z, prior=prior):
            return float(prior(z) + (z - x).abs().square().sum() / 2)

        for seed in range(5):
            assert cost(z) < cost(z + 0.02 * cplx(*x.shape, seed=seed + 1))


def test_what_it_refuses():
    with pytest.raises(ValueError):
        P.LocallySparse(S, 1.0, basis="haar")
    with pytest.raises(ValueError):
        P.LocallySparse(S, 1.0, block=2, basis=(torch.ones(2, 2),) * 2)
    with pytest.raises(ValueError):
        P.LocallySparse(S, 1.0, block=4, basis=(torch.eye(2),) * 2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", ["fista", "admm"])
@pytest.mark.parametrize("overlapping", [False, True])
def test_solvers_run_it_in_cpp(device, solver, overlapping):
    maps = cplx(4, 16, 24).to(device) / 2
    mask = torch.rand(16, 24, generator=torch.Generator().manual_seed(1)) > 0.4
    A = mr.Sense(maps, (5, 16, 24), mask=mask.to(device))
    b = A.H(A(cplx(5, 16, 24, seed=2).to(device)))

    def prior():
        make = dict(block=(5, 8, 8), overlapping=overlapping, seed=5)
        return P.LocallySparse((0, 1, 2), 0.05, **make)

    assert "calls Python" not in mr.solver_plan(A.N, [prior()], b)
    solve = getattr(mr, solver)
    how = dict(iters=8, pqr=(1, 1, 4)) if solver == "fista" else dict(iters=5, rho=0.5)

    class Called(P.LocallySparse):  # a subclass is called back
        pass

    called = prior()
    called.__class__ = Called
    assert "calls Python" in mr.solver_plan(A.N, [called], b)
    want = solve(A.N, b, called, **how)
    assert rel(solve(A.N, b, prior(), **how), want) < 2e-6


# --- the card's kernels on the CPU ----------------------------------------------------


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    out = tmp_path_factory.mktemp("block_transform")
    lib = card_on_host.library("block_transform", out)
    lib.mrlang_cuda_block_transform.restype = ctypes.c_char_p
    lib.mrlang_cuda_block_transform_derivative.restype = ctypes.c_char_p
    lib.mrlang_cuda_block_transform_room.restype = ctypes.c_int64
    return lib


@pytest.mark.parametrize("shape, axes, joint, options", CASES)
def test_the_kernels_of_a_card(card, shape, axes, joint, options):
    x, g = cplx(*shape), cplx(*shape, seed=1)
    prior = P.LocallySparse(axes, 1.0, joint, **options)
    shifts = None if prior.overlapping else [1] * len(axes)
    table = prior._table(shape, "cpu", None, shifts)
    if table is None:
        pytest.skip("PyTorch's")
    rank, t = len(shape), ctypes.c_float(0.9)
    size = card.mrlang_cuda_block_transform_room(rank, table, 1)
    room = torch.full((max(size, 1),), float("nan"), dtype=torch.complex64)
    lib = block_transform_library("cpu")
    want, out = x.clone(), x.clone()
    assert not lib.mrlang_cpu_block_transform(
        *(want.data_ptr(), rank, table, 0.9, room.data_ptr(), 4)
    )
    at = [ctypes.c_void_p(v.data_ptr()) for v in (out, room)]
    assert not card.mrlang_cuda_block_transform(at[0], rank, table, t, at[1], None)
    assert rel(out, want) < 1e-6
    kept, back, slopes = (
        x.clone(),
        [g.clone(), g.clone()],
        [ctypes.c_double() for _ in S],
    )
    assert not lib.mrlang_cpu_block_transform_derivative(
        *(x.data_ptr(), rank, table, 0.9, back[0].data_ptr()),
        *(ctypes.addressof(slopes[0]), room.data_ptr(), 4),
    )
    at = [ctypes.c_void_p(v.data_ptr()) for v in (x, back[1], room)]
    for slope in (ctypes.byref(slopes[1]), None):  # null: the weight is not learned
        back[1].copy_(g)
        assert not card.mrlang_cuda_block_transform_derivative(
            *(at[0], rank, table, t, at[1], slope, at[2], None)
        )
        assert rel(back[1], back[0]) < 2e-6
    assert torch.equal(x, kept)
    assert abs(slopes[0].value - slopes[1].value) < 1e-5 * abs(slopes[0].value)
