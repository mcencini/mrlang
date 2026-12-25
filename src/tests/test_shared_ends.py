"""Encodings of one image that differ in their samples alone are one encoding with
one function: ``a L W R + b L V R -> L (a W + b V) R`` (ShareEnds in
compiler/lib/Dialect/MRI/NormalRules.cpp)."""

import gc

import mrlang as mr
import pytest
import torch
from mrlang._linop import _Compose

SHAPE = (4, 24, 32)


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def mask(seed, *lead):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*lead, 1, 24, 32, generator=g) < 0.4).float()


def cartesian(count=3, maps=None):
    maps = cplx(3, *SHAPE) if maps is None else maps
    return [mr.Sense(maps, mask=mask(s).expand(SHAPE)) for s in range(count)]


def spokes(seed, *lead):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*lead, 500, 2, generator=g) - 0.5) * 2 * torch.pi


def radial(count=3, **more):
    maps = cplx(3, 24, 32)
    frames = (5,) if "basis" in more else ()
    return [mr.Sense(maps, traj=spokes(s, *frames), **more) for s in range(count)]


def basis(dtype):
    return torch.linalg.qr(torch.randn(5, 2, dtype=dtype))[0].T


def subspace(dtype):
    maps, T = cplx(3, *SHAPE), basis(dtype)
    return [mr.Sense(maps, mask=mask(s, 5).expand(5, *SHAPE), basis=T) for s in (1, 2)]


CASES = {
    "cartesian": cartesian,
    "radial": radial,
    "radial with a basis": lambda: radial(basis=basis(torch.float32)),
    "a basis": lambda: subspace(torch.float32),
    "a complex basis": lambda: subspace(torch.complex64),
}


@pytest.mark.parametrize("name", CASES)
def test_samplings_of_one_image_are_one_encoding(name):
    ops = CASES[name]()
    x = cplx(*ops[0].ishape, seed=5)
    want = sum(A.N(x) for A in ops)
    for made in (mr.stack(ops).N, ops[0].N + sum(A.N for A in ops[1:])):
        assert isinstance(made, _Compose) and " + " not in repr(made)
        assert torch.allclose(made(x), want, rtol=1e-4, atol=1e-4 * want.abs().max())


def test_numbers_and_what_is_beside_them():
    A, B, C = cartesian()
    x = cplx(*SHAPE, seed=5)
    N = 2 * A.N + B.N - 0.5 * C.N + 0.25 * mr.Identity(SHAPE)
    want = 2 * A.N(x) + B.N(x) - 0.5 * C.N(x) + 0.25 * x
    assert len(N.terms) == 2
    assert torch.allclose(N(x), want, atol=1e-4 * want.abs().max())
    assert torch.allclose(N.H(x), want, atol=1e-4 * want.abs().max())


def test_maps_that_were_copied_are_the_same_maps():
    maps = cplx(3, *SHAPE)
    A, B = cartesian(1, maps)[0], cartesian(2, maps.clone())[1]
    assert " + " not in repr(A.N + B.N)


def test_what_differs_elsewhere_stays_apart():
    maps = cplx(3, *SHAPE)
    A, B = cartesian(2, maps)
    x = cplx(*SHAPE, seed=5)
    other = cartesian(2, cplx(3, *SHAPE, seed=9))[1]
    P = mr.Diagonal(cplx(*SHAPE, seed=3), SHAPE)
    for N, want in (
        (A.N + other.N, A.N(x) + other.N(x)),
        (A.N + (B @ P).N, A.N(x) + (B @ P).N(x)),
        (A.N + 1j * B.N, A.N(x) + 1j * B.N(x)),
    ):
        assert len(N.terms) == 2
        assert torch.allclose(N(x), want, atol=1e-4 * want.abs().max())


def test_only_the_sum_of_the_functions_stays():
    ops = radial()
    N = mr.stack(ops).N
    grid = N._factors()[2].ishape[-2:]
    gc.collect()
    arrays = [t for t in gc.get_objects() if type(t) is torch.Tensor]
    large = {t.data_ptr() for t in arrays if tuple(t.shape[-2:]) == grid}
    assert len(large) == 1


def test_weights_that_are_learned_keep_their_gradient():
    w = torch.rand(24, 32, requires_grad=True)
    x = cplx(24, 32, seed=5)
    F = mr.FFT((24, 32), axes=(0, 1))
    N = F.H @ mr.Diagonal(w) @ F + F.H @ mr.Diagonal(torch.rand(24, 32)) @ F
    N(x).abs().square().sum().backward()
    assert w.grad is not None and bool((w.grad != 0).any())


def test_a_copy_of_maps_that_are_learned_is_not_the_same_operator():
    """Coil maps with the same values are one operator in a sum, unless a gradient
    goes to one of them: it was lost, or came out as that of ``2 A - A``."""
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(3, 12, 10, dtype=torch.complex64, generator=g)
    y = torch.randn(3, 12, 10, dtype=torch.complex64, generator=g)
    for copy in (lambda t: t.clone(), lambda t: t.detach()):
        leaf = maps.clone().requires_grad_()
        A = 2.0 * mr.Coils(leaf, (12, 10)) - mr.Coils(copy(leaf).detach(), (12, 10))
        x = A.H(y)
        (got,) = torch.autograd.grad(x.real.sum(), leaf)
        assert (x.detach() - (maps.conj() * y).sum(0)).abs().max() < 1e-5
        assert (got - 2 * y).abs().max() < 1e-5
