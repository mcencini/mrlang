"""Readout-dependent sample weights carried to a Cartesian grid.

The native function (runtime/sampled.h) is tested with the actual processor
module and with the card's source compiled onto the host.
"""

import ctypes

import pytest
import torch

import mrlang as mr
from mrlang import _runtime
from mrlang._linop import Diagonal, Mix, as_given


def rel(a, b):
    return float(((a - b).norm() / b.norm().clamp_min(1e-12)).detach())


def problem(basis, sparse, two, seed=151):
    g = torch.Generator().manual_seed(seed)
    nx, places, frames, coils = 7, 12, 4, 6
    spatial = (places, 5, nx) if two else (places, nx)
    at = torch.arange(2 if sparse else places)
    # Repeated positions, as well as padding, count with their own weights.
    at = torch.cat((at, at[:2], torch.tensor([-1])))
    if basis is not None:
        at = torch.stack([at.roll(t) for t in range(frames)])
    w = torch.randn(at.shape, dtype=torch.complex64, generator=g)
    B = None if basis is None else torch.randn(3, frames, dtype=basis, generator=g)
    shape = (coils, *((3,) if B is not None else ()), *spatial)
    S = mr.Sampled(at[..., None], shape, ndim=len(spatial), weights=w, basis=B)
    # One sampled-position axis and, in 3D, the first readout axis are spread.
    # No coil or fully broadcast weight array should be made.
    size = ((frames, 1) if B is not None else (1,)) + ((1,) if two else ()) + (nx,)
    middle = Diagonal(torch.randn(size, generator=g), S.oshape)
    x = torch.randn(shape, dtype=torch.complex128, generator=g)
    return S, middle, x


def written(S, W, x):
    """Literal double-precision gather, weighting and adjoint of each entry.

    No native Sampled call (its public interface is single precision only),
    packed matrix, compiler rewrite, or shared scatter implementation.
    """
    out = torch.zeros_like(x)
    at = S.positions[..., 0]
    B, w = S.basis, S.weights
    weights = as_given(W).to(torch.float64).expand(S.oshape)
    for t in range(1 if B is None else B.shape[1]):
        row = None if B is None else B[:, t].to(torch.complex128)
        if row is not None:
            row = row.reshape(1, -1, *([1] * len(S.rest)))
        for s, p in enumerate(at if B is None else at[t]):
            p = int(p)
            if p < 0:
                continue
            if row is None:
                signal = x[:, p]
                factor = weights[:, s]
                weight = 1 if w is None else w[s].to(torch.complex128)
            else:
                signal = (row * x[:, :, p]).sum(1)
                factor = weights[:, t, s]
                weight = 1 if w is None else w[t, s].to(torch.complex128)
            signal = signal * weight
            back = signal * factor * (weight if w is None else weight.conj())
            if row is None:
                out[:, p] += back
            else:
                out[:, :, p] += row.conj() * back.unsqueeze(1)
    return out


@pytest.mark.parametrize("where", ["cpu", "card"])
@pytest.mark.parametrize("basis", [None, torch.float32, torch.complex64])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("two", [False, True])
def test_readout_weights_are_a_function_on_the_grid(
    where, basis, sparse, two, tmp_path, monkeypatch
):
    lib = _runtime.sampled_library("cpu")
    if lib is None:
        pytest.skip("sampled module not built")
    if where == "card":
        import card_on_host

        if card_on_host.COMPILER is None:
            pytest.skip("no C++ compiler")
        card = card_on_host.library("sampled", tmp_path).mrlang_cuda_sampled_gram
        card.argtypes, card.restype = [ctypes.c_void_p] * 2, ctypes.c_int64
        ran = []

        def gram(problem):
            ran.append(card(problem, None))
            return ran[-1]

        monkeypatch.setattr(lib, "mrlang_cpu_sampled_gram", gram)
    S, W, x = problem(basis, sparse, two)
    want = written(S, W, x)
    candidate = S.H @ W @ S
    factors = candidate._factors()
    assert len(factors) == 1
    assert isinstance(factors[0], Diagonal if basis is None else Mix)
    if basis is not None:
        assert (factors[0].places is not None) == sparse
    assert rel(candidate(x.to(torch.complex64)), want) < 1e-6
    if where == "card":
        assert ran == [0]


def test_room_and_coil_independence_gate_the_rule():
    S, W, x = problem(torch.complex64, True, True)
    with mr.memory(budget=1):
        assert not S._takes(W)
    w = Diagonal(
        torch.randn(S.oshape[0], *([1] * (len(S.oshape) - 2)), S.oshape[-1]), S.oshape
    )
    assert not S._takes(w)
    assert rel((S.H @ w @ S)(x.to(torch.complex64)), written(S, w, x)) < 1e-6


def test_a_large_matrix_is_not_kept_at_the_cost_of_a_smaller_coil_grid():
    frames, rank, places, readout = 16, 16, 7, 8
    at = torch.arange(places).expand(frames, places)[..., None]
    S = mr.Sampled(at, (1, rank, places, readout), ndim=2, basis=torch.eye(rank))
    W = Diagonal(torch.arange(readout).float(), S.oshape)
    assert not S._takes(W)


def test_half_precision_sample_weights_are_read_as_given():
    S, W, x = problem(torch.float32, True, True)
    W = Diagonal(as_given(W).to(torch.bfloat16), S.oshape)
    got = S.H @ W @ S
    assert len(got._factors()) == 1
    assert rel(got(x.to(torch.complex64)), written(S, W, x)) < 1e-6


def test_derivative_of_a_readout_weight_and_image():
    S, W, x = problem(torch.complex64, True, False)
    real = as_given(W).detach().clone().requires_grad_()
    image = x.to(torch.complex64).requires_grad_()
    v = torch.randn(
        x.shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(1512)
    )
    W = Diagonal(real, S.oshape)
    got = (S.H @ W @ S)(image)
    loss = torch.vdot(v.flatten(), got.flatten()).real
    dw, dx = torch.autograd.grad(loss, (real, image))
    # Differentiate the explicit normal, through two separate Sampled calls.
    want = S.H(W(S(image)))
    want_loss = torch.vdot(v.flatten(), want.flatten()).real
    ww, wx = torch.autograd.grad(want_loss, (real, image))
    assert rel(got, want) < 1e-6
    assert rel(dw, ww) < 1e-6
    assert rel(dx, wx) < 1e-6
