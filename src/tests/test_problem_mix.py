"""Tiles, original equations and data derivatives for CPU Mix problems."""

import mrlang as mr
import pytest
import torch
from mrlang import _mix_solve, _stream
from test_least_squares import problem
from test_problem_grad import check_derivatives


@pytest.mark.parametrize("adjoint", [False, True])
def test_fft_pair(adjoint):
    rng = torch.Generator().manual_seed(259)
    w = torch.randn(5, 2, 6, dtype=torch.complex64, generator=rng)
    local = mr.Mix(w, (2, 6))
    a = (
        mr.FFT(local.oshape, axes=1, centred=False).H
        @ local
        @ mr.FFT(local.ishape, axes=1, centred=False)
    )
    eye = torch.eye(6, dtype=torch.complex128)
    f = torch.fft.fft(eye, norm="ortho")
    dense = torch.einsum("oik,kl->okil", w.cdouble(), eye).reshape(30, 12)
    dense = torch.kron(torch.eye(5), f.conj()) @ dense @ torch.kron(torch.eye(2), f)
    if adjoint:
        a, dense = a.H, dense.mH
    b = torch.randn(a.oshape, dtype=w.dtype, generator=rng)
    out = check_derivatives(a, b, dense, 2, memory="5KiB")
    assert out.result.method == "direct" and "Mix" in out.result.reason
    assert 0 < out.tile == out.adjoint_tile < 6 and out.precision == "double"
    assert out.peak_gram_bytes == 16 * 4 * out.tile
    assert out.peak_planned_bytes <= 5120


def test_paired_budget_and_replay(monkeypatch):
    weights, a, b = problem(7, 3)
    task = mr.LeastSquares(a, b.requires_grad_(), 2)
    opts = dict(method="direct", implicit=True)
    cap = mr.solve(task, **opts).peak_planned_bytes
    assert (
        mr.solve(
            mr.LeastSquares(a, b.detach(), 2), precision="double"
        ).peak_planned_bytes
        < cap
    )
    with pytest.raises(MemoryError, match=str(cap)):
        mr.solve(task, memory=cap - 1, **opts)
    low = mr.solve(task, memory=cap - 1, implicit=True)
    assert low.refusals and low.result.method != "direct"
    calls = []
    original = torch.linalg.cholesky_ex

    def trace(gram):
        calls.append((gram.shape, gram.dtype, _stream.budget(b.device)))
        return original(gram)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", trace)
    fit = mr.solve(task, memory=cap, **opts)
    fit.x.real.sum().backward(retain_graph=True)
    assert calls == [((1, 3, 3), torch.complex128, 0)] * 2
    with mr.memory(budget=cap - 1), pytest.raises(MemoryError, match="Mix"):
        fit.x.real.sum().backward(retain_graph=True)
    weights.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        fit.x.real.sum().backward()


def test_shared_and_nonleading_axis():
    rng = torch.Generator().manual_seed(290)
    weights = torch.randn(5, 2, 1, dtype=torch.complex64, generator=rng).expand(5, 2, 4)
    a = mr.Mix(weights, (3, 2, 4), axis=1)
    b = torch.randn(a.oshape, dtype=weights.dtype, generator=rng)
    task = mr.LeastSquares(a, b, 3)
    fit = mr.solve(task, precision="single")
    assert fit.precision == "single" and fit.peak_gram_bytes == 2**2 * 8
    fit2 = mr.solve(task, precision="double", optimize="memory")
    assert fit2.tile == 1 and fit2.peak_gram_bytes == 2**2 * 16
    m = weights[:, :, 0].cdouble()
    j = torch.linalg.solve(m.mH @ m + 9 * torch.eye(2), m.mH)
    want = torch.einsum("io,bok->bik", j, b.cdouble())
    for out in (fit, fit2):
        torch.testing.assert_close(out.x.cdouble(), want, atol=2e-6, rtol=2e-5)


def test_pins_and_trainable():
    w, a, b = problem(5, 4)
    task = mr.LeastSquares(a, b, 2)
    for pin in ("cg", "lsmr", "lsqr"):
        assert mr.solve(task, method=pin, check=1).result.method == pin
    assert mr.solve(task, optimize="memory", check=1).result.method == "cg"
    with pytest.raises(ValueError, match="double"):
        mr.solve(task, precision="single", implicit=True)
    with pytest.raises(ValueError, match="tall"):
        mr.solve(mr.LeastSquares(a.H, b[:4], 2), precision="single")
    trainable = mr.LeastSquares(mr.Mix(w.requires_grad_(), (4,)), b, 2)
    assert mr.solve(trainable, implicit=True, check=1).result.method == "cg"
    with pytest.raises(ValueError):
        mr.solve(trainable, implicit=True, method="direct")


def test_precision_retry_and_residual(monkeypatch):
    a = mr.Mix(torch.eye(3), (3,))
    b = torch.tensor([1j, 2 + 1j, -1j])
    task = mr.LeastSquares(a, b, 1e-3)
    with pytest.raises(FloatingPointError, match="weak shift"):
        mr.solve(task, precision="single")
    out = mr.solve(task)
    assert out.precision == "double" and "weak shift" in out.refusals[0]
    monkeypatch.setattr(
        _mix_solve, "shifted", lambda op, data, **kw: torch.zeros_like(data)
    )
    with pytest.raises(FloatingPointError, match="original normal"):
        mr.solve(task, method="direct")
    out = mr.solve(task, check=1)
    assert out.result.method != "direct" and out.peak_gram_bytes == 16 * 9
    assert all("original normal" in r for r in out.refusals)
    torch.testing.assert_close(out.x, b / (1 + 1e-6))


def test_zero_primal():
    matrix, a, b = problem(5, 4)
    out = check_derivatives(a, torch.zeros_like(b), matrix.cdouble(), 1)
    assert out.result.method == "direct" and out.tile == out.peak_gram_bytes == 0
    assert out.adjoint_tile == 1


def test_square_adjoint_and_iteration_guard():
    matrix, a, b = problem(4, 4)
    task = mr.LeastSquares(a.H, b, 3)
    out = mr.solve(task, precision="single", iters=1)
    m = matrix.cdouble()
    ref = torch.linalg.solve(m @ m.mH + 9 * torch.eye(4), m @ b.cdouble())
    torch.testing.assert_close(out.x.cdouble(), ref, rtol=2e-5, atol=2e-6)
    eye = mr.LeastSquares(mr.Mix(torch.eye(4), (4,)), b, 1)
    iterative = mr.solve(eye, iters=1, check=1)
    assert iterative.result.method != "direct" and "limit" in iterative.refusals[0]


def test_weak_rank_deficient_blocks():
    weights = torch.ones(5, 2, 3, dtype=torch.float32)
    weights[:, :, 1] = 0
    a = mr.Mix(weights, (2, 3))
    b = torch.ones(5, 3, dtype=torch.complex64)
    task = mr.LeastSquares(a, b, 1e-6)
    out = mr.solve(task, method="direct", optimize="memory")
    assert out.tile == 1 and out.precision == "double"
    torch.testing.assert_close(out.x, torch.tensor([[0.5, 0, 0.5]] * 2, dtype=b.dtype))


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("extent", [(3, 1), (1, 4), (1, 1)])
def test_shared_pair(adjoint, extent):
    rng = torch.Generator().manual_seed(808)
    weights = torch.randn(4, 2, *extent, dtype=torch.complex64, generator=rng)
    w = weights.expand(4, 2, 3, 4)
    a = mr.Mix(w, (2, 3, 4))
    eye = torch.eye(12, dtype=torch.complex128)
    dense = torch.einsum("oip,pq->opiq", w.flatten(2).cdouble(), eye).reshape(48, 24)
    if adjoint:
        a, dense = a.H, dense.mH
    b = torch.randn(a.oshape, dtype=w.dtype, generator=rng)
    out = check_derivatives(a, b, dense, 2, method="direct", memory="12KiB")
    matrices = extent[0] * extent[1]
    assert out.tile == out.adjoint_tile
    assert out.tile > matrices and out.tile % matrices == 0
    assert out.peak_gram_bytes == 16 * 2**2 * matrices
    assert out.peak_planned_bytes <= 12 * 1024


def test_separate_matrix_and_vector_budgets(monkeypatch):
    weights = torch.eye(2).repeat(2, 1).view(4, 2, 1, 1).expand(4, 2, 3, 4)
    # Three distinct storage positions even when the values agree.
    weights = weights[:, :, :, :1].clone().expand(4, 2, 3, 4)
    a = mr.Mix(weights, (2, 3, 4))
    b = torch.ones(a.oshape, dtype=torch.complex64)
    task = mr.LeastSquares(a, b, 1)
    options = dict(precision="double", implicit=True)
    state = 4 * b.nbytes + 2 * 2 * 3 * 4 * 8
    matrix = 32 * 4 * 2 + 32 * 2**2 + 64 * 2
    vector = 16 * (2 * 2 + 6 * 4) + 64 * 5
    cap = state + 3 * matrix + 6 * vector
    calls = []
    original = torch.cholesky_solve

    def trace(rhs, factor):
        calls.append((tuple(rhs.shape), _stream.budget(b.device)))
        return original(rhs, factor)

    monkeypatch.setattr(torch, "cholesky_solve", trace)
    fit = mr.solve(task, memory=cap, **options)
    assert fit.tile == 6 and fit.peak_planned_bytes == cap
    assert calls == [((3, 2, 2), 0)] * 2
    smaller = mr.solve(task, memory=cap - 1, **options)
    assert smaller.tile == 3 and smaller.peak_planned_bytes == state + 3 * (
        matrix + vector
    )
    torch.testing.assert_close(smaller.x, fit.x)
    # Fully materialized input has no structural sharing.
    dense = mr.LeastSquares(mr.Mix(weights.contiguous(), a.ishape), b, 1)
    full = mr.solve(dense, memory=cap, **options)
    assert full.tile == (cap - state) // (matrix + vector) == 4
    torch.testing.assert_close(full.x, fit.x)
