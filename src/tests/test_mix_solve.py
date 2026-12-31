"""Direct shifted Mix against dense columns and original native applications."""

import math
from typing import NamedTuple

import mrlang as mr
import pytest
import torch
from mrlang import _mix_solve, _stream
from mrlang._mix_solve import shifted


class Seen(NamedTuple):
    size: tuple[int, int]
    matrices: int
    tile: int
    single: bool
    budget: int


def small_solves(monkeypatch):
    """What the code in C++ is asked for from here on."""
    calls, run = [], _mix_solve._run

    def record(small, weak, pool, counts):
        matrices = math.prod(small.shape[small.shared : small.rank])
        size, budget = (small.rows, small.cols), _stream.budget(pool.device)
        calls.append(Seen(size, matrices, small.tile, bool(small.single), budget))
        run(small, weak, pool, counts)

    monkeypatch.setattr(_mix_solve, "_run", record)
    return calls


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
@pytest.mark.parametrize(
    "axis, tail, rows", [(0, 0, 2), (1, 1, 5), (0, 2, 4), (-1, 0, 1)]
)
def test_against_dense_and_operators(kind, axis, tail, rows):
    gen = torch.Generator().manual_seed(259)
    shape = (2, 3, 4)
    w = torch.randn(
        rows, shape[axis], *(shape[-tail:] if tail else ()), dtype=kind, generator=gen
    )
    w[:, 0] = 0  # singular unshifted
    b = (
        torch.randn(*reversed(shape), dtype=torch.complex64, generator=gen)
        .permute(2, 1, 0)
        .conj()
    )
    a = mr.Mix(w, shape, axis=axis)
    x = shifted(a, b, lam=0.25, tile=5)
    # Form the tiny full encoding from unit images independently of the tiling.
    basis = torch.eye(b.numel(), dtype=torch.complex128).reshape(-1, *shape)
    columns = torch.einsum(
        "oi...,bi...->bo...", w.cdouble(), basis.movedim(1 + axis % 3, 1)
    )
    dense = columns.flatten(1).mT
    exact = torch.linalg.solve(
        dense.mH @ dense + 0.25 * torch.eye(b.numel()), b.flatten().cdouble()
    )
    torch.testing.assert_close(x.flatten(), exact.cfloat(), rtol=2e-6, atol=1e-7)
    for result in (a.H(a(x)), a.N(x)):
        assert (result + 0.25 * x - b).norm() < 1e-5 * b.norm()


def test_tile_bounds_and_factor_reuse(monkeypatch):
    # Three repeated leading images and four shared positions following
    # the contraction. Weights also broadcast along one stored axis.
    shape = (3, 2, 4, 2, 5)
    w = torch.eye(2)[:, :, None, None].expand(2, 2, 2, 5)
    a = mr.Mix(w, shape, axis=1)
    b = torch.ones(shape, dtype=torch.complex64)
    calls = small_solves(monkeypatch)
    x = shifted(a, b, lam=1.0, tile=4)
    torch.testing.assert_close(x, b / 2)
    # Both trailing axes have zero stride: one matrix.
    assert [(c.matrices, c.tile) for c in calls] == [(1, 4)]
    assert a._spread._full is None


def test_reject_unsupported_encodings_and_inputs():
    w = torch.eye(3)
    b = torch.ones(3, dtype=torch.complex64)
    with pytest.raises(TypeError):
        shifted(mr.Diagonal(b), b, lam=1.0)
    for a in (
        mr.Mix(torch.ones(6), b.shape, packed=True),
        mr.Mix(w, b.shape, storage=torch.bfloat16),
        mr.Mix(w, b.shape, mirrored=1),
        mr.Mix(w.clone().requires_grad_(), b.shape),
    ):
        with pytest.raises(ValueError):
            shifted(a, b, lam=1.0)
    a = mr.Mix(w, b.shape)
    for invalid in (b.real, b[None], b.clone().requires_grad_()):
        with pytest.raises(ValueError):
            shifted(a, invalid, lam=1.0)
    for lam in (0, -1, 1e-40, float("inf"), float("nan"), torch.tensor(0.1)):
        with pytest.raises(ValueError, match="shift"):
            shifted(a, b, lam=lam)
    for bad in (dict(tile=0), dict(tile=True), dict(tol=0.0), dict(tol=float("nan"))):
        with pytest.raises(ValueError):
            shifted(a, b, lam=1.0, **bad)


def test_failed_numerics_never_change_the_shift_or_return_a_partial_answer():
    b = torch.ones(2, dtype=torch.complex64)
    a = mr.Mix(torch.eye(2), b.shape)
    with pytest.raises(FloatingPointError, match="residual"):
        shifted(a, b, lam=2.0, tol=1e-12)  # 1/3 is not representable in FP32
    with pytest.raises(FloatingPointError, match="right side"):
        shifted(a, b * float("inf"), lam=1.0)
    with pytest.raises(FloatingPointError, match="matrix"):
        shifted(mr.Mix(torch.eye(2) * float("nan"), b.shape), b, lam=1.0)
    # This shift rounds away even in double precision for the rank-one Gram.
    with pytest.raises(FloatingPointError, match="Cholesky"):
        shifted(mr.Mix(torch.ones(1, 2), b.shape), b, lam=1e-25)


def test_zero_stride_spatial_axis_matches_materialized_operator():
    # The middle spatial coordinate is shared, but adjacent columns differ.
    gen = torch.Generator().manual_seed(259)
    w = torch.randn(6, 3, 1, 7, generator=gen, dtype=torch.complex64).expand(6, 3, 5, 7)
    b = torch.randn(4, 3, 5, 7, generator=gen, dtype=torch.complex64)
    shared = mr.Mix(w, b.shape, axis=1)
    full = mr.Mix(w.contiguous(), b.shape, axis=1)
    x = shifted(shared, b, lam=1.0, tile=8)
    assert w.stride(2) == 0 and shared._spread._full is None
    torch.testing.assert_close(x, shifted(full, b, lam=1.0, tile=11))
    for a in (shared, full):
        assert (a.H(a(x)) + x - b).norm() <= 1e-5 * b.norm()


def test_row_gains_require_a_positive_value_per_projected_channel():
    a = mr.Mix(torch.ones(3, 2), (2,))
    b = torch.ones(3, dtype=torch.complex64)
    gains = torch.ones(3, dtype=torch.float64)
    for invalid in (
        gains.float(),
        gains[:-1],
        gains * 0,
        -gains,
        gains * float("inf"),
        gains.clone().requires_grad_(),
    ):
        with pytest.raises(ValueError, match="positive gains"):
            shifted(a, b, lam=0.1, project="rhs", row_gain=invalid)
    # A sensitivity RHS lives in the domain, with no projection.
    gains = torch.tensor([0.75, 1, 2], dtype=torch.float64)
    x = shifted(a, b[:2], lam=0.1, row_gain=gains)
    torch.testing.assert_close(x, b[:2] / (2 * gains.square().sum() + 0.1))


@pytest.mark.parametrize("tile", [2, 6, 17])
def test_interleaved_sharing_keeps_distinct_matrices(tile, monkeypatch):
    rng = torch.Generator().manual_seed(809)
    weights = torch.randn(5, 3, 2, 1, 3, 1, generator=rng, dtype=torch.complex64)
    w = weights.expand(5, 3, 2, 4, 3, 5)
    b = torch.randn(2, 3, 2, 4, 3, 5, generator=rng, dtype=w.dtype).flip(2).conj()
    a = mr.Mix(w, b.shape, axis=1)
    calls = small_solves(monkeypatch)
    x = shifted(a, b, lam=2, tile=tile)
    assert [(c.matrices, c.tile) for c in calls] == [(6, tile)]
    assert a._spread._full is None
    # Use torch's independent broadcasted solves on all logical sites.
    m = w.movedim((0, 1), (-2, -1)).cdouble()
    expected = torch.linalg.solve(
        m.mH @ m + 2 * torch.eye(3), b.movedim(1, -1).cdouble().unsqueeze(-1)
    )
    torch.testing.assert_close(x, expected.squeeze(-1).movedim(-1, 1).cfloat())


@pytest.mark.parametrize("cols", [3, 8, 9, 13, 16, 17])
@pytest.mark.parametrize("rows", [5, 21])
@pytest.mark.parametrize("project", [None, "rhs", "solution"])
def test_a_shared_matrix_of_any_size(cols, rows, project):
    """The answers are checked by the matrix of the equation, which is kept beside its
    factor; up to 16 unknowns lie with the thread."""
    g = torch.Generator().manual_seed(cols + 100 * rows)
    w = torch.randn(rows, cols, dtype=torch.complex64, generator=g)
    b = torch.randn(rows if project == "rhs" else cols, 37, dtype=w.dtype, generator=g)
    got = _mix_solve.shifted(mr.Mix(w, (cols, 37)), b, lam=0.3, project=project)
    M, t = w.cdouble(), b.cdouble()
    t = M.mH @ t if project == "rhs" else t
    want = torch.linalg.solve(M.mH @ M + 0.3 * torch.eye(cols), t)
    want = M @ want if project == "solution" else want
    assert (got - want).norm() < 1e-6 * want.norm()
