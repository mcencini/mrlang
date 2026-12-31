"""Weighted samples stay in native forward and adjoint solver programs."""

import pytest
import torch

import mrlang as mr
from mrlang import _runtime


@pytest.mark.parametrize("method", ["cg", "fista"])
@pytest.mark.parametrize("basis", [False, True])
@pytest.mark.parametrize("readout", [1, 3])
def test_sampled_fit(method, basis, readout, monkeypatch):
    if (
        _runtime.sampled_library("cpu") is None
        or _runtime.solver_library("cpu") is None
    ):
        pytest.skip("needs CPU sampling and solver modules")
    rng = torch.Generator().manual_seed(15124)

    def values(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.complex64)

    # Repeats, skipped places, padding, a batch of coils and complex phases.
    locations = torch.tensor([[2, 2, -1, 0], [4, 2, 1, -1], [1, 1, 0, 4]])
    if not basis:
        locations = locations.flatten()
    weights = values(*locations.shape)
    q = values(2, 3) if basis else None
    shape = (2, 2, 5) if basis else (2, 5)
    if readout > 1:
        shape += (readout,)
    op = mr.Sampled(
        locations[..., None], shape, ndim=1 + (readout > 1), weights=weights, basis=q
    )
    y = values(*shape)
    index = torch.eye(5, dtype=torch.complex128)[locations]
    index[locations == -1] = 0
    matrix = weights.cdouble()[..., None] * index
    if basis:
        matrix = torch.einsum("tsp,kt->tskp", matrix, q.cdouble())
    matrix = matrix.reshape(12, -1)
    # Couple adjacent samples to prevent reduction to a pointwise Gram.
    turn = mr.Roll(op.oshape, 1, -2 if readout > 1 else -1)
    part = op.H @ turn @ op
    scale = 0.1 / float(matrix.norm().square())
    normal = mr.Identity(shape) + scale * (part + part.H)
    shifted = matrix.reshape(-1, locations.shape[-1], matrix.shape[1]).roll(1, 1)
    t = matrix.mH @ shifted.reshape_as(matrix)
    h = torch.eye(matrix.shape[1]) + scale * (t + t.mH)
    rhs = y.cdouble().reshape(2, -1, readout)
    expected = torch.linalg.solve(h, rhs).reshape(shape)

    assert "stays in C++" in mr.solver_plan(normal, None, y)

    def fail(*args):
        pytest.fail("unexpected sampling callback inside solver")

    monkeypatch.setattr(mr.Sampled, "_apply_native", fail)
    if method == "cg":
        x = mr.cg(normal, y, iters=20, check=1, tol=1e-6)
    else:
        x = mr.fista(normal, y, mr.priors.L1(0.0), iters=24, step=0.8)
    torch.testing.assert_close(x, expected.cfloat(), atol=2e-5, rtol=3e-5)
