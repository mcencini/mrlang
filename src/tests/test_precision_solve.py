"""Joint CPU choices for fixed Cartesian alias groups."""

import mrlang as mr
import pytest
import torch
from mrlang._precision_solve import solve_aliases
from test_least_squares_aliases import problem, weighted_grid


@pytest.mark.parametrize("kind", ["phase", "real", "complex"])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("precision", ["single", "double"])
def test_weighted_two_axis(kind, inverse, precision):
    a, b, maps, w = weighted_grid(kind, inverse=inverse)
    cost = 6**2 * (8 if precision == "single" else 16)
    out = solve_aliases(a, b, damp=4, precision=precision, max_gram_bytes=cost + 1)
    assert out.result.method == "direct" and out.precision == precision
    assert out.peak_gram_bytes == cost and out.refusals == ()
    # Independent dense reference for the original weighted Fourier encoding.
    n = maps[0].numel()
    eye = torch.eye(n, dtype=torch.complex128)
    basis = eye.view(n, 1, *a.ishape) * maps
    axes = (-2, -1)
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    y = transform(torch.fft.ifftshift(basis, dim=axes), dim=axes, norm="ortho")
    matrix = (w * torch.fft.fftshift(y, dim=axes)).flatten(1).T
    ref = torch.linalg.solve(
        matrix.mH @ matrix + 16 * eye, matrix.mH @ b.cdouble().flatten()
    )
    torch.testing.assert_close(
        out.result.x.flatten().cdouble(), ref, atol=1e-6, rtol=2e-5
    )


def test_precision_retry_and_pins():
    a, b, *_ = problem(2, 0, True, offset=1)
    original = mr.least_squares(a, b, method="direct", damp=0.005)
    with pytest.raises(FloatingPointError, match="weak shift"):
        solve_aliases(a, b, damp=0.005, precision="single")
    out = solve_aliases(a, b, damp=0.005, method="direct")
    assert out.precision == "double" and "weak shift" in out.refusals[0]
    assert torch.equal(out.result.x, original.x)
    with pytest.raises(FloatingPointError, match="weak shift"):
        solve_aliases(a, b, damp=0.005, method="direct", max_gram_bytes=32)
    cg = solve_aliases(a, b, damp=0.005, max_gram_bytes=32)
    assert cg.result.method == "cg" and cg.peak_gram_bytes == 32
    assert "weak shift" in cg.refusals[0] and "64 bytes" in cg.refusals[1]


def test_local_error_rejects_small_but_amplified_residual(monkeypatch):
    a, b, *_ = problem(2, 0, True, offset=1)
    original = torch.cholesky_solve

    def biased(rhs, factor):
        x = original(rhs, factor)
        if factor.dtype == torch.complex64:
            x.mul_(1 + 4e-6)
        return x

    monkeypatch.setattr(torch, "cholesky_solve", biased)
    # A relative residual near 4e-6 passes the 1e-5 residual check but
    # fails the shift-scaled error test on at least one group.
    out = solve_aliases(a, b, damp=0.5)
    assert out.precision == "double" and "local image error" in out.refusals[0]


def test_gram_and_vector_budgets():
    a, b, *_ = problem(2, 0, True, offset=1)
    cheap = solve_aliases(a, b, damp=1, max_gram_bytes=32)
    assert cheap.precision == "single" and cheap.peak_gram_bytes == 32
    with pytest.raises(MemoryError, match="64 bytes"):
        solve_aliases(a, b, damp=1, precision="double", max_gram_bytes=63)
    with pytest.raises(MemoryError, match="32 bytes"):
        solve_aliases(a, b, damp=1, method="direct", max_gram_bytes=31)
    state = b.nbytes + 4 * b[0].nbytes
    for budget in (dict(max_gram_bytes=31), dict(max_state_bytes=state)):
        cg = solve_aliases(a, b, damp=1, **budget)
        assert cg.result.method == "cg" and cg.precision is None
        assert cg.result.state_bytes == state and cg.peak_gram_bytes == 0
        assert cg.refusals
        torch.testing.assert_close(cg.result.x, cheap.result.x, atol=1e-5, rtol=2e-5)
    with pytest.raises(MemoryError):
        solve_aliases(a, b, damp=1, max_state_bytes=state - 1)
    with pytest.raises(ValueError, match="workspace"):
        solve_aliases(a, b, damp=1, method="direct", max_state_bytes=state)


def test_cg_and_input_guards():
    a, b, *_ = problem(2, 0, True)
    pinned = solve_aliases(a, b, damp=1, method="cg")
    assert pinned.result.method == "cg" and not pinned.refusals
    with pytest.raises(FloatingPointError, match="CG failed"):
        solve_aliases(a, b, damp=1, iters=1)
    for opts in (
        dict(method="cg", precision="single"),
        dict(precision="half"),
        dict(method="gmres"),
        dict(max_gram_bytes=True),
        dict(max_gram_bytes=-1),
    ):
        with pytest.raises(ValueError):
            solve_aliases(a, b, damp=1, **opts)
    with pytest.raises(ValueError, match="positive"):
        solve_aliases(a, b, damp=0)
    with pytest.raises(ValueError, match="fixed"):
        solve_aliases(a, b.clone().requires_grad_(), damp=1)
    with pytest.raises(ValueError, match="regular"):
        solve_aliases(mr.Diagonal(torch.ones_like(b)), b, damp=1)
