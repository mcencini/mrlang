"""The packed normal rewrite must respect the operands' stored precision."""

import mrlang as mr
import pytest
import torch
from mrlang._linop import _gram


@pytest.mark.parametrize(
    "mask_dtype,basis_dtype,once",
    [
        (torch.bfloat16, torch.complex64, False),
        (torch.bfloat16, torch.complex64, True),
        (torch.bfloat16, torch.complex128, False),
        (torch.bfloat16, torch.complex128, True),
        (torch.float32, torch.float64, False),
        (torch.float32, torch.complex128, False),
        (torch.float64, torch.complex64, False),
        (torch.float64, torch.bfloat16, True),
        (torch.complex64, torch.bfloat16, False),
        (torch.float32, torch.float32, False),
        (torch.float32, torch.complex64, False),
    ],
)
@pytest.mark.parametrize("varying", [False, True])
def test_packed_normal_preserves_precision(mask_dtype, basis_dtype, once, varying):
    frames, count, spatial = 4, 2, (3, 5)
    rng = torch.Generator().manual_seed(7)
    shape = (frames, 1, spatial[-1])
    m = torch.randn(shape, dtype=torch.float64, generator=rng)
    if mask_dtype.is_complex:
        m = m + 1j * torch.randn(shape, dtype=torch.float64, generator=rng)
    m = m.to(mask_dtype).expand(frames, *spatial)
    shape = (frames, count, spatial[-1]) if varying else (frames, count)
    B = torch.randn(shape, dtype=torch.float64, generator=rng)
    if basis_dtype.is_complex:
        B = B + 1j * torch.randn(shape, dtype=torch.float64, generator=rng)
    B = B.to(basis_dtype)
    mask = mr.Diagonal(m)
    basis = mr.Mix(B, (count, *spatial))
    gram = _gram(mask, basis, once=once)

    # Independent reference, using the *stored* coefficients, even when they
    # had been explicitly rounded to BF16. No precision loss beyond that.
    m = m.to(torch.complex128 if m.is_complex() else torch.float64)
    energy = m if once else m.abs().square()
    B_ref = B.to(torch.complex128).reshape(
        frames, count, 1, spatial[-1] if varying else 1
    )
    W = torch.stack(
        [
            (B_ref[:, lo].conj() * B_ref[:, hi] * energy).sum(0)
            for hi in range(count)
            for lo in range(hi + 1)
        ]
    )
    double = any(
        d in (torch.float64, torch.complex128) for d in (mask_dtype, basis_dtype)
    )
    if basis_dtype.is_complex:
        dtype = torch.complex128 if double else torch.complex64
    else:
        dtype = torch.float64 if double else torch.float32
        W = W.real
    assert gram.packed and gram.ishape == gram.oshape == (count, *spatial)
    assert gram.weights.dtype == dtype
    tol = 1e-12 if double else 3e-6
    torch.testing.assert_close(gram.weights, W.to(dtype), rtol=tol, atol=tol)


def test_bfloat16_sampling_and_complex_basis_normal():
    """The ordinary optimized product agrees with explicit forward/adjoint."""
    rng = torch.Generator().manual_seed(18)
    spatial = (4, 6)
    B = mr.Mix(torch.randn(4, 2, dtype=torch.complex64, generator=rng), (2, *spatial))
    m = torch.randn(B.oshape, dtype=torch.float32, generator=rng).to(torch.bfloat16)
    A = mr.Sampling(m) @ B
    x = torch.randn(B.ishape, dtype=torch.complex64, generator=rng)
    torch.testing.assert_close(A.N(x), A.H(A(x)), rtol=1e-5, atol=1e-5)
