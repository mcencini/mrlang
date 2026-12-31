"""Packed sampling energies keep both complex phase and operand precision."""

import pytest
import torch

from mrlang._linop import Mix, Multiply, _gram


@pytest.mark.parametrize(
    "basis_type",
    [torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128],
)
@pytest.mark.parametrize(
    "mask_type",
    [torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128],
)
@pytest.mark.parametrize("varying", [True, False])
def test_packed_energy(mask_type, basis_type, varying):
    gen = torch.Generator().manual_seed(151254)
    basis = torch.randn(
        4, 3, *((5,) if varying else ()), dtype=basis_type, generator=gen
    )
    mask = torch.randn(4, 1, 5, dtype=mask_type, generator=gen)
    mix = Mix(basis, (3, 7, 5))
    w = Multiply(mask, mix.oshape)
    high = basis_type in (torch.float64, torch.complex128) or mask_type in (
        torch.float64,
        torch.complex128,
    )
    tol = 2e-12 if high else 4e-6
    m = mask.cdouble().expand(4, 7, 5)
    b = basis.cdouble().reshape(4, 3, -1).expand(4, 3, 5)
    for once in ([False] if mask.is_complex() else [True, False]):
        got = _gram(w, mix, once=once).weights
        assert got.is_complex() == basis.is_complex()
        assert got.real.dtype == (torch.float64 if high else torch.float32)
        energy = m if once else m.conj() * m
        dense = torch.einsum("fix,fyx,fjx->ijyx", b.conj(), energy, b)
        upper = torch.stack([dense[i, j] for j in range(3) for i in range(j + 1)])
        torch.testing.assert_close(got.cdouble(), upper, atol=tol, rtol=tol)
