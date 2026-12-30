"""Retain normal operators across writes through aliases of their input tensors."""

from contextlib import nullcontext

import mrlang as mr
import pytest
import torch


def _reference(x, maps, basis, samples):
    # Apply the adjoint explicitly in double precision. Never ask the
    # compiled factors or their cached adjoints to compute the reference.
    image = maps.cdouble() * x.cdouble()
    lines = torch.fft.fft2(image, norm="ortho")
    frames = torch.einsum("fr,crzyx->cfzyx", basis.cdouble(), lines)
    weighted = frames * samples.cdouble().abs().square()
    back = torch.einsum("fr,cfzyx->crzyx", basis.cdouble().conj(), weighted)
    return (maps.cdouble().conj() * torch.fft.ifft2(back, norm="ortho")).sum(0)


@pytest.mark.parametrize("shape", [(7, 9), (8, 8)])
@pytest.mark.parametrize("explicit", [False, True])
def test_retained_normal_after_alias_writes(shape, explicit):
    rng = torch.Generator().manual_seed(412)

    def sample(*size):
        return torch.randn(size, dtype=torch.complex64, generator=rng)

    # Keep the views passed into the operators unchanged. All edits go
    # through a different view of the owner, including the broadcast mask.
    x = sample(3, 2, *shape)
    owners = [sample(2, 1, 2, *shape, 2), sample(9, 3, 2), sample(1, 9, 1, *shape, 2)]
    maps, basis, samples = (v[..., 0] for v in owners)
    coils = mr.Coils(maps, x.shape)
    fft = mr.FFT(coils.oshape, axes=(-2, -1), centred=False)
    mix = mr.Mix(basis, coils.oshape, axis=1)
    a = mr.Multiply(samples, mix.oshape) @ mix @ fft @ coils
    normal = a.H @ a if explicit else a.N
    pristine = [owner.clone() for owner in owners]
    previous = None
    for change in (None, 2, 1, 0, None):
        if change is not None:
            owners[change].select(-1, 0)[..., ::2].mul_(0.75 + 0.25j)
        elif previous is not None:
            for owner, before in zip(owners, pristine, strict=True):
                owner.copy_(before)
        expected = _reference(x, maps, basis, samples)
        if previous is not None:
            assert not torch.allclose(previous, expected)
        previous = expected
        for context in (
            nullcontext(),
            mr.memory(slab=1),
            mr.memory(budget=2**28),
            nullcontext(),
        ):
            arg = x.clone()
            with context:
                result = normal(arg)
            assert torch.equal(x, arg)
            torch.testing.assert_close(result, expected.cfloat(), rtol=5e-5, atol=5e-5)
        # The same retained operator supplies its input VJP, also after
        # restoring the original weights and leaving the memory contexts.
        v = sample(*x.shape)
        z = x.clone().requires_grad_()
        (got,) = torch.autograd.grad(normal(z), z, v)
        want = _reference(v, maps, basis, samples)
        torch.testing.assert_close(got, want.cfloat(), rtol=5e-5, atol=5e-5)
