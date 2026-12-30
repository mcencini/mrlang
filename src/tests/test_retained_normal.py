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


@pytest.mark.parametrize("kind", ["coils", "sense", "sampled"])
@pytest.mark.parametrize("build_inside", [False, True])
@pytest.mark.parametrize("call_inside", [False, True])
def test_versioned_copy_inside_inference(kind, build_inside, call_inside):
    shape = (6, 8)
    with torch.inference_mode():
        source = torch.ones(3, *shape, dtype=torch.complex64)
        pattern = torch.ones(shape)
        with torch.inference_mode(False):
            maps = source.clone()
            mask = pattern.clone()
    assert source.is_inference() and not maps.is_inference()
    assert not mask.is_inference()
    with torch.inference_mode(build_inside):
        if kind == "coils":
            op = mr.Coils(maps, shape)
        else:
            op = mr.Sense(maps, mask=mask if kind == "sampled" else None)
        normal, product = op.N, op.H @ op

    x = torch.randn(shape, dtype=maps.dtype, generator=torch.Generator().manual_seed(7))
    for factor, weight in [(None, None), (2, None), (None, 0.5), (1, 1)]:
        with torch.inference_mode():
            if factor is not None:
                source[0, ::2].fill_(factor)
                maps.copy_(source)
            if weight is not None:
                pattern[1::2].fill_(weight)
                mask.copy_(pattern)
        with torch.inference_mode(call_inside):
            coils = source.cdouble()
            projected = coils * x.cdouble()
            if kind == "sampled":
                # Even extents: the two spatial shifts cancel for a normal.
                # Shift the mask to the uncentred FFT frequency order.
                k = torch.fft.fft2(projected, norm="ortho")
                k *= torch.fft.ifftshift(pattern.double()).square()
                projected = torch.fft.ifft2(k, norm="ortho")
            expected = (coils.conj() * projected).sum(0).cfloat()
            for n in (normal, product, op.N):
                torch.testing.assert_close(n(x), expected, atol=1e-5, rtol=1e-5)


def _sparse_normal(x, maps, places, weights):
    # Accumulate per-sample powers, including repeated locations, before
    # applying the adjoint. Masked samples must contribute nothing.
    kept = places >= 0
    power = torch.zeros(x.numel(), dtype=torch.double)
    power.scatter_add_(0, places[kept].long(), weights[kept].cdouble().abs().square())

    def centered(transform, field):
        axes = (-2, -1)
        moved = torch.fft.ifftshift(field, dim=axes)
        return torch.fft.fftshift(transform(moved, norm="ortho"), dim=axes)

    coils = maps.cdouble()
    lines = centered(torch.fft.fft2, coils * x.cdouble())
    back = centered(torch.fft.ifft2, lines * power.view_as(x))
    return (coils.conj() * back).sum(0).cfloat()


@pytest.mark.parametrize("inference", [False, True])
def test_retained_sparse_sense(inference):
    rng = torch.Generator().manual_seed(412)

    def sample(*size):
        return torch.randn(size, dtype=torch.complex64, generator=rng)

    x = sample(5, 6)
    maps = sample(3, *x.shape, 2)
    weights = sample(6, 2)
    places = torch.tensor([0, 2, 2, -1, 29, 4], dtype=torch.int32)
    saved = [a.clone() for a in (maps, weights, places)]
    m, w = maps[..., 0], weights[:, 0]
    with torch.inference_mode(inference):
        op = mr.Sense(m, places=places, weights=w)
        normal, product = op.N, op.H @ op

        def check():
            ref = _sparse_normal(x, m, places, w)
            for context in (nullcontext(), mr.memory(slab=1)):
                with context:
                    for retained in (normal, product, op.N):
                        torch.testing.assert_close(
                            retained(x), ref, rtol=5e-5, atol=5e-5
                        )
            return ref

        original = check()
        weights[3, 0] *= 11
        torch.testing.assert_close(check(), original)
        weights[1, 0] *= 2
        weighted = check()
        assert not torch.allclose(weighted, original)
        maps[0, :, ::2, 0] *= 2
        remapped = check()
        assert not torch.allclose(remapped, weighted)
        places.view(2, 3)[0, 1] = 11
        assert not torch.allclose(check(), remapped)
        for owner, before in zip((maps, weights, places), saved, strict=True):
            owner.copy_(before)
        torch.testing.assert_close(check(), original)
