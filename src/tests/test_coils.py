"""Coil maps kept as k-space kernels (_coils.py)."""

import mrlang as mr
import pytest
import torch


@pytest.mark.parametrize("rank", [1, 4])
def test_a_slab_of_maps_made_from_kernels_is_one_kernel(rank, monkeypatch):
    """The maps of a slab and their adjoint are one operand, so the slab's normal
    has the kernels of the whole operator (as two operands it ran in
    pieces: 174 ms instead of bartorch's 112 on the A40, gridded, 256^3)."""
    from mrlang import _apply

    g = torch.Generator().manual_seed(4)
    n, coils = (8, 10, 12), 3
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    image = n if rank == 1 else (rank, *n)
    if rank == 1:
        mask = (torch.rand(n, generator=g) < 0.4).float()
        S = mr.Sampling(mask, (coils, *n))
    else:
        at = [torch.randint(0, k, (20, 30), generator=g) for k in n]
        basis = torch.randn(rank, 20, generator=g)
        S = mr.Sampled(torch.stack(at, -1), (coils, *image), ndim=3, basis=basis)
    d = len(image)
    F = mr.FFT((coils, *image), axes=tuple(range(d - 2, d + 1)))
    N = (S @ F @ mr.CoilKernels(mr.coil_kernels(maps, 6), image)).N
    x = torch.randn(image, dtype=torch.complex64, generator=g)
    want, asked, kernel = N(x), [], _apply.kernel

    def counted(text, *args, **more):
        asked.append(text)
        return kernel(text, *args, **more)

    monkeypatch.setattr(_apply, "kernel", counted)
    with mr.memory(slab=1):
        got = N(x)
    assert (got - want).norm() <= 1e-5 * want.norm()
    assert len(asked) == coils and len(set(asked)) == 1
