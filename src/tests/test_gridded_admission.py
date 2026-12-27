"""Card gridded products must be admitted only for the geometry they emit."""

import pytest
import torch

import mrlang as mr
from mrlang import _coils, _gridded


@pytest.mark.parametrize("basis", [False, True])
def test_two_dimensional_coil_kernels_do_not_enter_volume_made(monkeypatch, basis):
    g = torch.Generator().manual_seed(887201)
    spatial = (12, 14)
    kernels = torch.randn(3, 5, 5, dtype=torch.complex64, generator=g)
    traj = (torch.rand(4, 17, 2, generator=g) - 0.5) * torch.tensor(spatial[::-1])
    if basis:
        rank = 2
        B = torch.randn(rank, 4, generator=g)
        image = (rank, *spatial)
        A = mr.Sense(kernels, image, traj=traj, basis=B, kernels=True)
    else:
        image = spatial
        A = mr.Sense(kernels, spatial, traj=traj, kernels=True)

    # Reach the card's *admission* code on the host. A 2-D Made cannot
    # exist in its catalog; even copying the kernels to the card for the
    # check would be needless memory. The old implementation reaches
    # this mocked transfer and then tries to zip three axes against two.
    transferred = []

    def on(self, device):
        transferred.append(device)
        return self

    monkeypatch.setattr(_coils.CoilKernels, "on", on)
    for op in (A, A.H):
        assert _gridded.whole(op, torch.device("cuda")) is None
    assert not transferred

    # Without the volume-only replacement, the existing solver's legal
    # coil-kernel path is still the operator the user specified.
    maps = _coils.kernels_to_maps(kernels, spatial)
    E = mr.Sense(maps, image, traj=traj, basis=B if basis else None)
    x = torch.randn(image, dtype=torch.complex64, generator=g)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    with mr.memory(slab=1):
        for got, want in ((A(x), E(x)), (A.H(y), E.H(y))):
            assert (got - want).norm() / want.norm() < 1e-5
