"""Fixed development regressions for installed CPU and CUDA modules (#151)."""

import pytest
import torch

import mrlang as mr
from mrlang import _composed
from mrlang._linop import _Compose
from mrlang._sampled import Sampled

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("kind", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("adjoint", [False, True])
def test_padded_multicoil(kind, weighted, adjoint):
    """#968. Cross coil boundaries with repeated positions and padding."""
    device = torch.empty(0, device=kind).device
    g = torch.Generator().manual_seed(151968)

    def values(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.complex64).to(device)

    shape = (5, 3, 6, 8)
    basis = values(3, 5)
    weights = values(5, 19) if weighted else None
    pos = torch.arange(95).view(5, 19) % 29
    table = torch.stack([pos // 8, pos % 8], dim=-1)
    table[:, ::4] = -1
    sampled = Sampled(table.to(device), shape, 2, weights, basis)
    op = _Compose([sampled.H if adjoint else sampled], simple=True)
    x = values(*op.ishape)
    saved = x.clone()
    # Independently assemble a rectangular complex128 matrix.
    matrix = torch.zeros(95, 3, 48, dtype=torch.complex128)
    for i, (row, column) in enumerate(table.reshape(-1, 2).tolist()):
        if row >= 0:
            matrix[i, :, 8 * row + column] = basis[:, i // 19].cpu().cdouble()
    if weighted:
        matrix *= weights.cpu().cdouble().reshape(-1, 1, 1)
    matrix = matrix.flatten(1)
    want = x.cpu().cdouble().flatten(1) @ (matrix.conj() if adjoint else matrix.T)
    want = want.reshape(op.oshape).to(device)
    ways = _composed.ways(op, device, lacking=False)
    names = [name for name, way in ways.items() if not isinstance(way, str)]
    assert names, ways
    for name in names:
        run = _composed.composed(op, device, name)
        for add in (False, True):
            out = values(*op.oshape)
            expected = want + out if add else want
            if not add:
                out.fill_(float("nan"))
            actual = run._apply_native(x, out, add=add)
            torch.testing.assert_close(actual, expected.cfloat(), atol=3e-5, rtol=3e-5)
            assert torch.equal(x, saved)


@pytest.mark.parametrize("kind", DEVICES)
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("schedule", ["lines", "sets"])
def test_staged_unit_plan(kind, rank, schedule):
    """#956. A slot of zeros during planning must not specialize its product."""
    g = torch.Generator().manual_seed(22)
    shape = (16, 12, 16)
    basis = torch.randn(rank, 5, generator=g).to(kind) if rank else None
    scale = torch.tensor(shape[::-1], dtype=torch.float32)
    traj = (torch.rand(*((5,) if rank else ()), 700, 3, generator=g) - 0.5) * scale
    maps = torch.randn(2, *shape, dtype=torch.complex64, generator=g).to(kind)
    x = torch.randn(
        *((rank,) if rank else ()), *shape, dtype=torch.complex64, generator=g
    ).to(kind)

    def made():
        op = mr.Sense(maps, traj=traj.to(kind), basis=basis, toeplitz=schedule)
        nufft = next(f for f in op._factors() if isinstance(f, mr.NUFFT))
        nufft._splits, nufft._stream_sets = 3, True
        return op.N

    first, direct = made(), made()
    for slot in first._slots():
        slot.zero_()
    assert "host memory" in first.plan()
    for data in (x, x.flip(-1)):
        expected = direct(data)
        assert (first(data) - expected).norm() <= 1e-5 * expected.norm()
