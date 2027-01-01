"""Separable FFTs too wide for a single grid of native passes."""

import itertools
import math

import mrlang as mr
import pytest
import torch
from mrlang import _apply, _composed
from mrlang._call import extension


def test_transform_stages_preserve_flat_indices():
    for rank in range(1, 9):
        shape = tuple(range(2, 2 + rank))
        for count in range(1, rank + 1):
            for axes in itertools.combinations(range(rank), count):
                stages = extension().transform_stages(shape, axes)
                seen = []
                for view, selected in stages:
                    assert math.prod(view) == math.prod(shape)
                    assert len(view) - selected[0] <= 3
                    for a in selected:
                        # Both length and stride of the original transformed axis.
                        original = shape.index(view[a])
                        assert math.prod(view[a + 1 :]) == math.prod(
                            shape[original + 1 :]
                        )
                        seen.append(original)
                assert tuple(sorted(seen)) == axes


@pytest.mark.parametrize(
    "shape,axes",
    [
        ((2, 0), (0,)),
        ((2, 2**62), (0,)),
        ((2, 3), (0, 0)),
        ((2, 3), (1, 0)),
        ((2, 3), (2,)),
    ],
)
def test_bad_stages(shape, axes):
    with pytest.raises((ValueError, RuntimeError), match="invalid transform"):
        extension().transform_stages(shape, axes)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize(
    "shape,axes",
    [
        ((3, 4, 5, 7), (0, 1, 2)),
        ((2, 3, 4, 5, 6), (0, 1, 2)),
        ((2, 3, 4, 5, 6), (1, 2, 3)),
        ((2, 4, 6, 8), (0, 1, 2, 3)),
        ((3, 4, 2, 5, 2, 3), (0, 2, 4)),
        ((3, 4, 2, 5, 2, 3, 2), (0, 1, 2, 3, 4, 5, 6)),
    ],
)
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_no_catalog_fft(monkeypatch, device, shape, axes, centered, inverse):
    monkeypatch.setattr(_apply, "_step", lambda *args: None)
    monkeypatch.setenv("MRLANG_COMPOSED", "1")
    f = mr.FFT(shape, axes, centered=centered)
    if inverse:
        f = f.H
    x = torch.randn((*shape, 2), dtype=torch.complex64, device=device)[..., 1]
    old = x.clone()
    plan = _apply._plan(f, x.device)
    assert len(plan.steps) >= 2
    assert all(isinstance(s.op, _composed.Composed) for s in plan.steps)
    y = f(x)
    torch.testing.assert_close(x, old, rtol=0, atol=0)
    ref = old.cpu().to(torch.complex128)
    if centered:
        ref = torch.fft.ifftshift(ref, dim=axes)
    fft = torch.fft.ifftn if inverse else torch.fft.fftn
    ref = fft(ref, dim=axes, norm="ortho")
    if centered:
        ref = torch.fft.fftshift(ref, dim=axes)
    torch.testing.assert_close(y.cpu(), ref.to(y.dtype), atol=5e-6, rtol=5e-6)


def test_stages_inside_weighted_normal(monkeypatch):
    monkeypatch.setattr(_apply, "_step", lambda *args: None)
    monkeypatch.setattr(_apply, "_there", lambda *args, **kwargs: False)
    monkeypatch.setenv("MRLANG_COMPOSED", "1")
    shape = (2, 3, 4, 5, 6)
    axes = (1, 2, 3)
    weights = torch.randn(shape, dtype=torch.complex64)
    x = torch.randn(shape, dtype=torch.complex64, requires_grad=True)
    f = mr.FFT(shape, axes, centered=False, inverse=True)
    normal = (mr.Diagonal(weights, shape) @ f).N
    y = normal(x)
    z = torch.fft.ifftn(x, dim=axes, norm="ortho") * weights.abs().square()
    ref = torch.fft.fftn(z, dim=axes, norm="ortho")
    torch.testing.assert_close(y, ref, atol=5e-6, rtol=5e-6)
    probe = torch.randn_like(y)
    (grad,) = torch.autograd.grad(y, x, probe)
    (expected,) = torch.autograd.grad(ref, x, probe)
    torch.testing.assert_close(grad, expected, atol=5e-6, rtol=5e-6)
