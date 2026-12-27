"""The catalog's singleton broadcast marker means a real broadcast."""

import pytest
import torch

import mrlang as mr
from mrlang._linop import form


@pytest.mark.parametrize("shape", [(1, 10, 10), (1, 7, 6), (1, 8, 10, 12)])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_singleton_extent_is_not_a_broadcast(shape, storage):
    g = torch.Generator().manual_seed(887101)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    C = mr.Coils(maps, shape, storage=storage, _spatial_ndim=len(shape))
    other = mr.Coils(maps.expand(3, 2, *shape[1:]), (2, *shape[1:]), storage=storage)
    assert C._ones == ()
    assert form(C)[0] == form(other)[0]
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    want = C.weights
    if storage is not None:
        want = torch.view_as_complex(want.float())
    assert torch.allclose(C(x), want * x)


@pytest.mark.parametrize("shape", [(1, 10, 10), (1, 7, 6)])
def test_a_volume_with_one_plane_is_one_kernel(shape):
    g = torch.Generator().manual_seed(887102)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(shape, generator=g) < 0.6).float()
    A = mr.Sense(maps, mask=mask)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    a = maps.to(torch.complex128)
    axes = (-3, -2, -1)

    def fft(v, inverse=False):
        f = torch.fft.ifftn if inverse else torch.fft.fftn
        return torch.fft.fftshift(
            f(torch.fft.ifftshift(v, dim=axes), dim=axes, norm="ortho"), dim=axes
        )

    samples = fft(a * x.to(torch.complex128)) * mask
    back = (fft(samples * mask, True) * a.conj()).sum(0)
    for op, given, want in ((A, x, samples), (A.H, samples, back), (A.N, x, back)):
        assert "1 fused kernel" in op.plan("cpu"), op.plan("cpu")
        got = op(given.to(torch.complex64)).to(torch.complex128)
        assert (got - want).norm() / want.norm() < 1e-5


def test_actual_shared_map_is_stored_once():
    maps = torch.ones(3, 8, 10, dtype=torch.complex64)
    C = mr.Coils(maps, (5, 8, 10), _spatial_ndim=2)
    assert C._ones == (1,)
    assert C.weights.numel() == maps.numel()
    one = mr.Sense(maps, (1, 8, 10))
    assert one._factors()[-1]._ones == (1,)
    assert "1 fused kernel" in one.N.plan("cpu")


def test_generated_card_kernel_of_one_frame_on_host(tmp_path):
    from test_frontend import _host_line_kernel

    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(887103)
    shape = (1, 8, 10)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    C = mr.Coils(maps, shape, _spatial_ndim=2)
    F = mr.FFT(C.oshape, axes=(-2, -1))
    D = mr.Diagonal(torch.rand(8, 10, generator=g), C.oshape)
    N = C.H @ F.H @ D @ F @ C
    made = _host_line_kernel(N, tmp_path)
    if made is None:
        pytest.skip("needs the compiler and c++")
    fn, weights = made
    y = torch.empty_like(x)
    args = [v for w in map(resolved, weights) for v in _memref(w)]
    assert fn(*_memref(x), *args, *_memref(y)) == 0
    assert (y - N(x)).norm() / N(x).norm() < 1e-5


def test_generated_callback_of_a_singleton_spatial_axis(tmp_path, monkeypatch):
    from test_frontend import _host_line_kernel

    from mrlang import _apply, _runtime
    from mrlang._linop import resolved

    shape = (1, 7, 6)
    g = torch.Generator().manual_seed(887104)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps, mask=torch.rand(shape, generator=g))
    N = A.N
    # Callback kernels use the ordinary centered form at any length. This
    # is the same host test route as the generated volume callback tests,
    # including the half-period read in callbacks.cuh for odd lengths.
    monkeypatch.setattr(_apply, "form", lambda op, **kw: form(op, even=True))
    _runtime.runtime("cpu")
    made = _host_line_kernel(
        N, tmp_path, define=("MRLANG_LINES_LIBRARY", "MRLANG_LINES_CALLBACKS")
    )
    if made is None:
        pytest.skip("needs the compiler and c++")
    fn, weights = made
    y = torch.empty_like(x)
    args = [v for w in map(resolved, weights) for v in _apply._memref(w)]
    assert fn(*_apply._memref(x), *args, *_apply._memref(y)) == 0
    monkeypatch.undo()
    want = N(x)
    assert (y - want).norm() / want.norm() < 1e-5
