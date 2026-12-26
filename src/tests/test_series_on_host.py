"""Flat images whose patterns are alike along the readout, without the transform
there (runtime/cuda/lines/series.cuh, _layout.series)."""

import mrlang as mr
import pytest
import torch
from mrlang import _layout, _runtime
from mrlang._apply import _memref, form
from mrlang._coils import CoilKernels, kernels_to_maps
from mrlang._linop import FFT, Spread, _Compose, resolved
from mrlang._shape import Permute, Reshape
from test_columns_on_host import KEEP, WAYS, _rel, cplx, lines
from test_frontend import _host_line_kernel

SHAPES = [(5, 12, 40), (3, 9, 21), (2, 32, 7)]


def series(maps, w, shape, storage=None):
    C = mr.Coils(maps, shape, storage=storage)
    F = FFT(C.oshape, axes=(2,), centred=False)
    return C.H @ F.H @ _layout._Lines(w, C.oshape) @ F @ C


def with_matrix(maps, packed, shape, storage=None):
    ones = tuple(d for d in (1, 2) if maps.shape[d] == 1)
    if storage is not None:
        maps = torch.view_as_real(maps).to(storage)
    C = _layout._Placed(maps, shape, storage is not None, ones)
    F = FFT(C.oshape, axes=(3,), centred=False)
    return C.H @ F.H @ _layout._LineMix(packed, C.oshape) @ F @ C


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("own", [False, True], ids=["one set of maps", "maps each"])
@pytest.mark.parametrize("storage", [None, torch.bfloat16], ids=["full", "pairs"])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_kernel_is_the_product(shape, storage, own, way, tmp_path):
    maps, w = cplx(3, shape[0] if own else 1, *shape[1:]), 0.2 + lines(shape)
    A = series(maps, w, shape, storage)
    made = _host_line_kernel(A, tmp_path, *WAYS[way])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = [a for v in weights for a in _memref(resolved(v))]
    x = cplx(*shape, seed=1)
    if storage is not None:  # as the maps are in half precision
        half = torch.view_as_real(maps).to(storage).to(torch.float32)
        maps = torch.view_as_complex(half)
    k = torch.fft.fft((maps * x).to(torch.complex128), dim=2) * w
    want = (maps.conj() * torch.fft.ifft(k, dim=2)).sum(0)

    y = torch.full(shape, 7 + 0j)
    if way != "processor" and shape[1] % 2:  # a length that a card leaves alone
        assert fn(*_memref(x), *given, *_memref(y)) == 1
        assert torch.equal(y, torch.full(shape, 7 + 0j))
        return
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6
    # Added to what is there, and over its own input.
    there, tune = cplx(*shape, seed=6), fn.library.mrlang_lines_tune
    y = there.clone()
    assert tune(KEEP, 1) == 0
    try:
        assert fn(*_memref(x), *given, *_memref(y)) == 0
    finally:
        assert tune(KEEP, 0) == 1
    assert _rel(y, there + want) < 1e-6
    assert fn(*_memref(x), *given, *_memref(x)) == 0
    assert _rel(x, want) < 1e-6


def hermitian(rank, *rest, real=True, seed=4):
    """Packed matrices, and the same in full."""
    g = torch.Generator().manual_seed(seed)
    dtype = torch.float32 if real else torch.complex64
    a = torch.randn(rank, rank, *rest, dtype=dtype, generator=g)
    a = a + a.transpose(0, 1).conj()
    return torch.stack([a[i, j] for j in range(rank) for i in range(j + 1)]), a


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("real", [True, False], ids=["real", "complex"])
@pytest.mark.parametrize("own", [False, True], ids=["one set of maps", "maps each"])
@pytest.mark.parametrize("storage", [None, torch.bfloat16], ids=["full", "pairs"])
@pytest.mark.parametrize("shape", [(4, 3, 12, 40), (2, 1, 32, 7), (7, 2, 9, 21)])
def test_coefficients_with_a_matrix_across_them(
    shape, storage, own, real, way, tmp_path
):
    rank, images, lines, _ = shape
    maps = cplx(3, 1, images if own else 1, *shape[2:])
    packed, w = hermitian(rank, images, lines, 1, real=real)
    A = with_matrix(maps, packed, shape, storage)
    made = _host_line_kernel(A, tmp_path, *WAYS[way])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = [a for v in weights for a in _memref(resolved(v))]
    x = cplx(*shape, seed=1)
    if storage is not None:
        half = torch.view_as_real(maps).to(storage).to(torch.float32)
        maps = torch.view_as_complex(half)
    k = torch.fft.fft((maps * x).to(torch.complex128), dim=3)
    k = torch.einsum("ij...,cj...->ci...", w.to(k.dtype), k)
    want = (maps.conj() * torch.fft.ifft(k, dim=3)).sum(0)

    y = torch.full(shape, 7 + 0j)
    if way != "processor" and lines % 2:  # a length that a card leaves alone
        assert fn(*_memref(x), *given, *_memref(y)) == 1
        assert torch.equal(y, torch.full(shape, 7 + 0j))
        return
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6
    there, tune = cplx(*shape, seed=6), fn.library.mrlang_lines_tune
    y = there.clone()
    assert tune(KEEP, 1) == 0
    try:
        assert fn(*_memref(x), *given, *_memref(y)) == 0
    finally:
        assert tune(KEEP, 0) == 1
    assert _rel(y, there + want) < 1e-6
    assert fn(*_memref(x), *given, *_memref(x)) == 0
    assert _rel(x, want) < 1e-6


@pytest.fixture
def kernels_there(monkeypatch):
    """As with every kernel of a card built."""
    monkeypatch.setattr(_runtime, "lines", lambda: True)
    monkeypatch.setattr(_runtime, "transforms", lambda n: n % 2 == 0)
    monkeypatch.setattr(_runtime, "series_fits", lambda n, rank: n % 2 == 0)
    monkeypatch.setattr(_runtime, "line_kernel", lambda op, device: True)
    monkeypatch.setattr(_layout, "_elsewhere", lambda maps, device: False)


def encoded(maps, mask, shape, centred=True):
    C = mr.Coils(maps, shape)
    F = FFT(C.oshape, axes=(2, 3), centred=centred)
    return mr.Sampling(mask, C.oshape) @ F @ C


def by_hand(A, maps, x):
    """What the operator without the transform along the readout stands for."""
    F, K = A._factors()[3], A._factors()[2]
    assert type(K) is _layout._Lines and F.axes == (2,) and not F.centered
    k = torch.fft.fft((maps * x).to(torch.complex128), dim=2) * K.weights
    return (maps.conj() * torch.fft.ifft(k, dim=2)).sum(0)


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("own", [False, True], ids=["one set of maps", "maps each"])
def test_the_readout_is_dropped(own, centred, kernels_there):
    shape, card = (5, 12, 20), torch.device("cuda")
    maps, x = cplx(3, 5 if own else 1, 12, 20), cplx(*shape, seed=1)
    A = encoded(maps, lines(shape), shape, centred)
    want = A.H(A(x))
    made = _layout.apart(A.N, card)
    assert made._in_lines and made._whole
    assert made._factors()[2].weights.numel() == 60  # one number a line
    assert _rel(by_hand(made, maps, x), want) < 1e-6
    # Written out for every sample, it is found as well.
    whole = encoded(maps, lines(shape).expand(shape).contiguous(), shape, centred).N
    assert _rel(by_hand(_layout.apart(whole, card), maps, x), want) < 1e-6


def test_a_series_with_axes_of_size_one(kernels_there):
    A = mr.Sense(cplx(3, 12, 20), mask=lines((5, 12, 20)), basis=(None,))
    made = _layout.apart(A.N, torch.device("cuda"))
    assert made._in_lines and made._whole and made.ishape == A.ishape
    assert any(type(f) is _layout._Lines for f in made._factors())


def test_what_is_no_such_series_stays(kernels_there):
    shape, card = (5, 12, 20), torch.device("cuda")
    maps = cplx(3, 1, 12, 20)
    samples = (torch.rand(shape) < 0.5).float()  # other samples in every line
    assert _layout.series(encoded(maps, samples, shape).N, card) is None
    odd = (5, 9, 20)  # lines whose transform a card leaves to a library
    assert _layout.series(encoded(cplx(3, 1, 9, 20), lines(odd), odd).N, card) is None
    C = mr.Coils(maps, shape)
    F = FFT(C.oshape, axes=(2, 3))
    turned = mr.Diagonal(cplx(5, 12, 1), C.oshape)
    assert _layout.series(_Compose([C.H, F.H, turned, F, C]), card) is None


def series_by_hand(A, maps, x):
    """The same with coefficients: ``maps`` over (coils, coefficients, images, y, x)."""
    core = [f for f in A._factors() if not isinstance(f, Reshape | Permute)]
    F, K, C = core[3], core[2], core[4]
    assert type(K) is _layout._LineMix and F.axes == (3,) and not F.centered
    w, rank, x = K.weights, C.ishape[0], x.reshape(C.ishape)
    full = torch.zeros(rank, rank, *w.shape[1:], dtype=torch.complex128)
    for j in range(rank):
        for i in range(j + 1):
            full[i, j] = w[i + j * (j + 1) // 2]
            full[j, i] = full[i, j].conj()
    k = torch.fft.fft((maps * x).to(torch.complex128), dim=3)
    k = torch.einsum("ij...,cj...->ci...", full, k)
    return (maps.conj() * torch.fft.ifft(k, dim=3)).sum(0)


@pytest.mark.parametrize("real", [True, False], ids=["real", "complex"])
def test_a_slice_with_a_temporal_basis(real, kernels_there):
    basis = torch.linalg.qr(cplx(9, 3))[0].mT.contiguous()
    basis = basis.real.contiguous() if real else basis
    maps, x = cplx(4, 12, 20), cplx(3, 12, 20, seed=1)
    A = mr.Sense(maps, mask=lines((9, 12, 20)), basis=basis)
    made = _layout.apart(A.N, torch.device("cuda"))
    assert made._in_lines and made._whole and made.ishape == A.ishape
    y = series_by_hand(made, maps[:, None, None], x)
    assert _rel(y.reshape(x.shape), A.H(A(x))) < 1e-6


def test_contrasts_with_a_temporal_basis(kernels_there):
    basis = torch.linalg.qr(torch.randn(9, 3))[0].T.contiguous()
    maps, x = cplx(4, 12, 20), cplx(3, 5, 12, 20, seed=1)
    mask = (torch.rand(9, 5, 12, 1) < 0.5).float()
    A = mr.Sense(maps, mask=mask, basis=(basis, None))
    made = _layout.apart(A.N, torch.device("cuda"))
    assert made._in_lines and made._whole and made.ishape == A.ishape
    # One set of maps, not one for each contrast.
    (C,) = (f for f in made._factors() if type(f) is _layout._Placed)
    assert C.weights.shape == (4, 1, 1, 12, 20)
    y = series_by_hand(made, maps[:, None, None], x)
    assert _rel(y.reshape(x.shape), A.H(A(x))) < 1e-6


def test_contrasts_go_together_where_whole_lines_are_sampled(monkeypatch):
    basis = (torch.linalg.qr(torch.randn(9, 3))[0].T.contiguous(), None)
    monkeypatch.setattr(_layout, "takes_with_basis", lambda *a: True)
    monkeypatch.setattr(Spread, "LEAST", 0)  # as if they were large
    alone = torch.rand(9, 5, 12, 20) < 0.5
    maps, whole = cplx(4, 12, 20), alone[..., :1].expand(alone.shape)
    together = []
    for mask in (whole[..., :1], whole.contiguous(), alone):
        A = mr.Sense(maps, mask=mask.float(), basis=basis)
        together.append(any(isinstance(f, mr.Coils) for f in A.N._factors()))
        x = cplx(*A.ishape, seed=1)
        assert _rel(A.N(x), A.H(A(x))) < 1e-6
    assert together == [True, True, False]


def test_slices_with_a_temporal_basis(kernels_there):
    shape = (3, 5, 12, 20)
    maps, x = cplx(4, 1, *shape[1:]), cplx(*shape, seed=1)
    packed, _ = hermitian(3, 5, 12, 1)
    C = mr.Coils(maps, shape)
    F = FFT(C.oshape, axes=(3, 4))
    K = mr.Mix(packed.expand(6, *shape[1:]), C.oshape, axis=1, packed=True)
    N = C.H @ F.H @ K @ F @ C
    made = _layout.apart(N, torch.device("cuda"))
    assert _rel(series_by_hand(made, maps, x), N(x)) < 1e-6


def test_maps_of_every_slice_in_host_memory(kernels_there, monkeypatch):
    shape, card = (5, 12, 20), torch.device("cuda")
    monkeypatch.setattr(
        _layout, "_elsewhere", lambda maps, d: maps.device.type != d.type
    )
    own, one = cplx(3, *shape), cplx(3, 1, 12, 20)
    assert _layout.series(encoded(own, lines(shape), shape).N, card) is None
    assert _layout.series(encoded(one, lines(shape), shape).N, card) is not None


def test_a_matrix_of_every_sample_stays(kernels_there):
    basis = torch.linalg.qr(torch.randn(9, 3))[0].T.contiguous()
    mask = (torch.rand(9, 12, 20) < 0.5).float()
    A = mr.Sense(cplx(4, 12, 20), mask=mask, basis=basis)
    assert _layout.series(A.N, torch.device("cuda")) is None


@pytest.mark.parametrize("basis", [False, True], ids=["frames", "basis"])
def test_maps_kept_as_kernels(basis, kernels_there):
    kernels, rank = cplx(4, 6, 6), 3 if basis else 9
    maps = kernels_to_maps(kernels, (12, 20))
    if basis:
        basis = torch.linalg.qr(torch.randn(9, 3))[0].T.contiguous()
    how = dict(mask=lines((9, 12, 20)), basis=basis if rank == 3 else (None,))
    image = (rank, 12, 20)
    A = mr.Sense(kernels, kernels=True, image_shape=image, **how)
    made = _layout.apart(A.N, torch.device("cuda"))
    assert made._in_lines and made._whole and made.ishape == A.ishape
    x, B = cplx(*image, seed=1), mr.Sense(maps, **how)
    by = by_hand if rank == 9 else series_by_hand
    core = [f for f in made._factors() if not isinstance(f, Reshape | Permute)]
    y = by(_Compose(core), maps[:, None] if rank == 9 else maps[:, None, None], x)
    assert _rel(y.reshape(x.shape), B.H(B(x))) < 1e-6
    # The kernel is handed the maps, once for the whole encoding.
    C = [f for f in A._factors() if type(f) is CoilKernels][0]
    given = resolved(core[-1]._argument())
    assert _rel(given.reshape(maps.shape), maps) < 1e-6
    assert given.data_ptr() == C.weights.data_ptr()
    text, _ = form(_Compose(core), device=torch.device("cuda"), dtype=x.dtype)
    ones = "1x" if rank == 9 else "1x1x"
    assert f"tensor<?x{ones}?x?xcomplex<f32>>" in text
