"""The acquired lines of a volume's k-space, back, and both: on a processor sixteen
places of the readout at a time through all coils (runtime/cuda/lines/lined.cuh), and
the card's passes (acquired.cu), a block's threads as threads."""

import itertools

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._apply import _memref, form
from mrlang._coils import CoilKernels, Made, kernels_to_maps
from mrlang._linop import resolved
from mrlang._sampled import Lines
from test_frontend import _host_line_kernel, _line_unit

COILS, SHAPES = 3, [(8, 18, 37), (4, 48, 20), (5, 30, 9)]
#: On a card two coils go together, and the third by itself; and lines on every 6th phase
#: encode take the short transform at these sizes too.
HELD = ["MRLANG_LINED_HELD=100000", "MRLANG_PIECES_LEAST=2"]


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def places(kind, planes, ny):
    """Where lines lie, one of them nowhere: a few, more than a partition's transform
    costs, or on every 6th phase encode, which a short transform reaches."""
    g = torch.Generator().manual_seed(4)
    count = 200 if kind == "many" else 20
    at = torch.randint(0, planes * ny, (count,), generator=g)
    if kind == "every 6th":
        at = at // ny * ny + at % ny // 6 * 6 + 1
    at[3] = -1
    return at.to(torch.int32)


def product(shape, maps_as, across, kind):
    """The product, and plain matrices of the same: maps and a function of images."""
    nz, ny, _ = shape
    planes = 3 if across else nz
    at, w = places(kind, planes, ny), cplx(200, seed=5)
    w = w[: len(at)].clone()
    scale = None
    if maps_as.startswith("kernels"):
        kernels = cplx(COILS, 3, 7, 4, seed=1)
        if maps_as == "kernels, scaled":
            scale = 0.5 + torch.rand(shape, generator=torch.Generator().manual_seed(2))
        C = Made(CoilKernels(kernels, shape))
        maps = kernels_to_maps(kernels, shape, scale=scale)
    else:
        maps = cplx(COILS, *shape, seed=1)
        half = torch.bfloat16 if maps_as == "pairs" else None
        C = mr.Coils(maps, shape, storage=half)
        if half is not None:
            seen = torch.view_as_real(maps).to(half).float()
            maps = torch.view_as_complex(seen)
    F = mr.FFT(C.oshape, axes=(2,) if across else (1, 2), centred=False)
    matrix = cplx(planes, nz, seed=3) if across else None
    seen = F if matrix is None else mr.Mix(matrix, F.oshape, axis=1) @ F
    A = Lines(at, w, seen.oshape) @ seen @ C
    if scale is not None:
        A = A @ mr.Diagonal(scale, shape)

    def plain(x):
        k = torch.fft.fft(maps * x, dim=2, norm="ortho")
        if matrix is None:
            k = torch.fft.fft(k, dim=1, norm="ortho")
        else:
            k = torch.einsum("pz,czyx->cpyx", matrix, k)
        k = k.flatten(1, 2)[:, at.clamp(min=0).long()]
        return k * torch.where(at < 0, 0, w)[:, None]

    return A, plain


def kernel(op, tmp_path, where):
    """Of a product, for every size and any lines."""
    if where == "processor":
        made = _host_line_kernel(op, tmp_path, ["MRLANG_LINES_LIBRARY"])
        return None if made is None else made[0]
    if card_on_host.COMPILER is None or (made := _line_unit(op, tmp_path)) is None:
        return None
    return card_on_host.lines(tmp_path, made[0], define=HELD).k


@pytest.mark.parametrize("where", ["processor", "card"])
@pytest.mark.parametrize("way", ["there", "back", "both"])
@pytest.mark.parametrize("across", [False, True], ids=["transform", "matrix"])
@pytest.mark.parametrize("maps_as", ["full", "pairs", "kernels", "kernels, scaled"])
def test_lines_of_a_volume(maps_as, across, way, where, tmp_path):
    fn, card = None, torch.device("cuda")
    for shape, kind in itertools.product(SHAPES, ["few", "many", "every 6th"]):
        A, plain = product(shape, maps_as, across, kind)
        op = {"there": A, "back": A.H, "both": A.H @ A}[way]
        x, y = cplx(*shape, seed=6), cplx(*A.oshape, seed=7)
        want = seen = plain(x)
        if way != "there":
            zero = torch.zeros(shape, dtype=torch.complex64, requires_grad=True)
            seen = y if way == "back" else seen
            (want,) = torch.autograd.grad(plain(zero), zero, seen)
        fn = fn or kernel(op, tmp_path, where)
        if fn is None:
            pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
        weights = form(op, device=card, dtype=torch.complex64)[1]
        weights = [a for v in weights for a in _memref(resolved(v))]
        given, out = y if way == "back" else x, torch.full(op.oshape, 7 + 0j)
        assert fn(*_memref(given), *weights, *_memref(out)) == 0
        assert rel(out, want) < 2e-6
        if way == "both":  # over its own input
            assert fn(*_memref(x), *weights, *_memref(x)) == 0
            assert rel(x, want) < 2e-6
