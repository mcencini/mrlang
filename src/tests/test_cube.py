"""A volume's normal product in three trips through the card's memory in place of five
(runtime/cuda/lines/cube.cuh), by the generated kernels, on the CPU."""

import ctypes
import math

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._apply import _memref
from mrlang._linop import resolved
from mrlang._native import Ends
from test_frontend import _host_line_kernel, ctypes_int
from test_many_images import complexes

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")


def points(coils, *volume, centred=False, storage=None):
    """Random points of a volume, seen by coils."""
    g = torch.Generator().manual_seed(7)
    mask = (torch.rand(*volume, generator=g) < 0.4).float()
    wide = (coils, *volume)
    C = mr.Coils(complexes(*wide, generator=g), volume, storage)
    F = mr.FFT(wide, axes=(1, 2, 3), centred=centred)
    K = mr.Diagonal(mask, wide)
    return C.H @ F.H @ K @ F @ C, complexes(*volume, generator=g)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A form's kernel, compiled once."""
    libraries = {}

    def of(op):
        folder = tmp_path_factory.mktemp("cube")
        made = _host_line_kernel(op, folder)
        if made is None:
            pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
        (unit,) = folder.glob("*.cu")
        text = unit.read_text()
        if text not in libraries:
            # Volumes that a thread for a thread takes in seconds.
            least = ("MRLANG_CUBE_LEAST=1",)
            libraries[text] = card_on_host.lines(folder, unit, define=least)
        return made, libraries[text]

    return of


def ran(built, op, x, ends=None, slabs=0):
    """The product, and the launches it took."""
    made, lib = built(op)
    args = []
    for w in map(resolved, made[1]):
        args += _memref(w) if torch.is_tensor(w) else [ctypes_int(w)]
    y = torch.ones_like(x)
    if ends is not None:
        lib.mrlang_lines_ends(ctypes.byref(ends))
    lib.mrlang_lines_tune(5, slabs)
    lib.mrlang_lines_tune(0, 32)
    what = (ctypes.c_int * 3)()
    before = lib.card_ran(what)
    assert getattr(lib, made[0].__name__)(*_memref(x), *args, *_memref(y)) == 0
    return y, lib.card_ran(what) - before


def off(y, want):
    return float((y - want).norm() / want.norm())


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("volume", [(12, 128, 18), (16, 160, 10), (10, 256, 14)])
def test_three_launches_a_coil(volume, centred, built):
    op, x = points(2, *volume, centred=centred)
    y, launches = ran(built, op, x)
    assert launches == 3 * 2
    assert off(y, op(x)) < 1e-5


@pytest.mark.parametrize("volume", [(12, 96, 10), (12, 144, 10), (22, 128, 10)])
def test_others_take_the_five_passes(volume, built):
    """A second axis without the two factors, and a first one with an eleven."""
    op, x = points(1, *volume)
    y, launches = ran(built, op, x)
    assert launches == 5
    assert off(y, op(x)) < 1e-5


def test_slabs_asked_for_are_the_five_passes(built):
    op, x = points(1, 12, 128, 10)
    y, launches = ran(built, op, x, slabs=1)
    assert launches == 5
    assert off(y, op(x)) < 1e-5


def test_a_solvers_sum_in_the_last_store(built):
    op, x = points(2, 12, 128, 10, storage=torch.bfloat16)
    p, parts = complexes(*x.shape, generator=None), torch.zeros(7, dtype=torch.float64)
    ends = Ends(p.data_ptr(), parts.data_ptr(), 0.5, p.numel(), len(parts), 0)
    y, launches = ran(built, op, x, ends)
    assert launches == 3 * 2 and ends.done == 1
    want = op(x) + 0.5 * p
    assert off(y, want) < 1e-5
    dot = (p.conj().to(torch.complex128) * want).real.sum()
    assert abs(parts.sum() / dot - 1) < 1e-5


def test_weights_of_an_axis_each(built):
    """The phases of a shifted grid (cosets): read by coordinates."""
    volume = (12, 128, 10)
    wide = (2, *volume)
    g = torch.Generator().manual_seed(8)
    C = mr.Coils(complexes(*wide, generator=g), volume)
    F = mr.FFT(wide, axes=(1, 2, 3), centred=False)
    K = mr.Diagonal(torch.rand(*volume, generator=g), wide)
    A = C
    for axis, n in enumerate(volume):
        phase = torch.polar(torch.ones(n), 6 * torch.rand(n, generator=g))
        A = mr.Diagonal(phase.reshape(n, *(1,) * (2 - axis)), wide) @ A
    op, x = A.H @ F.H @ K @ F @ A, complexes(*volume, generator=g)
    y, launches = ran(built, op, x)
    assert launches == 3 * 2
    assert off(y, op(x)) < 1e-5


def wave(volume, readout, factors):
    """The normal product of wave encoding: weights between the readout and the rest."""
    g = torch.Generator().manual_seed(9)
    nz, ny, nx = volume
    maps = complexes(2, *volume, generator=g)
    if factors:  # one for y and one for z, and a mask of one value a readout
        psf = mr.wave_psf(readout, (nz, ny), 4.0, 18000.0, 3, 5.0, 0.1)
        mask = (torch.rand(nz, ny, 1, generator=g) < 0.4).float()
    else:
        psf = complexes(nz, ny, readout, generator=g)
        mask = (torch.rand(nz, ny, readout, generator=g) < 0.4).float()
    before = (readout // 2) - nx // 2
    room = before, readout - nx - before
    centred = dict(norm="ortho")

    def there(v, axes):
        v = torch.fft.ifftshift(v, axes)
        return torch.fft.fftshift(torch.fft.fftn(v, dim=axes, **centred), axes)

    def back(v, axes):
        v = torch.fft.ifftshift(v, axes)
        return torch.fft.fftshift(torch.fft.ifftn(v, dim=axes, **centred), axes)

    def product(x):
        phase = math.prod(psf) if isinstance(psf, tuple) else psf
        y = there(torch.nn.functional.pad(maps * x, room), (-1,)) * phase
        y = back(there(y, (1, 2)) * mask, (1, 2)) * phase.conj()
        y = back(y, (-1,))[..., before : before + nx]
        return (maps.conj() * y).sum(0)

    return mr.Wave(maps, readout, psf, mask=mask).N, product


# The second axis cut, 16 x 8 and 8 x 8, and the first one, where the second has no such
# factors: 8 x 8 and 16 x 8.
CHAINS = [
    ((6, 128, 10), 30),
    ((10, 64, 8), 24),
    ((64, 14, 6), 20),
    ((128, 6, 10), 18),
]


@pytest.mark.parametrize("volume, readout", CHAINS)
@pytest.mark.parametrize("factors", [True, False])
def test_wave_encoding_there_and_back(volume, readout, factors, built):
    op, product = wave(volume, readout, factors)
    x = complexes(*volume, generator=torch.Generator().manual_seed(1))
    want = product(x)
    y, launches = ran(built, op, x)
    assert launches == 3 * 2
    assert off(y, want) < 1e-5
    y, launches = ran(built, op, x, slabs=1)  # asked for by its passes
    assert launches == 5 * 2
    assert off(y, want) < 1e-5
