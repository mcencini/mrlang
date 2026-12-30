"""CPU FFTs on every library this machine can reach, against PyTorch."""

import contextlib
import ctypes.util

import mrlang as mr
import pytest
import torch
from mrlang import _fft

LIBRARIES = ["torch", "mkl", "accelerate", "pyfftw", "built-in"]
FFTW = ctypes.util.find_library("fftw3f")


@contextlib.contextmanager
def on(name):
    before = mr.fft_library()
    try:
        mr.fft_library(name)
    except RuntimeError:
        pytest.skip(f"no {name} on this machine")
    try:
        yield
    finally:
        mr.fft_library(before)


@pytest.fixture(params=LIBRARIES)
def library(request):
    with on(request.param):
        yield request.param


@pytest.fixture(params=[1, 3, 4])
def threads(request):
    before = torch.get_num_threads()
    torch.set_num_threads(request.param)
    yield request.param
    torch.set_num_threads(before)


# Many transforms, fewer than threads, one alone; odd, prime and mixed sizes.
CASES = [
    ((8, 64, 64), (-2, -1)),
    ((2, 96, 80), (-2, -1)),
    ((1, 128, 128), (-2, -1)),
    ((5, 45, 77), (-2, -1)),
    ((3, 101, 64), (-2, -1)),
    ((2, 3, 60, 50), (-2, -1)),
    ((1, 40, 36, 48), (-3, -2, -1)),
    ((9, 24, 30, 20), (-3, -2, -1)),
    ((6, 200, 300), (-1,)),
    ((6, 200, 300), (-2,)),
    ((70, 40, 30), (-3,)),
    # The closest neighbours in memory along an axis that is not transformed:
    # few of them, a register full, and more than a core's cache holds.
    ((5, 33, 40, 2), (-3, -2)),
    ((4, 30, 32, 4), (-3, -2)),
    ((4, 96, 40, 7), (-3, -2)),
    ((1, 128, 90, 7), (-3, -2)),
    ((2, 64, 60, 48), (-3, -2)),
    ((3, 20, 24, 18, 5), (-4, -3, -2)),
    ((2, 32, 36, 30, 6), (-4, -3, -2)),
    ((60, 50, 96), (-3, -2)),
    # A prime factor from 17 on, which has passes of its own: more lines than a
    # register holds and fewer, two such factors, beside another axis.
    ((3, 40, 496), (-1,)),
    ((2, 3, 310), (-1,)),
    ((124, 37), (-2,)),
    ((3, 323, 21), (-2,)),
    ((2, 31, 48, 5), (-3, -2)),
    ((1, 496), (-1,)),
]


@pytest.mark.parametrize("shape,axes", CASES)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("forward", [True, False])
def test_strided_transform(library, threads, shape, axes, dtype, forward):
    lib = mr._runtime.runtime("cpu")
    single = dtype == torch.complex64
    fn = getattr(lib, f"mrlang_cpu_fft_strided_f{32 if single else 64}")
    fn.restype = None
    ints = ctypes.c_int64 * len(shape)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype)
    transform = torch.fft.fftn if forward else torch.fft.ifftn
    want = transform(x, dim=axes, norm="forward" if not forward else "backward")
    # A view with gaps in memory, as a slab or part of a larger grid is.
    room = torch.zeros(*shape[:-1], shape[-1] + 7, dtype=dtype)
    view = room[..., 3 : 3 + shape[-1]]
    view.copy_(x)
    fn(
        ctypes.c_void_p(view.data_ptr()),
        ctypes.c_int64(len(shape)),
        ints(*shape),
        ints(*view.stride()),
        ctypes.c_int64(sum(1 << (a % len(shape)) for a in axes)),
        ctypes.c_int64(int(forward)),
        ctypes.c_double(0.5),
        ctypes.c_int64(threads),
    )
    error = (view - want / 2).norm() / want.norm()
    assert error < (1e-6 if single else 1e-14)
    assert room[..., :3].abs().max() == 0 and room[..., -4:].abs().max() == 0


@pytest.mark.parametrize("shape", [(8, 64, 96), (1, 128, 128), (3, 45, 51)])
def test_fft_operator(library, shape):
    x = torch.randn(shape, dtype=torch.complex64)
    F = mr.FFT(shape, axes=(-2, -1), centred=True)
    y = torch.fft.ifftshift(x, dim=(-2, -1))
    y = torch.fft.fftn(y, dim=(-2, -1), norm="ortho")
    y = torch.fft.fftshift(y, dim=(-2, -1))
    assert (F(x) - y).norm() / y.norm() < 1e-6
    assert (F.H(F(x)) - x).norm() / x.norm() < 1e-6
    assert _fft.describe() in F.plan()


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_nufft_is_the_same_on_every_library(library, threads, dim):
    torch.manual_seed(1)
    ishape = (3, *(40, 36, 32)[:dim])
    coord = (torch.rand(2000, dim) - 0.5) * torch.tensor(ishape[1:])
    coord = coord.flip(-1)
    x = torch.randn(ishape, dtype=torch.complex64)
    A = mr.NUFFT(coord, ishape)
    y = A(x)
    grid = [torch.arange(n) - n // 2 for n in ishape[1:]]
    r = torch.stack(torch.meshgrid(*grid, indexing="ij"), -1).reshape(-1, dim).double()
    # Coordinates are x first.
    phase = coord.double().flip(-1) @ (r / torch.tensor(ishape[1:])).T
    E = torch.polar(torch.ones_like(phase), -2 * torch.pi * phase)
    want = x.to(torch.complex128).reshape(3, -1) @ E.T
    scale = torch.vdot(want.flatten(), y.to(torch.complex128).flatten())
    scale = scale / want.norm() ** 2
    assert (y - scale * want).norm() / (abs(scale) * want.norm()) < 1e-2
    lhs, rhs = torch.vdot(y.flatten(), y.flatten()), torch.vdot(
        x.flatten(), A.H(y).flatten()
    )
    assert abs(lhs - rhs) / abs(lhs) < 1e-2


@pytest.mark.skipif(FFTW is None, reason="no FFTW on this machine")
def test_a_library_with_the_fftw_interface():
    # Single and double precision are two files in FFTW itself; a library
    # such as Arm Performance Libraries or libmkl_rt has both in one.
    before = mr.fft_library()
    with pytest.raises(RuntimeError, match="FFTW3 functions"):
        mr.fft_library(FFTW)
    assert mr.fft_library() == before


def test_an_unknown_library_is_an_error():
    with pytest.raises(RuntimeError, match="not found"):
        mr.fft_library("/nowhere/libfft.so")


def test_pytorchs_mkl_is_used_on_intel_processors():
    if not hasattr(ctypes.CDLL(_fft._torch_library()), "DftiCommitDescriptor"):
        pytest.skip("this PyTorch exports no MKL")
    intel = mr._runtime.runtime("cpu").mrlang_cpu_is_intel()
    assert mr.fft_library() == ("torch" if intel else "built-in")


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_centering_phases_ignore_default_device(dtype):
    # The CPU FFT can skip these tables. Exercise the same deferred
    # path that prepares an odd shot transform on a card.
    shape, axes = (2, 5, 3, 7), (1, 3)
    op = mr.FFT(shape, axes)
    x = torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(681))
    with torch.device("meta"):
        pre, post = op._phases(x.device, dtype)
    got = post * torch.fft.fftn(pre * x, dim=axes, norm="ortho")
    shifted = torch.fft.ifftshift(x, dim=axes)
    want = torch.fft.fftshift(torch.fft.fftn(shifted, dim=axes, norm="ortho"), dim=axes)
    torch.testing.assert_close(got, want)
