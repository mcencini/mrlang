"""What CPU code does for the processor it finds: loops shared out in parts, the
shrinkage in compiled code, volumes by the size of the cache."""

import ctypes

import mrlang as mr
import pytest
import torch
from mrlang import _native
from mrlang._runtime import runtime, solver_library
from test_algebra import cplx, rel


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


@pytest.mark.parametrize("count", (4, 2))
def test_every_item_is_done_once(threads, count):
    """However many threads take parts of a loop, and from whose share."""
    lib = runtime("cpu")
    if not hasattr(lib, "mrlang_parallel_items"):
        pytest.skip("the runtime is older than its source: tools/build_kernels.py")
    threads(count)
    signature = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
    for items in (0, 1, 3, 4, 5, 31, 32, 33, 1000):
        parts = []
        body = signature(lambda _, begin, end, parts=parts: parts.append((begin, end)))
        lib.mrlang_parallel_items(body, None, ctypes.c_int64(items))
        done = sorted(i for begin, end in parts for i in range(begin, end))
        assert done == list(range(items))
        assert all(end > begin for begin, end in parts)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("joint", ((), (0,), (-1,), (0, 2), (1, 3), (0, 1, 2, 3)))
def test_shrinking_in_compiled_code(dtype, joint):
    lib = solver_library("cpu", dtype == torch.complex128)
    if not hasattr(lib, "mrlang_cpu_shrink"):
        pytest.skip("the module is older than its source: tools/build_modules.py")
    x = cplx(3, 4, 5, 37, seed=1).to(dtype)
    x[0, 0, 0, :5] = 0
    size = x.abs()
    if joint:
        size = torch.linalg.vector_norm(x, dim=joint, keepdim=True)
    t = 0.5 * float(size.median())
    expected = x * (1 - t / size.clamp_min(t))
    out = x.clone()
    assert _native.shrink(out, t, joint)
    assert rel(out, expected) < (1e-6 if dtype == torch.complex64 else 1e-14)
    # The step of a prior is this, and also where memory is not in order.
    prior = mr.priors.L1(t, joint_axes=joint)
    assert rel(prior.prox(x.clone(), 1.0), expected) < 1e-6
    turned = x.permute(3, 2, 1, 0).contiguous().permute(3, 2, 1, 0)
    assert not _native.shrink(turned, t, joint)
    assert rel(prior.prox(turned, 1.0), expected) < 1e-6


def test_shrinking_is_seen_by_autograd():
    """An array that a gradient needs is not changed behind its back."""
    x = cplx(8, 9, seed=1)
    w = torch.ones(8, 9, dtype=torch.complex64, requires_grad=True)
    y = (w * x).abs().sum()
    with torch.no_grad():
        mr.priors.L1(0.1).prox(x, 1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.backward()


@pytest.mark.parametrize("family", ("haar", "dau2", "cdf44"))
@pytest.mark.parametrize("last", (10, 16, 21, 40, 50))
def test_wavelets_along_the_last_axis(family, last):
    """Lines that lie along the memory are read whole registers at a time, what is
    left one by one: the same as along another axis."""
    x = cplx(11, last, seed=1)
    W = mr.priors.Wavelet(-1, 1.0, family=family, levels=1).wavelet(x.shape)
    turned = mr.priors.Wavelet(0, 1.0, family=family, levels=1).wavelet((last, 11))
    c = W(x)
    assert rel(c, turned(x.T.contiguous()).T) < 1e-6
    assert rel(W.inverse(c), x) < 1e-6
