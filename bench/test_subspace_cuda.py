"""Device comparison and portable checks of channel order and output precision."""

import pytest
import torch

from bench.dictionary_cuda import arithmetic
from bench.subspace_arithmetic import errors, phantom, rate
from bench.subspace_cuda import Product


@pytest.fixture(params=["cpu"] + ["cuda"] * torch.cuda.is_available())
def device(request):
    if request.param == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("native BF16 needs Ampere or newer")
    with arithmetic():
        yield request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_odd_complex_frames(device, dtype):
    w, x, t, r = phantom(67, 8, 513)
    y = Product(w.to(device), dtype)(x.to(device)).cpu()
    wide = torch.view_as_complex(torch.view_as_real(x).to(dtype).double())
    rounded = w.to(dtype).cdouble() @ wide
    torch.testing.assert_close(y.cdouble(), rounded, rtol=5e-6, atol=5e-6)
    ref = w.cdouble() @ x.cdouble()
    stats = errors(w, t, r, y, ref, rate(w, ref, t))
    assert stats["relative"] < 0.002 and stats["rate_drift"] < 0.004


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rounding_before_versus_after_the_dot(device, dtype):
    w = torch.ones(8, 16, device=device)
    x = torch.zeros(16, 256, dtype=torch.complex64, device=device)
    x[0], x[-1] = 1, 2**-12
    got = Product(w, dtype)(x)
    assert got.dtype == torch.complex64
    assert got.real.eq(1 + 2**-12).all()
    w[:, -1] = -1
    x[-1] = 1 + 2**-12
    assert not Product(w, dtype)(x).count_nonzero()
    assert Product(w, torch.float32)(x).real.eq(-(2**-12)).all()


def test_refuse_unsafe_inputs(device):
    w = torch.ones(8, 16, device=device)
    with pytest.raises(ArithmeticError, match="out of range"):
        Product(w * 65536, torch.float16)
    op = Product(w, torch.float16)
    x = torch.ones(16, 8, dtype=torch.complex64, device=device)
    for bad in [x.conj(), x[:, :4], x.real, x.clone().requires_grad_()]:
        with pytest.raises(ValueError, match="complex64"):
            op(bad)
    with pytest.raises(ArithmeticError, match="nonfinite"):
        errors(w, None, None, op(x * 65536), None, None)
