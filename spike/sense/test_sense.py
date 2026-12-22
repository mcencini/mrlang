"""The compiled SENSE operators against plain PyTorch.

Every test runs for the size the compiler specialised (centering and scaling
folded into the passes) and for sizes it did not know, odd ones included
(the runtime kernel centers and scales).
"""

import mrlang_sense as ms
import pytest
import torch

STATIC = (8, 256, 256)
SHAPES = [STATIC, (4, 64, 48), (5, 30, 22), (3, 15, 20), (2, 9, 7), (1, 1, 1)]
DEVICE = "cpu"


def pytest_generate_tests(metafunc):
    """Run everything on the CPU and, where there is one, on a CUDA card.
    On CUDA only the specialised size runs so far."""
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    if "device" in metafunc.fixturenames:
        metafunc.parametrize("device", devices, scope="module")
    if "shape" in metafunc.fixturenames and "shape" not in [
        a
        for m in metafunc.definition.iter_markers("parametrize")
        for a in m.args[0].split(",")
    ]:
        metafunc.parametrize("shape", SHAPES)


@pytest.fixture(autouse=True)
def on_device(request):
    global DEVICE
    DEVICE = (
        request.getfixturevalue("device") if "device" in request.fixturenames else "cpu"
    )
    shape = (
        request.getfixturevalue("shape") if "shape" in request.fixturenames else STATIC
    )
    if DEVICE == "cuda" and any(n % 2 for n in shape[1:]):
        pytest.skip("odd sizes do not run on CUDA yet")
    yield
    DEVICE = "cpu"


def problem(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    nc, nx, ny = shape
    x = torch.randn(nx, ny, dtype=torch.complex64, generator=g)
    y = torch.randn(nc, nx, ny, dtype=torch.complex64, generator=g)
    maps = torch.randn(nc, nx, ny, dtype=torch.complex64, generator=g)
    mask = (torch.rand(nx, ny, generator=g) < 0.4).float()
    return tuple(t.to(DEVICE) for t in (x, y, maps, mask))


def fftc(x, inverse=False):
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    return torch.fft.fftshift(
        f(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )


def ref_forward(x, maps, mask):
    return mask * fftc(maps * x)


def ref_adjoint(y, maps, mask):
    return (maps.conj() * fftc(mask * y, inverse=True)).sum(0)


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def test_forward_adjoint_normal_match_pytorch(device, shape):
    x, y, maps, mask = problem(shape)
    assert rel(ms.forward(x, maps, mask), ref_forward(x, maps, mask)) < 2e-6
    assert rel(ms.adjoint(y, maps, mask), ref_adjoint(y, maps, mask)) < 2e-6
    expected = ref_adjoint(ref_forward(x, maps, mask), maps, mask)
    assert rel(ms.normal(x, maps, mask), expected) < 2e-6


def test_adjoint_is_the_adjoint(device, shape):
    x, y, maps, mask = problem(shape, seed=1)
    lhs = torch.vdot(y.flatten(), ms.forward(x, maps, mask).flatten())
    rhs = torch.vdot(ms.adjoint(y, maps, mask).flatten(), x.flatten())
    assert abs(lhs - rhs) / abs(lhs).clamp_min(1e-30) < 1e-5


def test_inputs_are_not_modified(device, shape):
    x, y, maps, mask = problem(shape, seed=2)
    copies = [t.clone() for t in (x, y, maps, mask)]
    ms.forward(x, maps, mask), ms.adjoint(y, maps, mask), ms.normal(x, maps, mask)
    for t, c in zip((x, y, maps, mask), copies, strict=False):
        assert torch.equal(t, c)


@pytest.mark.parametrize("shape", [STATIC, (3, 15, 20)])
def test_gradients_match_pytorch(device, shape):
    x, y, maps, mask = problem(shape, seed=3)

    def loss(fwd, adj):
        xr = x.clone().requires_grad_(True)
        yr = y.clone().requires_grad_(True)
        value = (fwd(xr, maps, mask) - y).abs().pow(2).sum() + (
            adj(yr, maps, mask) - x
        ).abs().pow(2).sum()
        return torch.autograd.grad(value, (xr, yr))

    for got, expected in zip(
        loss(ms.forward, ms.adjoint), loss(ref_forward, ref_adjoint), strict=False
    ):
        assert rel(got, expected) < 1e-5


def test_normal_gradient_matches_pytorch():
    x, _, maps, mask = problem((3, 15, 20), seed=4)
    xr = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(ms.normal(xr, maps, mask).abs().pow(2).sum(), xr)
    xe = x.clone().requires_grad_(True)
    (e,) = torch.autograd.grad(
        ref_adjoint(ref_forward(xe, maps, mask), maps, mask).abs().pow(2).sum(), xe
    )
    assert rel(g, e) < 1e-5


def test_centering_is_folded_only_when_sizes_are_known():
    """The plan is visible: a missed folding cannot pass silently."""
    x, _, maps, mask = problem(STATIC)
    calls, unfolded = ms.fft_counts()
    ms.normal(x, maps, mask)
    assert ms.fft_counts() == (calls + 2, unfolded)

    x, _, maps, mask = problem((5, 30, 22))  # even, not known at compile time
    calls, unfolded = ms.fft_counts()
    ms.normal(x, maps, mask)
    assert ms.fft_counts() == (calls + 2, unfolded)

    x, _, maps, mask = problem((3, 15, 20))  # odd: the runtime kernel centers
    calls, unfolded = ms.fft_counts()
    ms.normal(x, maps, mask)
    assert ms.fft_counts() == (calls + 2, unfolded + 2)


def test_the_three_variants_agree(device):
    x, y, maps, mask = problem(STATIC, seed=9)
    results = {}
    for variant in ("static", "even", "general"):
        ms.VARIANT = variant
        try:
            if DEVICE == "cuda" and variant == "general":
                continue
            results[variant] = (
                ms.forward(x, maps, mask),
                ms.adjoint(y, maps, mask),
                ms.normal(x, maps, mask),
            )
        finally:
            ms.VARIANT = None
    for variant, got in results.items():
        for a, b in zip(got, results["static"], strict=False):
            assert rel(a, b) < 2e-6, variant


def test_cuda_plan_is_what_the_compiler_promised(device):
    """On the card: the normal operator is 4 kernels and 2 FFTs, and after
    the first call its temporary comes from the runtime's cache."""
    if device != "cuda":
        pytest.skip("needs a CUDA card")
    x, _, maps, mask = problem(STATIC)
    ms.normal(x, maps, mask)
    before, ffts = ms.cuda_counts(), ms.fft_counts("cuda")[0]
    for _ in range(5):
        ms.normal(x, maps, mask)
    after = ms.cuda_counts()
    assert after["launches"] - before["launches"] == 5 * 4
    assert ms.fft_counts("cuda")[0] - ffts == 5 * 2
    assert after["allocations"] == before["allocations"]
    assert after["cached_bytes"] == 8 * 256 * 256 * 8


def test_cuda_stays_in_order_with_pytorch(device):
    """Interleaved with PyTorch work and never synchronised explicitly."""
    if device != "cuda":
        pytest.skip("needs a CUDA card")
    x, _, maps, mask = problem(STATIC)
    got, expected = x.clone(), x.clone()
    for _ in range(10):
        got = ms.normal(got, maps, mask) * 0.01 + x
        expected = ref_adjoint(ref_forward(expected, maps, mask), maps, mask) * 0.01 + x
    assert rel(got, expected) < 1e-5


def test_cuda_reports_what_it_cannot_do_yet(device):
    if device != "cuda":
        pytest.skip("needs a CUDA card")
    x, _, maps, mask = problem((3, 15, 20))
    with pytest.raises(RuntimeError, match="odd size does not run on CUDA"):
        ms.forward(x, maps, mask)
    # and the failure does not stick
    x, _, maps, mask = problem(STATIC)
    assert rel(ms.forward(x, maps, mask), ref_forward(x, maps, mask)) < 2e-6


def test_non_contiguous_and_other_dtypes_are_accepted():
    x, _, maps, mask = problem((4, 64, 48))
    expected = ref_forward(x, maps, mask)
    assert rel(ms.forward(x.t().contiguous().t(), maps, mask.bool()), expected) < 2e-6
    assert rel(ms.forward(x.to(torch.complex128), maps, mask), expected) < 2e-6


def test_shape_errors_are_reported():
    x, y, maps, mask = problem((4, 64, 48))
    with pytest.raises(ValueError, match="image has shape"):
        ms.forward(x[:10], maps, mask)
    with pytest.raises(ValueError, match="mask of shape"):
        ms.forward(x, maps, mask[:10])
