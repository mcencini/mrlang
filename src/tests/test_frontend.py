"""The Python frontend: operators described in Python, run by kernels that
were compiled ahead of time per operator form (tools/build_kernels.py)."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _linop

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SHAPES = [
    (8, 256, 256),
    (4, 64, 48),
    (5, 30, 22),
    (3, 15, 20),
    (2, 9, 7),
    (1, 1, 1),
    (1, 2, 2),
    (3, 1, 5),
]


def problem(shape, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    nc, nx, ny = shape
    x = torch.randn(nx, ny, dtype=torch.complex64, generator=g)
    y = torch.randn(nc, nx, ny, dtype=torch.complex64, generator=g)
    maps = torch.randn(nc, nx, ny, dtype=torch.complex64, generator=g)
    mask = (torch.rand(nx, ny, generator=g) < 0.4).float()
    return tuple(t.to(device) for t in (x, y, maps, mask))


def sense(maps, mask):
    C = mr.Coils(maps, maps.shape[1:])
    F = mr.FFT(maps.shape, axes=(-2, -1), centred=True)
    M = mr.Sampling(mask, maps.shape)
    return M @ F @ C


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


def cases():
    for device in DEVICES:
        for shape in SHAPES:
            yield pytest.param(
                device, shape, id=f"{device}-{'x'.join(map(str, shape))}"
            )


@pytest.mark.parametrize("device,shape", list(cases()))
def test_sense_matches_pytorch(device, shape):
    x, y, maps, mask = problem(shape, device)
    A = sense(maps, mask)
    assert A.ishape == shape[1:] and A.oshape == shape
    assert rel(A(x), ref_forward(x, maps, mask)) < 2e-6
    assert rel(A.H(y), ref_adjoint(y, maps, mask)) < 2e-6
    assert rel(A.N(x), ref_adjoint(ref_forward(x, maps, mask), maps, mask)) < 2e-6
    for t, c in zip((x, y, maps, mask), problem(shape, device), strict=False):
        assert torch.equal(t, c)  # nothing was overwritten


@pytest.mark.parametrize("device,shape", list(cases()))
def test_adjoint_is_the_adjoint(device, shape):
    x, y, maps, mask = problem(shape, device, seed=1)
    A = sense(maps, mask)
    lhs = torch.vdot(y.flatten(), A(x).flatten())
    rhs = torch.vdot(A.H(y).flatten(), x.flatten())
    assert abs(lhs - rhs) / abs(lhs).clamp_min(1e-30) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_match_pytorch(device):
    x, y, maps, mask = problem((4, 64, 48), device, seed=3)
    A = sense(maps, mask)

    def grads(fwd, adj, nrm):
        xr, yr = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        value = (
            (fwd(xr) - y).abs().pow(2).sum()
            + (adj(yr) - x).abs().pow(2).sum()
            + nrm(xr).abs().pow(2).sum()
        )
        return torch.autograd.grad(value, (xr, yr))

    ours = grads(A, A.H, A.N)
    theirs = grads(
        lambda v: ref_forward(v, maps, mask),
        lambda v: ref_adjoint(v, maps, mask),
        lambda v: ref_adjoint(ref_forward(v, maps, mask), maps, mask),
    )
    for got, expected in zip(ours, theirs, strict=False):
        assert rel(got, expected) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_other_compositions(device):
    """Not only SENSE: any product of the building blocks compiles."""
    g = torch.Generator().manual_seed(5)
    a = torch.randn(6, 10, 12, dtype=torch.complex64, generator=g).to(device)
    b = torch.randn(10, 1, dtype=torch.complex64, generator=g).to(device)  # broadcasts
    r = torch.rand(12, generator=g).to(device)  # real, broadcasts
    x = torch.randn(6, 10, 12, dtype=torch.complex64, generator=g).to(device)
    F = (
        mr.FFT((6, 10, 12), axes=(0, 1, 2), centred=False)
        if device == "cpu"
        else mr.FFT((6, 10, 12), axes=(1, 2), centred=False)
    )
    dims = (0, 1, 2) if device == "cpu" else (1, 2)
    op = mr.Diagonal(a) @ F.H @ mr.Diagonal(r, a.shape) @ F @ mr.Diagonal(b, a.shape)
    expected = a * torch.fft.ifftn(
        r * torch.fft.fftn(b * x, dim=dims, norm="ortho"), dim=dims, norm="ortho"
    )
    assert rel(op(x), expected) < 2e-6
    y = torch.randn(6, 10, 12, dtype=torch.complex64, generator=g).to(device)
    lhs, rhs = (
        torch.vdot(y.flatten(), op(x).flatten()),
        torch.vdot(op.H(y).flatten(), x.flatten()),
    )
    assert abs(lhs - rhs) / abs(lhs) < 1e-5
    assert rel(op.H.H(x), expected) < 2e-6


def test_the_plan_is_stated_and_is_what_runs(monkeypatch):
    x, _, maps, mask = problem((4, 64, 48), "cpu")
    A = sense(maps, mask)
    assert "1 fused kernel" in A.N.plan()
    from mrlang import _runtime

    lines = dict(_runtime.LINE_CALLS)
    before = mr.counters()
    A.N(x)
    after = mr.counters()
    # One product: of the line kernel, which has its own passes, or of the
    # plain kernel with a transform there and one back.
    calls = after["fft_calls"] - before["fft_calls"]
    fused = _runtime.LINE_CALLS["fused"] - lines["fused"]
    assert (fused, calls) in ((1, 0), (0, 2))
    assert (
        after["fft_unfolded"] == before["fft_unfolded"]
    )  # even sizes: centering folded

    monkeypatch.setenv("MRLANG_COMPOSED", "0")  # the kernel of the catalog
    x, _, maps, mask = problem((3, 15, 20), "cpu")
    A = sense(maps, mask)
    assert "odd FFT size" in A.N.plan() and "1 fused kernel" in A.N.plan()
    before = mr.counters()
    A.N(x)
    after = mr.counters()
    assert after["fft_calls"] - before["fft_calls"] == 2
    assert (
        after["fft_unfolded"] == before["fft_unfolded"]
    )  # odd sizes: still nothing left to the FFT kernel


@pytest.mark.parametrize("passes", [True, False])
def test_a_composition_outside_the_catalog_says_what_it_runs(passes, monkeypatch):
    if not passes:
        monkeypatch.setenv("MRLANG_COMPOSED", "0")
    before = mr.jit_compile_count()  # other tests of the process may ask for it
    g = torch.Generator().manual_seed(11)
    a = torch.randn(6, 10, dtype=torch.complex64, generator=g)
    x = torch.randn(6, 10, dtype=torch.complex64, generator=g)
    F = mr.FFT((6, 10), axes=(1,), centred=False)
    op = F @ mr.Diagonal(a) @ F.H @ mr.Diagonal(a) @ F
    plan = op.plan()
    from mrlang import _runtime

    passes = passes and _runtime.cpu_lines() is not None
    fused = "1 fused kernel" in plan and "passes put together" in plan
    apart = "5 kernels in sequence" in plan and "without fusion" in plan
    assert (fused, apart) == (passes, not passes)
    f = lambda v: torch.fft.fft(v, dim=1, norm="ortho")  # noqa: E731
    fi = lambda v: torch.fft.ifft(v, dim=1, norm="ortho")  # noqa: E731
    assert rel(op(x), f(a * fi(a * f(x)))) < 2e-6
    assert mr.jit_compile_count() == before  # nothing was compiled on this machine


def test_a_form_without_any_kernel_is_an_error_that_says_what_to_do(monkeypatch):
    monkeypatch.delenv("MRLANG_JIT", raising=False)
    monkeypatch.setenv("MRLANG_COMPOSED", "0")  # passes take any such weights
    w = torch.zeros((2,) * 6, dtype=torch.complex64)
    with pytest.raises(mr.MissingKernel, match="tools/build_kernels.py"):
        mr.Diagonal(w, storage=torch.bfloat16)(w)


def test_a_diagonal_over_many_axes_runs_with_those_in_front_as_one():
    g = torch.Generator().manual_seed(2)
    for shape in ((2, 3, 4, 5, 6, 7), (3, 4, 5, 6, 7), (5, 6, 7), (3, 1, 1, 1, 1)):
        w = torch.randn(shape, dtype=torch.complex64, generator=g)
        x = torch.randn((2, 3, 4, 5, 6, 7), dtype=torch.complex64, generator=g)
        D = mr.Diagonal(w, x.shape)
        assert rel(D(x), w * x) < 2e-6
        assert rel(D.H(x), w.conj() * x) < 2e-6


def test_jit_is_an_explicit_opt_in(monkeypatch, tmp_path):
    import shutil

    if not shutil.which("mlir-translate-18"):
        pytest.skip("needs the compiler (LLVM 18), which an installation does not have")
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    g = torch.Generator().manual_seed(12)
    w = torch.randn((2,) * 6, dtype=torch.complex64, generator=g)
    x = torch.randn((2,) * 6, dtype=torch.complex64, generator=g)
    count = mr.jit_compile_count()
    assert rel(mr.Diagonal(w)(x), w * x) < 2e-6
    assert mr.jit_compile_count() == count + 1
    assert len(list(tmp_path.glob("mrlang_k_*.so"))) == 1


def test_jit_leaves_what_is_no_single_kernel_to_the_other_ways(monkeypatch, tmp_path):
    import shutil

    if not shutil.which("mlir-translate-18"):
        pytest.skip("needs the compiler (LLVM 18), which an installation does not have")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    g = torch.Generator().manual_seed(13)
    maps, x = (
        torch.randn(s, dtype=torch.complex64, generator=g)
        for s in ((2, 8, 8, 8), (8,) * 3)
    )
    masks = (torch.arange(8) % 2 == torch.arange(2)[:, None]).float()[..., None]
    masks = masks.expand(2, 8, 8)
    turns = torch.linalg.matrix_exp(
        torch.tensor([[0.0, -0.08, 0.05], [0.08, 0.0, -0.1], [-0.05, 0.1, 0.0]])
        * torch.arange(2)[:, None, None]
    )
    shifts = torch.tensor([[0.0, 0.0, 0.0], [0.3, -0.2, 0.1]])
    A = mr.ShotSense(maps, masks, (1.0, 1.0, 1.0)).posed(turns, shifts)
    monkeypatch.delenv("MRLANG_JIT", raising=False)
    expected = A(x)
    monkeypatch.setenv("MRLANG_JIT", "1")
    again = mr.ShotSense(maps, masks, (1.0, 1.0, 1.0)).posed(turns, shifts)
    assert rel(again(x), expected) < 2e-6


def test_errors_are_raised_when_the_operator_is_written():
    maps = torch.zeros(4, 16, 16, dtype=torch.complex64)
    C = mr.Coils(maps, (16, 16))
    with pytest.raises(ValueError, match="cannot compose"):
        mr.FFT((4, 16, 8), axes=(-1,), centred=False) @ C
    with pytest.raises(ValueError, match="do not broadcast"):
        mr.Multiply(maps, ishape=(16, 15))
    with pytest.raises(ValueError, match="would itself be broadcast"):
        mr.Multiply(maps, ishape=(1, 16, 16))
    with pytest.raises(ValueError, match="axes"):
        mr.FFT((4, 16), axes=(2,), centred=False)
    with pytest.raises(ValueError, match="applied to a tensor of shape"):
        C(torch.zeros(16, 15, dtype=torch.complex64))


@pytest.mark.parametrize("order", [("cpu", "cuda"), ("cuda", "cpu")])
def test_both_devices_in_one_process(order):
    """Each backend's runtime answers only its own kernels, whichever loads
    first.  Run in a fresh process, since load order is the point."""
    import pathlib
    import subprocess
    import sys

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA card")
    code = f"""
import sys; sys.path.insert(0, {str(pathlib.Path(__file__).parent)!r})
import torch
from test_frontend import problem, sense, ref_adjoint, ref_forward, rel
for device in {order!r}:
    x, _, maps, mask = problem((8, 256, 256), device)
    got = sense(maps, mask).N(x)
    torch.cuda.synchronize()
    assert rel(got, ref_adjoint(ref_forward(x, maps, mask), maps, mask)) < 2e-6, device
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("device", DEVICES)
def test_single_operators_do_not_touch_their_input(device):
    """An operator alone works on a copy of its input, made on the device."""
    g = torch.Generator().manual_seed(13)
    x = torch.randn(6, 10, 12, dtype=torch.complex64, generator=g).to(device)
    keep = x.clone()
    for centered in (False, True):
        F = mr.FFT(x.shape, axes=(1, 2), centred=centered)
        ref = torch.fft.fftn(x, dim=(1, 2), norm="ortho")
        if centered:
            ref = fftc(x)
        assert rel(F(x), ref) < 2e-6
        assert rel(F.H(F(x)), x) < 2e-6
        assert torch.equal(x, keep)


@pytest.mark.parametrize("device", DEVICES)
def test_cg_reconstruction(device):
    """SENSE reconstruction by conjugate gradients: the compiled operator and
    the PyTorch one give the same iterates, and noiseless data are recovered."""
    g = torch.Generator().manual_seed(21)
    nc, nx, ny = 6, 48, 40
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, nx), torch.linspace(-1, 1, ny), indexing="ij"
    )
    centres = torch.randn(nc, 2, generator=g)
    maps = (
        torch.stack(
            [
                torch.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2))
                * torch.exp(1j * (c[0] * yy + c[1] * xx))
                for c in centres
            ]
        )
        .to(torch.complex64)
        .to(device)
    )
    truth = torch.randn(nx, ny, dtype=torch.complex64, generator=g).to(device)
    mask = (torch.rand(nx, ny, generator=g) < 0.6).float().to(device)
    A = sense(maps, mask)
    y = A(truth)

    ours = mr.cg(A.N, A.H(y), lam=1e-3, iters=20)
    ref_n = lambda v: ref_adjoint(ref_forward(v, maps, mask), maps, mask)  # noqa: E731
    theirs = mr.cg(ref_n, ref_adjoint(y, maps, mask), lam=1e-3, iters=20)
    assert rel(ours, theirs) < 1e-3

    full = sense(maps, torch.ones_like(mask))
    recon = mr.cg(full.N, full.H(full(truth)), iters=200, tol=1e-7)
    assert rel(recon, truth) < 1e-3


def ref_pad(x, oshape):
    out = torch.zeros(oshape, dtype=x.dtype, device=x.device)
    index = tuple(
        slice(N // 2 - n // 2, N // 2 - n // 2 + n)
        for n, N in zip(x.shape, oshape, strict=False)  # noqa: E501
    )
    out[index] = x
    return out, index


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "ishape,oshape",
    [((6, 8), (12, 16)), ((5, 7), (10, 14)), ((3, 5, 4), (3, 9, 8)), ((7,), (7,))],
)
def test_pad_and_crop(device, ishape, oshape):
    g = torch.Generator().manual_seed(31)
    x = torch.randn(ishape, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(oshape, dtype=torch.complex64, generator=g).to(device)
    P = mr.Resize(oshape, ishape)
    expected, index = ref_pad(x, oshape)
    assert torch.equal(P(x), expected)
    assert torch.equal(P.H(y), y[index])
    assert torch.equal(P.H(P(x)), x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(8, 10), (7, 9), (4, 6, 5)])
def test_toeplitz_normal_equals_the_explicit_nonuniform_transform(device, shape):
    """A^H A of a non-Cartesian Fourier operator, computed without gridding
    as pad, FFT, multiply, inverse FFT, crop in one fused kernel, against the
    explicit matrix of the transform."""
    g = torch.Generator().manual_seed(41)
    ndim, m = len(shape), 60
    k = (
        (torch.rand(m, ndim, generator=g, dtype=torch.float64) - 0.5) * 2 * torch.pi
    )  # radians per pixel
    grids = torch.meshgrid(
        *[torch.arange(n, dtype=torch.float64) - n // 2 for n in shape], indexing="ij"
    )
    r = torch.stack([gr.flatten() for gr in grids], 1)
    A = torch.exp(-1j * (k @ r.T))  # (m, pixels)
    x = torch.randn(shape, dtype=torch.complex128, generator=g)
    expected = (A.conj().T @ (A @ x.flatten())).reshape(shape)

    # The transfer function: FFT of the point-spread function on the doubled grid.
    big = tuple(2 * n for n in shape)
    lags = torch.meshgrid(
        *[torch.arange(N, dtype=torch.float64) - N // 2 for N in big], indexing="ij"
    )
    d = torch.stack([lag.flatten() for lag in lags], 1)
    psf = torch.exp(1j * (d @ k.T)).sum(1).reshape(big)
    axes = tuple(range(ndim))
    count = float(torch.tensor(big).prod())
    T = torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(psf, dim=axes), dim=axes), dim=axes
    )

    P = mr.Resize(big, shape)
    F = mr.FFT(big, axes=axes, centred=True)
    N = P.H @ F.H @ mr.Diagonal(T.to(torch.complex64).to(device)) @ F @ P
    assert "1 fused kernel" in N.plan(device)
    got = N(x.to(torch.complex64).to(device))
    assert rel(got.cpu().to(torch.complex128), expected) < 2e-5
    del count


@pytest.mark.parametrize("device", DEVICES)
def test_multicoil_toeplitz_normal_is_fused(device):
    g = torch.Generator().manual_seed(43)
    nc, shape, big = 4, (12, 10), (24, 20)
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g).to(device)
    T = torch.randn(big, dtype=torch.complex64, generator=g).to(device)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    C = mr.Coils(maps, shape)
    P = mr.Resize((nc, *big), maps.shape)
    F = mr.FFT((nc, *big), axes=(1, 2), centred=True)
    N = C.H @ P.H @ F.H @ mr.Diagonal(T, (nc, *big)) @ F @ P @ C
    assert "1 fused kernel" in N.plan(device)
    padded, index = ref_pad(maps * x, (nc, *big))
    expected = (maps.conj() * fftc(T * fftc(padded), inverse=True)[index]).sum(0)
    assert rel(N(x), expected) < 2e-6


# --- non-uniform FFT (FINUFFT) -------------------------------------------------


def nudft(traj, spatial):
    """The explicit matrix of the non-uniform transform, in double precision."""
    ndim = len(spatial)
    grids = torch.meshgrid(
        *[torch.arange(n, dtype=torch.float64) - n // 2 for n in spatial], indexing="ij"
    )
    r = torch.stack([g.flatten() for g in grids], 1)  # (pixels, ndim), image-axis order
    k = traj.reshape(-1, ndim).double().flip(-1)  # (kx, ky[, kz]) -> image-axis order
    k = k * 2 * torch.pi / torch.tensor(spatial, dtype=torch.float64)
    return torch.exp(-1j * (k @ r.T)) / (r.shape[0] ** 0.5)


def random_traj(spatial, samples, seed):
    g = torch.Generator().manual_seed(seed)
    sizes = torch.tensor(tuple(reversed(spatial)), dtype=torch.float32)
    return (torch.rand(*samples, len(spatial), generator=g) - 0.5) * sizes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(16, 12), (15, 12), (16, 20, 12)])
def test_nufft_forward_and_adjoint_match_the_direct_sum(device, spatial):
    g = torch.Generator().manual_seed(5)
    traj = random_traj(spatial, (7, 30), 3)
    A = mr.NUFFT(traj.to(device), (3, *spatial))
    assert A.oshape == (3, 7, 30) and A.H.ishape == (3, 7, 30)
    M = nudft(traj, spatial)
    x = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    y = torch.randn(3, 7, 30, dtype=torch.complex64, generator=g)
    want = (M @ x.reshape(3, -1).to(torch.complex128).T).T.reshape(3, 7, 30)
    x, y = x.to(device), y.to(device)
    # Default tolerance 1e-3.  On grids this small cuFINUFFT's error with the
    # 1.25 grid is several times the request, so the bound is loose; the
    # tight transform below is the real check.
    assert rel(A(x).cpu().to(torch.complex128), want) < 1e-2
    back = (M.conj().T @ y.cpu().reshape(3, -1).to(torch.complex128).T).T.reshape(
        3, *spatial
    )
    assert rel(A.H(y).cpu().to(torch.complex128), back) < 1e-2
    tight = mr.NUFFT(traj.to(device), (3, *spatial), tolerance=1e-6, upsampling=2.0)
    assert rel(tight(x).cpu().to(torch.complex128), want) < 2e-5
    A.release()
    assert rel(A(x).cpu().to(torch.complex128), want) < 1e-2
    if device == "cpu":
        assert "[FINUFFT]" in A.plan() and mr.cpu_level() in A.plan()
    else:
        assert "[cuFINUFFT]" in A.plan(device)


@pytest.mark.parametrize("device", DEVICES)
def test_a_nufft_writes_where_it_is_told_to(device):
    from mrlang._apply import _run

    k = 20 * (torch.rand(300, 2, generator=torch.manual_seed(0)) - 0.5)
    A = mr.NUFFT(k.to(device), (2, 20, 24), toeplitz=False)
    x = torch.randn(2, 20, 24, dtype=torch.complex64, device=device)
    for op, given in ((A, x), (A.H, A(x)), (A.N, x)):
        out = torch.empty(op.oshape, dtype=torch.complex64, device=device)
        assert _run(op, given, out=out).data_ptr() == out.data_ptr()
        assert torch.allclose(out, op(given), rtol=1e-4, atol=1e-5)


def test_nufft_adjoint_passes_the_dot_test_and_gives_gradients():
    g = torch.Generator().manual_seed(6)
    spatial = (14, 16)
    traj = random_traj(spatial, (50,), 4)
    w = torch.rand(50, generator=g) + 0.5
    A = mr.NUFFT(traj, spatial, weights=w, tolerance=1e-6, upsampling=2.0)
    x = torch.randn(spatial, dtype=torch.complex64, generator=g)
    y = torch.randn(50, dtype=torch.complex64, generator=g)
    lhs, rhs = torch.vdot(y, A(x)), torch.vdot(A.H(y).flatten(), x.flatten())
    assert abs(lhs - rhs) / abs(lhs) < 1e-4
    x.requires_grad_(True)
    (A(x) - y).abs().pow(2).sum().backward()
    want = 2 * A.H(A(x.detach()) - y)
    assert rel(x.grad, want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_nufft_normal_is_the_fused_toeplitz_kernel(device):
    g = torch.Generator().manual_seed(7)
    spatial, nc = (16, 12), 4
    traj = random_traj(spatial, (200,), 5).to(device)
    w = (torch.rand(200, generator=g) + 0.5).to(device)
    maps = torch.randn(nc, *spatial, dtype=torch.complex64, generator=g).to(device)
    x = torch.randn(spatial, dtype=torch.complex64, generator=g).to(device)
    A = mr.NUFFT(traj, (nc, *spatial), weights=w)
    C = mr.Coils(maps, spatial)
    E = A @ C
    N = E.H @ E
    assert (
        "1 fused kernel" in N.plan(device)
        and "NUFFT" not in N.plan(device).split("\n", 1)[1]
    )
    M = nudft(traj.cpu(), spatial) * w.cpu().double()[:, None]
    coil = (maps.cpu() * x.cpu()).reshape(nc, -1).to(torch.complex128)
    want = (
        maps.cpu().conj().to(torch.complex128)
        * (M.conj().T @ (M @ coil.T)).T.reshape(nc, *spatial)
    ).sum(0)
    assert rel(N(x).cpu().to(torch.complex128), want) < 2e-5
    assert (
        rel(
            A.N(maps * x).cpu().to(torch.complex128),
            (M.conj().T @ (M @ coil.T)).T.reshape(nc, *spatial),
        )
        < 2e-5
    )


def test_nufft_reconstruction_by_conjugate_gradients():
    g = torch.Generator().manual_seed(8)
    spatial, nc = (16, 16), 4
    traj = random_traj(spatial, (4 * 256,), 9)
    maps = torch.randn(nc, *spatial, dtype=torch.complex64, generator=g)
    truth = torch.randn(spatial, dtype=torch.complex64, generator=g)
    E = mr.NUFFT(traj, (nc, *spatial), tolerance=1e-6, upsampling=2.0) @ mr.Coils(
        maps, spatial
    )
    y = E(truth)
    x = mr.cg(E.H @ E, E.H(y), iters=60, tol=1e-7)
    assert rel(x, truth) < 1e-3


# --- storage narrower than the arithmetic --------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_bfloat16_storage_of_maps_and_mask_is_fused_and_close(device):
    g = torch.Generator().manual_seed(21)
    nc, shape = 4, (24, 20)
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g).to(device)
    mask = (torch.rand(shape, generator=g) < 0.4).float().to(device)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)

    def model(storage):
        C = mr.Coils(maps, shape, storage=storage)
        F = mr.FFT(maps.shape, axes=(1, 2), centred=True)
        return mr.Sampling(mask, maps.shape) @ F @ C

    A, B = model(None), model(torch.bfloat16)
    stored = B.factors[2].weights
    assert stored.dtype == torch.bfloat16 and stored.shape == (nc, *shape, 2)
    assert (
        stored.numel() * stored.element_size() * 2 == maps.numel() * maps.element_size()
    )
    assert "1 fused kernel" in B.N.plan(device)
    # Exactly the operator of the rounded maps ...
    rounded = torch.view_as_complex(stored.to(torch.float32))
    want = (rounded.conj() * fftc(mask * fftc(rounded * x), inverse=True)).sum(0)
    assert rel(B.N(x), want) < 2e-6
    # ... which is within bfloat16's three digits of the original.
    assert rel(B.N(x), A.N(x)) < 1e-2
    w = torch.rand(shape, generator=g).to(device)
    assert (
        rel(
            mr.Diagonal(w.to(torch.bfloat16))(x),
            w.to(torch.bfloat16).to(torch.float32) * x,
        )
        < 1e-6
    )


def test_nufft_transfer_function_is_stored_real():
    traj = random_traj((16, 12), (200,), 5)
    N = mr.NUFFT(traj, (16, 12), toeplitz="sets").N
    assert len(N.terms) == 4  # one per frequency set, at the image's size
    for _, term in N.terms:
        function = [f for f in term.factors if type(f) is mr.Diagonal]
        assert len(function) == 1
        assert function[0].weights.dtype == torch.float32
        assert tuple(function[0].weights.shape) == (16, 12)
        # The set's linear phase is a ramp per axis, not a volume.
        ramps = [f for f in term.factors if type(f).__name__ == "_Ramp"]
        assert sorted(f.weights.numel() for f in ramps) == [12, 16]
    whole = mr.NUFFT(traj, (16, 12)).N  # every frequency at once, on the CPU
    x = torch.randn(16, 12, dtype=torch.complex64)
    assert rel(whole(x), N(x)) < 1e-6
    (function,) = (f for f in whole.factors if type(f) is mr.Diagonal)
    assert function.weights.dtype == torch.float32
    assert tuple(function.weights.shape) == (32, 24)
    lean = mr.NUFFT(traj, (16, 12), storage=torch.bfloat16)
    assert rel(lean.N(x), N(x)) < 5e-3  # bfloat16 rounds at 2^-9
    assert "not in the kernel catalog" not in lean.N.plan()
    grid = mr.NUFFT(traj, (16, 12), toeplitz="grid")
    assert rel(grid.N(x), N(x)) < 1e-5
    assert "Resize" in grid.N.plan() and "1 fused kernel" in grid.N.plan()


@pytest.mark.parametrize("shape", [(16, 12), (15, 9), (3, 8, 7), (2, 6, 5, 4)])
def test_toeplitz_by_frequency_sets_is_the_gridding_normal(shape):
    """The doubled grid is never made: 2^d transforms at the image's size
    (BART's linear phases) give A^H A, for even and odd sizes, with a batch."""
    ndim = 3 if len(shape) == 4 else 2
    spatial = shape[-ndim:]
    g = torch.Generator().manual_seed(111)
    traj = (torch.rand(300, ndim, generator=g) - 0.5) * torch.tensor(spatial)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    # By name: in 3-D the CPU's default is the zero-filled convolution in
    # panels (test_the_cpu_default_in_3d_is_the_convolution_in_panels).
    A = mr.NUFFT(traj, shape, toeplitz="sets")
    G = mr.NUFFT(traj, shape, toeplitz=False)
    assert rel(A.N(x), G.N(x)) < 5e-3
    plan = A.N.plan()
    assert f"sum of {2**ndim} terms" in plan and "not in the kernel catalog" not in plan
    if len(shape) > ndim:
        maps = torch.randn(shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, spatial)
        v = torch.randn(spatial, dtype=torch.complex64, generator=g)
        E, Eg = A @ C, G @ C
        assert rel(E.N(v), Eg.N(v)) < 5e-3
        plan = E.N.plan()  # the maps are inside every set's kernel
        assert plan.count("     - Coils.H @ Ramp.H @") == 2**ndim
        assert "not in the kernel catalog" not in plan


# --- double precision is an opt-in ---------------------------------------------


def test_double_precision_is_refused_without_its_kernels():
    x = torch.randn(4, 6, dtype=torch.complex128)
    with pytest.raises(mr.MissingKernel, match="double"):
        mr.FFT((4, 6), axes=(0, 1), centred=True)(x)


def test_double_precision_from_the_same_source(monkeypatch, tmp_path):
    import shutil

    if not shutil.which("mlir-translate-18"):
        pytest.skip("needs the compiler (LLVM 18), which an installation does not have")
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    g = torch.Generator().manual_seed(31)
    nc, shape = 3, (10, 9)  # an odd size: phase weights in double too
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g)  # stored single
    mask = (torch.rand(shape, generator=g) < 0.5).float()
    x = torch.randn(shape, dtype=torch.complex128, generator=g)
    A = (
        mr.Sampling(mask, maps.shape)
        @ mr.FFT(maps.shape, axes=(1, 2), centred=True)
        @ mr.Coils(maps, shape)
    )
    got = A.N(x)
    assert got.dtype == torch.complex128
    m = maps.to(torch.complex128)
    want = (m.conj() * fftc(mask * fftc(m * x), inverse=True)).sum(0)
    assert rel(got, want) < 1e-13
    assert A.N(x.to(torch.complex64)).dtype == torch.complex64


# --- user operators written in PyTorch, and proximal solvers --------------------


@pytest.mark.parametrize("device", DEVICES)
def test_a_torch_function_composes_with_compiled_operators(device):
    g = torch.Generator().manual_seed(51)
    nc, shape = 3, (12, 10)
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g).to(device)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    C = mr.Coils(maps, shape)
    F = mr.FFT(maps.shape, axes=(1, 2), centred=True)
    roll = mr.TorchOp(
        lambda v: torch.roll(v, 3, dims=-1) * 2.0, maps.shape, maps.shape, name="Shift"
    )
    A = F @ roll @ C
    plan = A.plan(device)
    assert "PyTorch function, not fused" in plan and "Shift" in plan
    want = fftc(torch.roll(maps * x, 3, dims=-1) * 2.0)
    assert rel(A(x), want) < 2e-6
    y = torch.randn(maps.shape, dtype=torch.complex64, generator=g).to(device)
    lhs, rhs = (
        torch.vdot(y.flatten(), A(x).flatten()),
        torch.vdot(A.H(y).flatten(), x.flatten()),
    )
    assert (
        abs(lhs - rhs) / abs(lhs) < 1e-5
    )  # adjoint derived by automatic differentiation
    given = mr.TorchOp(
        lambda v: torch.roll(v, 3, dims=-1) * 2.0,
        maps.shape,
        maps.shape,
        adjoint=lambda v: torch.roll(v, -3, dims=-1) * 2.0,
    )
    assert rel((F @ given @ C).H(y), A.H(y)) < 1e-6


def test_cg_matches_a_direct_solve_and_fista_recovers_a_sparse_image():
    g = torch.Generator().manual_seed(52)
    shape = (16, 16)
    mask = (torch.rand(shape, generator=g) < 0.6).float()
    A = mr.Sampling(mask) @ mr.FFT(shape, axes=(0, 1), centred=True)
    truth = torch.zeros(shape, dtype=torch.complex64)
    idx = torch.randperm(256, generator=g)[:12]
    truth.view(-1)[idx] = torch.randn(12, dtype=torch.complex64, generator=g) * 3
    y = A(truth)
    # CG against the closed form of (A^H A + lam) x = A^H y in k-space.
    lam = 0.1
    x = mr.cg(A.N, A.H(y), lam=lam, iters=50, tol=1e-7, check=1)
    want = fftc(fftc(A.H(y)) / (mask + lam), inverse=True)
    assert rel(x, want) < 1e-4
    assert abs(mr.max_eig(A.N, truth) - 1.0) < 1e-3
    rec = mr.fista(
        A.N, A.H(y), lambda v, step: mr.soft_threshold(v, 0.01 * step), iters=300
    )
    assert rel(rec, truth) < 0.05 and rel(A.H(y), truth) > 0.3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape,axes", [((9, 8), None), ((3, 6, 7, 5), (1, 2, 3)), ((4, 10), (1,))]
)
def test_gradient_and_its_adjoint(device, shape, axes):
    g = torch.Generator().manual_seed(61)
    G = mr.Gradient(shape, axes=axes)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    want = torch.stack([torch.roll(x, -1, dims=a) - x for a in G.axes])
    assert rel(G(x), want) < 1e-6
    y = torch.randn(G.oshape, dtype=torch.complex64, generator=g).to(device)
    back = sum(torch.roll(y[i], 1, dims=a) - y[i] for i, a in enumerate(G.axes))
    assert rel(G.H(y), back) < 1e-6
    assert "1 fused kernel" in G.N.plan(device)
    assert (
        rel(
            G.N(x),
            sum(torch.roll(want[i], 1, dims=a) - want[i] for i, a in enumerate(G.axes)),
        )
        < 2e-6
    )


@pytest.mark.parametrize("device", DEVICES)
def test_total_variation_reconstruction_by_admm(device):
    g = torch.Generator().manual_seed(71)
    shape = (32, 32)
    truth = torch.zeros(shape)
    truth[6:20, 8:26] = 1.0
    truth[12:28, 4:14] += 0.5
    truth = truth.to(torch.complex64).to(device)
    mask = (torch.rand(shape, generator=g) < 0.35).float()
    mask[14:18, 14:18] = 1.0
    A = mr.Sampling(mask.to(device)) @ mr.FFT(shape, axes=(0, 1), centred=True)
    y = A(truth)
    rec = mr.admm(
        A.N,
        A.H(y),
        mr.priors.TotalVariation((0, 1), 0.01, isotropic=False),
        rho=0.5,
        iters=80,
    )
    assert rel(rec, truth) < 0.05 < 0.3 < rel(A.H(y), truth)


# --- nonlinear signal models in front of compiled encoding ----------------------


def _t2_fit(device, model_op, truth, x0, te):
    """Multi-echo data through coil maps, a Cartesian mask per echo and FFT;
    fit by Gauss-Newton with the encoding's fused normal kernel."""
    g = torch.Generator().manual_seed(81)
    shape = truth.shape[:-1]
    ne, nc = len(te), 3
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g)
    maps = (maps / maps.abs().pow(2).sum(0).sqrt()).to(device)
    mask = (torch.rand(ne, *shape, generator=g) < 0.7).float().to(device)
    full = (nc, ne, *shape)  # coils, echoes, y, x
    C = mr.Coils(maps[:, None], (ne, *shape))
    F = mr.FFT(full, axes=(2, 3), centred=True)
    E = mr.Sampling(mask, full) @ F @ C
    assert "1 fused kernel" in E.N.plan(device)
    M = mr.SignalModel(model_op)
    y = E(M(truth.to(device)))
    fit = mr.gauss_newton(M, E, y, x0.to(device), iters=12, cg_iters=15)
    return fit, M, E


@pytest.mark.parametrize("device", DEVICES)
def test_parameter_fit_through_compiled_encoding_with_a_torch_model(device):
    g = torch.Generator().manual_seed(82)
    shape, te = (12, 10), torch.tensor([10.0, 30.0, 50.0, 80.0, 120.0])

    def model(x):  # (..., [rate, re, im]) -> (..., echoes)
        amp = torch.complex(x[..., 1], x[..., 2])
        return amp[..., None] * torch.exp(-x[..., :1] * te.to(x.device) / 100.0)

    truth = torch.stack(
        [
            1.0 + torch.rand(shape, generator=g),
            1 + torch.rand(shape, generator=g),
            torch.rand(shape, generator=g) - 0.5,
        ],
        -1,
    )
    x0 = torch.tensor([1.5, 1.0, 0.0]).expand(*shape, 3).clone()
    fit, M, E = _t2_fit(device, model, truth, x0, te)
    assert rel(fit.cpu(), truth) < 1e-3
    # The Jacobian's adjoint is the adjoint for real parameters.
    J = M.linearize(x0.to(device))
    d = torch.randn(x0.shape, generator=g).to(device)
    v = torch.randn(J.oshape, dtype=torch.complex64, generator=g).to(device)
    lhs = torch.vdot(v.flatten(), J(d).flatten()).real
    rhs = (J.H(v) * d).sum()
    assert abs(lhs - rhs) / abs(lhs) < 1e-4


def test_parameter_fit_with_a_blochsim_model():
    pytest.importorskip("blochsim")
    try:
        from blochsim import ModelOperator
        from blochsim.models import MultiEchoModel
    except Exception as err:  # the layout of blochsim's namespaces is its own
        pytest.skip(f"blochsim's multi-echo model is not where this test looks: {err}")
    g = torch.Generator().manual_seed(83)
    shape, te = (8, 8), torch.tensor([10.0, 30.0, 50.0, 80.0, 120.0])
    op = ModelOperator(
        MultiEchoModel(TE=te), "T2", bounds={"T2": (10.0, 300.0)}, execution="cpu"
    )
    truth = op.initial(shape, T2=80.0)
    truth[..., 0] += 0.3 * torch.randn(shape, generator=g).to(truth.dtype)
    x0 = op.initial(shape, T2=80.0)
    fit, M, E = _t2_fit("cpu", op, truth, x0, te)
    assert rel(M(fit), M(truth)) < 1e-3


# --- priors -------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4"])
def test_wavelet_is_orthogonal(device, wavelet):
    g = torch.Generator().manual_seed(91)
    shape = (3, 32, 24)
    W = mr.Wavelet(shape, axes=(1, 2), levels=3, wavelet=wavelet)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    c = W(x)
    assert abs(float(c.norm() / x.norm()) - 1) < 1e-5
    assert rel(W.H(c), x) < 1e-5
    from mrlang._priors import TorchWavelet

    assert "1 fused kernel" in W.plan(device)
    assert rel(c, TorchWavelet(shape, axes=(1, 2), levels=3, wavelet=wavelet)(x)) < 1e-5
    smooth = torch.ones(shape, dtype=torch.complex64, device=device)
    cs = W(smooth)
    assert (
        float(cs[:, :4, :3].norm() / cs.norm()) > 0.9999
    )  # a constant lives in the coarsest band


def test_wavelet_regularised_reconstruction_and_low_rank_threshold():
    g = torch.Generator().manual_seed(92)
    shape = (32, 32)
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij"
    )
    truth = ((xx**2 + yy**2 < 0.5).float() + 0.5 * (xx.abs() < 0.3).float()).to(
        torch.complex64
    )
    mask = (torch.rand(shape, generator=g) < 0.4).float()
    mask[12:20, 12:20] = 1.0
    A = mr.Sampling(mask) @ mr.FFT(shape, axes=(0, 1), centred=True)
    y = A(truth)
    W = mr.Wavelet(shape, levels=3, wavelet="haar")
    # Synthesis form: solve for coefficients c with x = W^H c.
    B = A @ W.H
    c = mr.fista(
        lambda v: B.H(B(v)),
        B.H(y),
        lambda v, step: mr.soft_threshold(v, 0.02 * step),
        step=1.0,
        iters=150,
    )
    assert rel(W.H(c), truth) < 0.6 * rel(A.H(y), truth)

    series = torch.randn(6, 1, 1, dtype=torch.complex64, generator=g) * torch.randn(
        1, 16, 16, dtype=torch.complex64, generator=g
    )
    noisy = series + 0.05 * torch.randn(6, 16, 16, dtype=torch.complex64, generator=g)
    den = mr.low_rank_threshold(noisy, 0.5, block=8)
    assert rel(den, series) < rel(noisy, series)
    assert rel(mr.low_rank_threshold(series, 0.0), series) < 1e-5


# --- temporal basis --------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_matrix_along_an_axis(device):
    g = torch.Generator().manual_seed(101)
    x = torch.randn(3, 4, 6, 5, dtype=torch.complex64, generator=g).to(device)
    B = torch.randn(7, 4, dtype=torch.complex64, generator=g).to(device)
    M = mr.Mix(B, x.shape, axis=1)
    assert rel(M(x), torch.einsum("tk,ckyx->ctyx", B, x)) < 1e-6
    y = torch.randn(M.oshape, dtype=torch.complex64, generator=g).to(device)
    assert rel(M.H(y), torch.einsum("tk,ctyx->ckyx", B.conj(), y)) < 1e-6
    W = torch.randn(4, 4, 6, 5, dtype=torch.complex64, generator=g).to(device)
    assert (
        rel(mr.Mix(W, x.shape, axis=1)(x), torch.einsum("kjyx,cjyx->ckyx", W, x)) < 1e-6
    )
    R = torch.randn(7, 4, generator=g).to(device)
    assert (
        rel(
            mr.Mix(R, (4, 6, 5), axis=0)(x[0]),
            torch.einsum("tk,kyx->tyx", R.to(torch.complex64), x[0]),
        )
        < 1e-6
    )


@pytest.mark.parametrize("device", DEVICES)
def test_subspace_normal_never_forms_the_frames(device):
    g = torch.Generator().manual_seed(102)
    nc, K, T, shape = 3, 4, 20, (12, 10)
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g).to(device)
    basis = torch.linalg.qr(torch.randn(T, K, dtype=torch.complex64, generator=g))[
        0
    ].to(device)
    mask = (torch.rand(T, *shape, generator=g) < 0.3).float().to(device)
    coeffs = torch.randn(K, *shape, dtype=torch.complex64, generator=g).to(device)
    C = mr.Coils(maps[:, None], (K, *shape))
    F = mr.FFT(C.oshape, axes=(2, 3), centred=True)
    B = mr.Mix(basis, C.oshape, axis=1)
    E = mr.Sampling(mask, B.oshape) @ B @ F @ C
    assert E.oshape == (nc, T, *shape)
    k = fftc(maps[:, None] * coeffs)  # (nc, K, y, x)
    frames = mask * torch.einsum("tk,ckyx->ctyx", basis, k)
    assert rel(E(coeffs), frames) < 2e-6
    want = (
        maps[:, None].conj()
        * fftc(torch.einsum("tk,ctyx->ckyx", basis.conj(), mask * frames), inverse=True)
    ).sum(0)
    plan = E.N.plan(device)
    assert "1 fused kernel" in plan
    assert not any(
        f.oshape[1] == T for f in E.N._factors() if len(f.oshape) == 4
    )  # no frame-sized step
    assert rel(E.N(coeffs), want) < 5e-6
    assert rel(E.H(frames), want) < 5e-6 and "1 fused kernel" in E.H.plan(device)
    rec = mr.cg(E.N, E.H(E(coeffs)), lam=1e-4, iters=40)
    assert rel(E(rec), E(coeffs)) < 1e-2


def test_a_mask_of_whole_readouts_is_reduced_once(monkeypatch):
    """The matrix of a sample comes from one of each readout, so nothing of the size
    of all the frames is made on the way."""
    g = torch.Generator().manual_seed(5)
    K, T, shape = 3, 20, (6, 5, 16)
    basis = torch.linalg.qr(torch.randn(T, K, dtype=torch.complex64, generator=g))[0]
    lines = (torch.rand(T, *shape[:2], 1, generator=g) < 0.4).float()
    B = mr.Mix(basis, (K, *shape))
    sizes, taken = [], torch.Tensor.abs
    monkeypatch.setattr(
        torch.Tensor, "abs", lambda t: sizes.append(t.numel()) or taken(t)
    )
    kernel = _linop._gram(mr.Sampling(lines, B.oshape), B)
    assert sizes == [lines.numel()]
    whole = lines.expand(T, *shape).contiguous()
    want = _linop._gram(mr.Sampling(whole, B.oshape), B)
    assert sizes[1] == whole.numel()
    assert kernel.weights.shape == want.weights.shape == (6, *shape)
    assert rel(kernel.weights, want.weights) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_amplitude_in_closed_form_by_variable_projection(device):
    g = torch.Generator().manual_seed(111)
    shape, te = (10, 12), torch.tensor([10.0, 30.0, 50.0, 80.0, 120.0, 200.0])

    def model(x):  # (..., [rate]) -> (..., echoes), unit amplitude
        return torch.exp(-x * te.to(x.device) / 100.0).to(torch.complex64)

    rate = (0.5 + 2 * torch.rand(*shape, 1, generator=g)).to(device)
    amp = torch.randn(shape, dtype=torch.complex64, generator=g).to(device) * 5
    M = mr.SignalModel(model)
    images = amp * M(rate)
    start = torch.full((*shape, 1), 1.0, device=device)
    fit, a = mr.varpro(M, images, start, iters=10)
    assert rel(fit, rate) < 1e-3
    assert rel(a, amp) < 1e-3


@pytest.mark.parametrize("spatial", [(24, 20), (12, 16, 10)])
@pytest.mark.parametrize("weighted", [False, True])
def test_coil_maps_fused_into_cufinufft(spatial, weighted):
    """On CUDA the coil maps and weights are applied inside cuFINUFFT's own
    passes; the result is that of the separate steps, also when the coils
    take several FFT batches with a partial last one."""
    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA card")
    torch.manual_seed(0)
    dev, ndim, coils = "cuda", len(spatial), 5
    sizes = torch.tensor(list(reversed(spatial)), dtype=torch.float32)
    traj = ((torch.rand(700, ndim) - 0.5) * sizes).to(dev)
    maps = torch.randn(coils, *spatial, dtype=torch.complex64, device=dev)
    w = torch.randn(700, dtype=torch.complex64, device=dev) if weighted else None
    x = torch.randn(spatial, dtype=torch.complex64, device=dev)
    y = torch.randn(coils, 700, dtype=torch.complex64, device=dev)
    for max_batch in (0, 2):
        A = mr.NUFFT(
            traj, (coils, *spatial), weights=w, toeplitz=False, max_batch=max_batch
        )
        E = A @ mr.Coils(maps, spatial)
        assert "coil maps and weights fused" in E.plan(dev)
        assert "coil maps and weights fused" in E.H.plan(dev)
        assert rel(E(x), A(maps * x)) < 1e-5
        assert rel(E.H(y), (maps.conj() * A.H(y)).sum(0)) < 1e-5
        assert (
            abs(
                torch.vdot(E(x).flatten(), y.flatten())
                - torch.vdot(x.flatten(), E.H(y).flatten())
            )
            < 1e-3 * y.norm() * x.norm()
        )
        both = E.H @ E
        assert both.plan(dev).count("fused") == 2
        assert rel(both(x), E.H(E(x))) < 1e-5


# --- slabs, streams and the memory budget ---------------------------------------


def _sense(nc, n, device, maps_device=None):
    g = torch.Generator().manual_seed(101)
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, n, generator=g) < 0.4).float()
    maps = maps.to(maps_device or device)
    C = mr.Coils(maps, (n, n))
    F = mr.FFT((nc, n, n), axes=(-2, -1), centred=True)
    P = mr.Sampling(mask.to(device), (nc, n, n))
    return P, F, C


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("slab", [1, 3, 8])
def test_slabs_give_the_result_of_the_whole_operator(device, slab):
    nc, n = 8, 32
    g = torch.Generator().manual_seed(102)
    P, F, C = _sense(nc, n, device)
    x = torch.randn(n, n, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(nc, n, n, dtype=torch.complex64, generator=g).to(device)
    A = P @ F @ C
    want = A(x), A.H(y), A.N(x), (P @ F)(y)
    with mr.memory(slab=slab):
        B = P @ F @ C
        got = B(x), B.H(y), B.N(x), (P @ F)(y)
        if slab < nc:
            assert f"slab(s) of {slab}" in B.N.plan(device)
        xg = x.clone().requires_grad_(True)
        B.N(xg).abs().sum().backward()
    for a, b in zip(got, want, strict=True):
        assert rel(a, b) < 1e-5
    assert torch.isfinite(xg.grad).all()


def test_a_small_budget_makes_slabs_by_itself(monkeypatch):
    monkeypatch.setenv("MRLANG_LINES", "0")  # holds an image of every coil
    nc, n = 8, 32
    P, F, C = _sense(nc, n, "cpu")
    A = P @ F @ C
    assert "runs whole" in A.N.plan()
    x = torch.randn(n, n, dtype=torch.complex64)
    want = A.N(x)
    with mr.memory(budget=3 * 8 * n * n):  # room for three coils
        B = P @ F @ C
        assert "3 slab(s) of 3" in B.N.plan()
        assert "headroom" in B.N.plan()
        assert rel(B.N(x), want) < 1e-5


def test_flat_images_of_a_thread_each_stay_in_the_budget():
    """The line kernel walks the coils of flat images with an image a thread;
    where not even those fit, it is given slabs of the coils."""
    from mrlang import _runtime

    P, F, C = _sense(8, 32, "cpu")
    if not _runtime.line_kernel((P @ F @ C).N, torch.device("cpu")):
        pytest.skip("lines_cpu_*.so is not built")
    x, threads = torch.randn(32, 32, dtype=torch.complex64), torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with mr.memory(budget=1 << 20):
            A = P @ F @ C
            assert "walks the entries itself" in A.N.plan()
            want = A.N(x)
        with mr.memory(budget=3 * 8 * 32 * 32):
            B = P @ F @ C
            assert "3 slab(s) of 3" in B.N.plan()
            assert rel(B.N(x), want) < 1e-6
    finally:
        torch.set_num_threads(threads)


def test_coil_maps_in_host_memory_are_streamed_to_the_card():
    """The dual stream: maps stay in page-locked host memory and cross a slab
    at a time while the previous slab is computed; k-space may stay there too."""
    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA card")
    nc, n = 8, 32
    g = torch.Generator().manual_seed(103)
    P, F, C = _sense(nc, n, "cuda")
    x = torch.randn(n, n, dtype=torch.complex64, generator=g).cuda()
    y = torch.randn(nc, n, n, dtype=torch.complex64, generator=g).cuda()
    A = P @ F @ C
    want = A(x), A.H(y), A.N(x)
    for pinned in (True, False):
        maps = C.weights.cpu()
        Ch = mr.Coils(mr.pin(maps) if pinned else maps, (n, n))
        for slab in (2, 3, 8):
            # Pageable maps would be page-locked where they lie; one stream
            # leaves them as they are.
            with mr.memory(slab=slab, streams=None if pinned else 1):
                B = P @ F @ Ch
                plan = B.N.plan("cuda")
                assert "host memory" in plan
                assert ("2 stream(s)" in plan) == pinned
                for _ in range(2):  # the second application reuses the staging buffers
                    got = B(x), B.H(y), B.N(x)
                    for a, b in zip(got, want, strict=True):
                        assert a.device.type == "cuda"
                        assert rel(a, b) < 1e-5
    # k-space in host memory, arithmetic on the card, result back on the host
    Pm = mr.Sampling(P.weights.cpu(), (nc, n, n))
    Bh = Pm @ F @ mr.Coils(mr.pin(C.weights.cpu()), (n, n))
    with mr.memory(device="cuda", slab=3):
        back = Bh.H(mr.pin(y.cpu()))
        fwd = Bh(x.cpu())
    assert back.device.type == "cpu" and fwd.device.type == "cpu"
    assert rel(back, want[1].cpu()) < 1e-5
    assert rel(fwd, want[0].cpu()) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_nufft_runs_in_slabs_of_coils(device):
    """Forward, adjoint and both normal operators of a non-Cartesian SENSE
    encoding a slab of coils at a time; on CUDA with the maps on the host."""
    g = torch.Generator().manual_seed(104)
    nc, n, m = 6, 24, 500
    traj = ((torch.rand(m, 2, generator=g) - 0.5) * n).to(device)
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g).to(device)
    x = torch.randn(n, n, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(nc, m, dtype=torch.complex64, generator=g).to(device)
    N = mr.NUFFT(traj, (nc, n, n))
    G = mr.NUFFT(traj, (nc, n, n), toeplitz=False)
    C = mr.Coils(maps, (n, n))
    E, Eg = N @ C, G @ C
    want = E(x), E.H(y), E.N(x), Eg.N(x)
    banks = [maps] + ([mr.pin(maps.cpu())] if device == "cuda" else [])
    for bank in banks:
        Cs = mr.Coils(bank, (n, n))
        with mr.memory(slab=4):  # 4 does not divide 6: slabs of 3
            E2, Eg2 = N @ Cs, G @ Cs
            assert "2 slab(s) of 3" in E2.plan(device)
            got = E2(x), E2.H(y), E2.N(x), Eg2.N(x)
        for a, b in zip(got, want, strict=True):
            assert a.device.type == device
            assert rel(a, b) < 1e-5


# --- the names shared with bartorch -------------------------------------------


def test_operators_under_bartorch_names():
    x = torch.randn(6, 8, dtype=torch.complex64)
    F = mr.FFT((6, 8), axes=(0, 1))  # centred unless told otherwise
    want = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x), norm="ortho"))
    assert rel(F(x), want) < 1e-6
    inverse = mr.FFT((6, 8), axes=(0, 1), inverse=True)
    assert rel(inverse(F(x)), x) < 1e-6
    assert rel(inverse.H(x), F(x)) < 1e-6
    assert rel(mr.FFT((6, 8), axes=-1, centered=False)(x), mr_fft(x, -1)) < 1e-6

    column = torch.tensor([1.0, 0, 1, 0, 1, 1])[:, None]
    for pattern in (column, column.bool(), column.to(torch.complex64)):
        P = mr.Sampling(pattern, (6, 8))
        assert rel(P(x), column * x) == 0 and not P.weights.is_complex()
    with pytest.raises(ValueError, match="real"):
        mr.Sampling(1j * column, (6, 8))
    with pytest.raises(ValueError, match="broadcast"):
        mr.Diagonal(torch.ones(3, 6, 8), (6, 8))  # that is Coils


def mr_fft(x, dim):
    return torch.fft.fft(x, dim=dim, norm="ortho")


def test_coils_share_maps_between_the_images_of_a_series():
    maps = torch.randn(3, 6, 8, dtype=torch.complex64)
    x = torch.randn(5, 6, 8, dtype=torch.complex64)
    C = mr.Coils(maps, (5, 6, 8))
    assert rel(C(x), maps[:, None] * x) < 1e-6
    assert rel(C.H(C(x)), (maps.abs() ** 2).sum(0) * x) < 1e-6
    with pytest.raises(ValueError, match="maps of shape"):
        mr.Coils(maps, (8,))


@pytest.mark.parametrize("oshape", [(8, 12), (4, 6), (8, 6), (6, 8), (7, 5)])
def test_resize_keeps_the_centre(oshape):
    x = torch.zeros(6, 8, dtype=torch.complex64)
    x[3, 4] = 1
    R = mr.Resize(oshape, (6, 8))
    y = R(x)
    assert tuple(y.shape) == oshape and y[oshape[0] // 2, oshape[1] // 2] == 1
    u, v = (
        torch.randn(6, 8, dtype=torch.complex64),
        torch.randn(oshape, dtype=torch.complex64),
    )
    left = torch.vdot(R(u).flatten(), v.flatten())
    right = torch.vdot(u.flatten(), R.H(v).flatten())
    assert abs(left - right) < 1e-4


def test_solver_vectors_come_out_of_the_operator_budget(monkeypatch):
    """One budget for the operator and the solver: inside cg the operator is
    planned once, with what the four vectors of the solver leave."""
    monkeypatch.setenv("MRLANG_LINES", "0")  # holds an image of every coil
    g = torch.Generator().manual_seed(105)
    nc, n = 8, 32
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g)
    x = torch.randn(n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, n, generator=g) < 0.6).float()
    A = mr.Sense(maps, mask=mask)  # fully sampled, A.N would need no slabs
    b = A.H(A(x))
    want = mr.cg(A.N, b, iters=8)
    kib = 1024  # an image is 8 KiB, which is what a kernel holds for a coil
    with mr.memory(budget=60 * kib):
        N = A.N
        assert "slab(s) of 7 " in N.plan()
        seen = []

        def normal(v):
            seen.append(N.plan().splitlines()[-1])
            return N(v)

        with torch.no_grad():  # with gradients cg applies it once more, after the solve
            got = mr.cg(normal, b, iters=8)
        assert rel(mr.cg(N, b, iters=8), want) < 1e-5  # in slabs, by the planner
        with mr.reserve(b, 100):  # more than the budget: one entry at a time
            assert "slab(s) of 1 " in N.plan()
            assert rel(N(x), A.N(x)) < 1e-5
    assert all("slab(s) of 3 " in line for line in seen), seen[0]
    assert "set aside for the solver" in seen[0]
    assert rel(got, want) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_pin_locks_host_memory_where_it_is():
    import gc

    a = torch.randn(1 << 16, dtype=torch.complex64)
    ptr = a.data_ptr()
    b = mr.pin(a)
    assert b is a and a.is_pinned() and a.data_ptr() == ptr
    assert mr.pin(a) is a  # once
    on_card = a.to("cuda", non_blocking=True)
    assert torch.equal(on_card.cpu(), a)
    other = a.detach()  # shares the memory, does not keep ``a`` alive
    keep = other.clone()
    del a, b, on_card
    gc.collect()
    assert torch.equal(other, keep) and not other.is_pinned()  # released, still valid
    c = mr.pin(torch.randn(64, dtype=torch.complex64), copy=True)
    assert c.is_pinned()
    odd = torch.randn(8, 8, dtype=torch.complex64)[:, ::2]
    assert mr.pin(odd).is_pinned()  # not contiguous: a page-locked copy


def test_slabs_after_the_operator_ran_whole():
    """An operator that has run whole keeps a plan; its slabs must not
    inherit it (they once did, and every slab but the first was wrong)."""
    g = torch.Generator().manual_seed(106)
    nc, n, m = 6, 24, 500
    traj = (torch.rand(m, 2, generator=g) - 0.5) * n
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g)
    x = torch.randn(n, n, dtype=torch.complex64, generator=g)
    E = mr.NUFFT(traj, (nc, n, n)) @ mr.Coils(maps, (n, n))
    want, normal = E(x), E.N(x)
    with mr.memory(slab=3):
        assert rel(E(x), want) < 1e-5
        assert rel(E.N(x), normal) < 1e-5
        assert rel(E.H(want), E.H(want.clone())) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_two_streams_wait_for_work_queued_on_the_card():
    """The copy stream must not fill staging buffers while kernels queued on
    the main stream still use that memory (it once did: wrong results)."""
    g = torch.Generator().manual_seed(107)
    nc, n = 16, 128
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, n, generator=g) > 0.5).float().cuda()
    x = torch.randn(n, n, dtype=torch.complex64, generator=g).cuda()
    F = mr.FFT((nc, n, n), axes=(1, 2))
    P = mr.Sampling(mask, (nc, n, n))
    want = (P @ F @ mr.Coils(maps.cuda(), (n, n))).N(x)
    bank = mr.pin(maps.clone())
    busy = torch.randn(3000, 3000, device="cuda")
    for _ in range(20):
        torch.cuda.synchronize()
        with mr.memory(slab=4, streams=2):
            N = (P @ F @ mr.Coils(bank, (n, n))).N  # new buffers every time
            # Blocks of the staging buffers' size (PyTorch pools by size)...
            junk = [
                torch.empty(4, n, n, dtype=torch.complex64, device="cuda")
                for _ in range(4)
            ]
            for _ in range(3):
                busy @ busy  # ...the main stream kept busy...
            for j in junk:
                j.fill_(7)  # ...and writes to them queued behind that.
            del j, junk  # their memory is what the staging buffers get
            first = N(x)
            second = N(x)
        assert rel(first, want) < 1e-5 and rel(second, want) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("streams", [1, 2])
@pytest.mark.parametrize("slab", [1, 4, 6, 16])
def test_slab_walk_back_and_forth(streams, slab):
    """Applications walk the slabs in alternate directions and reuse the slab
    of maps the one before left on the card; every one gives the same result,
    also with a shorter last slab and with a single slab."""
    g = torch.Generator().manual_seed(108)
    nc, n = 14, 48
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, n, generator=g) > 0.5).float().cuda()
    F = mr.FFT((nc, n, n), axes=(1, 2))
    P = mr.Sampling(mask, (nc, n, n))
    A_card = P @ F @ mr.Coils(maps.cuda(), (n, n))
    with mr.memory(slab=slab, streams=streams):
        A = P @ F @ mr.Coils(mr.pin(maps.clone()), (n, n))
        N = A.N
        for i in range(5):
            x = torch.randn(n, n, dtype=torch.complex64, generator=g).cuda()
            assert rel(N(x), A_card.N(x)) < 1e-5, i
            y = A_card(x)
            assert rel(A(x), y) < 1e-5 and rel(A.H(y), A_card.H(y)) < 1e-5, i


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("streams", [1, 2])
def test_maps_changed_in_place_are_staged_again(streams):
    g = torch.Generator().manual_seed(109)
    nc, n = 8, 48
    maps = mr.pin(torch.randn(nc, n, n, dtype=torch.complex64, generator=g))
    x = torch.randn(n, n, dtype=torch.complex64, generator=g).cuda()
    F = mr.FFT((nc, n, n), axes=(1, 2))
    with mr.memory(slab=2, streams=streams):
        A = F @ mr.Coils(maps, (n, n))
        for _ in range(4):
            want = (F @ mr.Coils(maps.cuda(), (n, n)))(x)
            assert rel(A(x), want) < 1e-5
            maps.mul_(1.5).add_(0.1)  # as a joint estimation of the maps would


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_host_maps_are_page_locked_without_asking():
    g = torch.Generator().manual_seed(110)
    nc, n = 8, 48
    maps = torch.randn(nc, n, n, dtype=torch.complex64, generator=g)  # pageable
    x = torch.randn(n, n, dtype=torch.complex64, generator=g).cuda()
    F = mr.FFT((nc, n, n), axes=(1, 2))
    want = (F @ mr.Coils(maps.cuda(), (n, n)))(x)
    with mr.memory(slab=2, streams=1):
        A = F @ mr.Coils(maps, (n, n))
        assert rel(A(x), want) < 1e-5 and not maps.is_pinned()
    with mr.memory(slab=2):
        A = F @ mr.Coils(maps, (n, n))
        assert "2 stream(s)" in A.plan("cuda") and "page-locked" in A.plan("cuda")
        assert rel(A(x), want) < 1e-5 and maps.is_pinned()


def test_lazily_conjugated_tensors_are_read_as_they_are():
    """``x.conj()`` only sets a flag, which a kernel does not see."""
    x = torch.randn(4, 16, dtype=torch.complex64)
    w = torch.randn(4, 16, dtype=torch.complex64)
    m = torch.randn(3, 4, dtype=torch.complex64)
    assert x.conj().is_conj() and x.conj().imag.is_neg()
    ops = [mr.Diagonal(w), mr.Mix(m, (4, 16), axis=0), mr.FFT((4, 16), axes=(1,))]
    ops += [
        ops[1] @ ops[0],
        mr.TorchOp(torch.conj, (4, 16), (4, 16), adjoint=torch.conj),
    ]
    ops.append(ops[2] @ ops[-1])
    for A in ops:
        torch.testing.assert_close(A(x.conj()), A(x.conj().resolve_conj()))
        leaf = x.clone().requires_grad_()
        v = torch.randn(A.oshape, dtype=torch.complex64)
        (A(leaf).conj() * v).real.sum().backward()  # a gradient that is conjugated
        torch.testing.assert_close(leaf.grad, A.H(v).resolve_conj())
    torch.testing.assert_close(mr.Diagonal(w.conj())(x), w.conj() * x)
    torch.testing.assert_close(mr.Mix(m.conj(), (4, 16), axis=0)(x), m.conj() @ x)


def test_forward_mode_is_the_operator_itself():
    from torch.autograd import forward_ad

    A = mr.FFT((4, 16), axes=(1,)) @ mr.Diagonal(torch.randn(4, 16))
    x, d = torch.randn(2, 4, 16, dtype=torch.complex64)
    with forward_ad.dual_level():
        y, dy = forward_ad.unpack_dual(A(forward_ad.make_dual(x, d)))
    torch.testing.assert_close(dy, A(d))


def test_packed_hermitian_matrix_is_the_full_one():
    """A Hermitian matrix by its upper triangle, in BART's order
    (upper_triag_idx, src/num/triagmat.c)."""
    from mrlang._linop import pack_upper

    torch.manual_seed(0)
    for dtype in (torch.complex64, torch.float32):
        M = torch.randn(4, 4, 6, 5, dtype=dtype)
        M = M + M.conj().transpose(0, 1)
        packed = pack_upper(M)
        assert tuple(packed.shape) == (10, 6, 5)
        assert torch.equal(packed[1 + 3 * 4 // 2], M[1, 3])
        x = torch.randn(3, 4, 6, 5, dtype=torch.complex64)
        full = mr.Mix(M, (3, 4, 6, 5), axis=1)
        lean = mr.Mix(packed, (3, 4, 6, 5), axis=1, packed=True)
        assert lean.H is lean
        assert rel(lean(x), full(x)) < 1e-6
    with pytest.raises(ValueError, match="upper triangle"):
        mr.Mix(torch.randn(9, 6, 5), (4, 6, 5), packed=True)


def test_basis_realness_is_bartorchs_test():
    """bartorch's basis_is_real (src/csrc/substitute/nufft_finufft.c): real,
    or real after one turn, held against single precision."""
    from mrlang._nufft import _basis_is_real

    torch.manual_seed(0)
    B = torch.randn(3, 7)
    assert _basis_is_real(B)
    assert _basis_is_real(B.to(torch.complex64))
    assert _basis_is_real(B * torch.exp(torch.tensor(0.7j)))
    assert _basis_is_real(B + 1e-6j * torch.randn(3, 7))  # float noise
    assert not _basis_is_real(B + 1e-3j * torch.randn(3, 7))
    assert not _basis_is_real(torch.randn(3, 7, dtype=torch.complex64))
    assert _basis_is_real(torch.zeros(3, 7, dtype=torch.complex64))


@pytest.mark.parametrize("mode", ["sets", "grid"])
@pytest.mark.parametrize("kind", ["real", "turned", "complex"])
@pytest.mark.parametrize("shape", [(12, 10), (8, 6, 6)])
@pytest.mark.parametrize("coils", [False, True])
def test_subspace_toeplitz_keeps_the_upper_triangle(mode, kind, shape, coils):
    """The cases bartorch distinguishes: real and complex basis, 2-D and
    3-D, with and without coil maps.  The function is the upper triangle,
    real when the basis is (also after one turn), and the normal operator
    closes with the two applications of the transform."""
    torch.manual_seed(0)
    n, rank, nc = len(shape), 3, 2
    B = torch.randn(rank, 6, dtype=torch.complex64 if kind == "complex" else None)
    if kind == "turned":
        B = B * torch.exp(torch.tensor(0.7j))
    traj = (torch.rand(6, 40, n) - 0.5) * torch.tensor(shape)
    ishape = (nc, rank, *shape)
    A = mr.NUFFT(traj, ishape, basis=B, toeplitz=mode)
    G = mr.NUFFT(traj, ishape, basis=B, toeplitz=False, tolerance=1e-6)
    N, x = A.N, torch.randn(*ishape, dtype=torch.complex64)
    want = G.H(G(x))
    if coils:
        C = mr.Coils(torch.randn(nc, *shape, dtype=torch.complex64), (rank, *shape))
        N, x = (A @ C).N, torch.randn(rank, *shape, dtype=torch.complex64)
        want = C.H(G.H(G(C(x))))
    assert rel(N(x), want) < 1e-4
    terms = [t for _, t in N.terms] if mode == "sets" else [N]
    assert len(terms) == (2**n if mode == "sets" else 1)
    for term in terms:
        (K,) = (f for f in term.factors if isinstance(f, mr.Mix))
        assert K.packed and K.weights.shape[0] == rank * (rank + 1) // 2
        assert K.weights.is_complex() == (kind == "complex")
    plan = N.plan()
    assert "not in the kernel catalog" not in plan
    if kind != "complex":
        lean = mr.NUFFT(traj, ishape, basis=B, toeplitz=mode, storage=torch.bfloat16)
        Nl = (lean @ C).N if coils else lean.N
        assert rel(Nl(x), want) < 1e-2
        assert "not in the kernel catalog" not in Nl.plan()


@pytest.mark.parametrize("kind", [None, "real", "complex"])
@pytest.mark.parametrize("shape", [(12, 10), (8, 6, 6)])
def test_toeplitz_sets_streamed_from_host_memory(kind, shape):
    """The function stays in host memory and a set at a time is brought
    into a slot (bartorch's psf_host, psf_slot, issue_coset and fetch_coset,
    src/csrc/substitute/nufft_finufft.c).  Here with ordinary copies into
    one slot, which is what bartorch does where there is no second stream;
    on a card the default, with two slots and the copies overlapping."""
    torch.manual_seed(0)
    n, nc = len(shape), 2
    B = None if kind is None else torch.randn(3, 6)
    if kind == "complex":
        B = torch.randn(3, 6, dtype=torch.complex64)
    lead = (nc,) if B is None else (nc, 3)
    traj = (torch.rand(6, 40, n) - 0.5) * torch.tensor(shape)
    A = mr.NUFFT(traj, (*lead, *shape), basis=B, toeplitz="sets")
    A._stream_sets = True
    G = mr.NUFFT(traj, (*lead, *shape), basis=B, toeplitz=False, tolerance=1e-6)
    C = mr.Coils(torch.randn(nc, *shape, dtype=torch.complex64), (*lead[1:], *shape))
    N, E = A.N, (A @ C).N
    assert type(N).__name__ == type(E).__name__ == "_SetWalk"
    assert N.H is N and E.host is N.host and E.state is N.state
    entries = () if B is None else (6,)  # upper triangle of 3 x 3
    assert tuple(N.host.shape) == (2**n, *entries, *shape)
    assert N.host.is_complex() == (kind == "complex")
    x = torch.randn(*lead, *shape, dtype=torch.complex64)
    xi = torch.randn(*lead[1:], *shape, dtype=torch.complex64)
    for _ in range(3):  # back and forth, and starting from a held set
        assert rel(N(x), G.H(G(x))) < 1e-4
        assert rel(E(xi), C.H(G.H(G(C(xi))))) < 1e-4
    slots = N.state["slots"]
    assert len(slots) == 1 and slots[0].shape == N.host.shape[1:]
    for _, term in E.terms:  # every set reads the slot, with the maps inside
        (K,) = (f for f in term.factors if type(f) in (mr.Diagonal, mr.Mix))
        assert K.weights.data_ptr() == slots[0].data_ptr()
        assert type(term.factors[0].H).__name__ == "Coils"
    plan = E.plan()
    assert "in host memory" in plan and "not in the kernel catalog" not in plan
    assert plan.count("[1 fused kernel]") == 2**n
    # In the algebra it is one operator: a sum around it leaves it whole.
    shifted = E + 0.1 * mr.Identity(E.ishape)
    b = torch.randn(*E.ishape, dtype=torch.complex64)
    resident = mr.NUFFT(traj, (*lead, *shape), basis=B, toeplitz="sets")
    same = (resident @ C).N + 0.1 * mr.Identity(E.ishape)
    assert rel(mr.cg(shifted, b, iters=10), mr.cg(same, b, iters=10)) < 1e-3
    xg = xi.clone().requires_grad_(True)
    (E(xg).abs() ** 2).sum().backward()
    assert rel(xg.grad, 2 * E(E(xi))) < 1e-4
    if kind != "complex":
        lean = mr.NUFFT(
            traj, (*lead, *shape), basis=B, toeplitz="sets", storage=torch.bfloat16
        )
        lean._stream_sets = True
        assert lean.N.host.dtype == torch.bfloat16
        assert rel(lean.N(x), G.H(G(x))) < 1e-2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(32, 24), (12, 16, 10), (9, 7)])
@pytest.mark.parametrize("series", [False, True])
def test_coil_maps_kept_as_kspace_kernels(device, shape, series):
    """bartorch's kernels=True (fetch_slab, src/csrc/ops/sense.c), after
    riesling: the bank is a few samples a coil, and a slab's maps are made
    from its kernels when the slab runs.  Against the same maps held whole."""
    torch.manual_seed(0)
    nc, n = 6, len(shape)
    k = torch.randn(nc, *(5,) * n, dtype=torch.complex64)
    maps = mr.kernels_to_maps(k, shape)
    assert rel(mr.coil_kernels(maps, 5), k) < 1e-6
    ishape = (3, *shape) if series else shape
    C = mr.Coils(maps.to(device), ishape)
    K = mr.CoilKernels(k, ishape)  # the kernels stay in host memory
    F = mr.FFT(C.oshape, axes=tuple(range(len(C.oshape) - n, len(C.oshape))))
    S = mr.Sampling((torch.rand(*shape) > 0.5).float().to(device), C.oshape)
    E, Ek = S @ F @ C, S @ F @ K
    x = torch.randn(*ishape, dtype=torch.complex64, device=device)
    y = E(x)
    for slab in (4, 1):
        with mr.memory(slab=slab):
            assert rel(Ek(x), y) < 1e-5
            assert rel(Ek.H(y), E.H(y)) < 1e-5
            assert rel(Ek.N(x), E.N(x)) < 1e-5
            assert f"of {slab} along the leading axis of 6" in Ek.N.plan(device)
    assert K._bank.made is None  # nothing the size of the bank was made
    assert sorted(size for size, _ in K._scratch) == [1, 2, 4]
    # Whole, with the kernels where the arithmetic runs, the maps are made
    # once and kept.  (Kernels in host memory always run as slabs.)
    Kd = mr.CoilKernels(k.to(device), ishape)
    with mr.memory(slab=nc):
        assert rel((S @ F @ Kd).N(x), E.N(x)) < 1e-5
    assert Kd._bank.made is not None
    # Non-Cartesian, the kernels serve the coils the transform is given.
    traj = ((torch.rand(200, n) - 0.5) * torch.tensor(shape)).to(device)
    A = mr.NUFFT(traj, (nc, *shape))
    if not series:
        K2 = mr.CoilKernels(k, shape)
        with mr.memory(slab=2):
            assert (
                rel((A @ K2).N(x), (A @ mr.Coils(maps.to(device), shape)).N(x)) < 1e-4
            )
        assert K2._bank.made is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "spatial, d", [((16, 12), 2), ((16, 12), 1), ((8, 10, 12), 3), ((8, 10, 12), 2)]
)  # noqa: E501
@pytest.mark.parametrize("basis", [None, "real", "complex"])
def test_samples_on_the_grid_have_a_cartesian_normal(device, spatial, d, basis):
    """Samples given as positions on the grid (a table of phase encodes, or
    gridded non-Cartesian samples as after iGROG): bartorch's
    _CartesianSampled.  Forward and adjoint agree, and the normal is one
    function on the image's own grid in one fused kernel, equal to the
    adjoint of the forward, with duplicates, weights and padding."""
    g = torch.Generator().manual_seed(3)
    frames, rank, shots = 5, 2, 40
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g).to(device)
    B = None
    if basis is not None:
        kind = torch.float32 if basis == "real" else torch.complex64
        B = torch.randn(rank, frames, dtype=kind, generator=g).to(device)
    lead = () if B is None else (frames,)
    pos = torch.stack(
        [torch.randint(0, n, (*lead, shots), generator=g) for n in spatial[:d]], -1
    )
    pos[..., :4, :] = pos[..., 4:8, :]  # places sampled twice
    pos[..., -3:, :] = -1  # padding
    w = torch.randn(*lead, shots, dtype=torch.complex64, generator=g).to(device)
    E = mr.Sense(maps, positions=pos, weights=w, basis=B)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(E.oshape, dtype=torch.complex64, generator=g).to(device)
    assert E.oshape == (3, *lead, shots, *spatial[d:])
    a, b = (
        torch.vdot(y.flatten(), E(x).flatten()),
        torch.vdot(E.H(y).flatten(), x.flatten()),
    )  # noqa: E501
    assert abs(a - b) <= 1e-5 * abs(a)
    assert (
        float(
            E(x)[..., -3:, :].abs().max()
            if d < len(spatial)
            else E(x)[..., -3:].abs().max()
        )
        == 0.0
    )  # noqa: E501
    want = E.H(E(x))
    assert (E.N(x) - want).norm() <= 1e-5 * want.norm()
    assert "1 fused kernel" in E.N.plan()
    assert "Sampled" not in E.N.plan()
    middle = E.N._factors()[len(E.N._factors()) // 2]
    if B is not None:
        assert middle.packed
        assert middle.weights.is_complex() == (basis == "complex")
    else:
        assert not middle.weights.is_complex()


def test_samples_on_the_grid_match_a_mask_and_a_nufft():
    """The same samples as a mask, as positions, and as a trajectory with
    whole coordinates give the same normal: one set on the image's grid
    instead of the NUFFT's eight on the doubled one."""
    g = torch.Generator().manual_seed(4)
    spatial = (16, 12)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    mask = (torch.rand(spatial, generator=g) < 0.3).to(torch.float32)
    pos = mask.nonzero()
    x = torch.randn(spatial, dtype=torch.complex64, generator=g)
    by_mask = mr.Sense(maps, mask=mask).N(x)
    by_positions = mr.Sense(maps, positions=pos).N(x)
    assert (by_positions - by_mask).norm() <= 1e-5 * by_mask.norm()
    traj = (pos - torch.tensor([n // 2 for n in spatial])).flip(-1).to(torch.float32)
    by_nufft = mr.Sense(maps, traj=traj, tolerance=1e-6).N(x)
    assert (by_positions - by_nufft).norm() <= 1e-3 * by_nufft.norm()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "spatial, on_grid, sets",
    [
        ((16, 12), (), 4),
        ((16, 12), (0,), 2),
        ((16, 12), (0, 1), 1),
        ((8, 10, 12), (0,), 4),  # a stack of stars or spirals
        ((9, 10, 13), (0,), 4),
        ((8, 10, 12), (0, 1, 2), 1),  # gridded samples, as after iGROG
        ((9, 11, 13), (0, 1, 2), 1),
    ],
)
@pytest.mark.parametrize("basis", [None, "real"])
def test_toeplitz_does_not_double_axes_whose_samples_lie_on_the_grid(
    device, spatial, on_grid, sets, basis
):
    """bartorch's Cartesian-aligned axes (composed-encodings.md): each
    coordinate tested on its own; an axis on the grid has one frequency set,
    so a stack has 4 instead of 8 and gridded samples a single one."""
    g = torch.Generator().manual_seed(5)
    ndim, frames = len(spatial), 5
    lead = () if basis is None else (frames,)
    comps = []
    for i in range(ndim):  # kx first; x is the last image axis
        axis = ndim - 1 - i
        n = spatial[axis]
        if axis in on_grid:
            k = torch.randint(0, n, (*lead, 300), generator=g).float() - n // 2
        else:
            k = (torch.rand(*lead, 300, generator=g) - 0.5) * n
        comps.append(k)
    traj = torch.stack(comps, -1).to(device)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g).to(device)
    B = None if basis is None else torch.randn(2, frames, generator=g).to(device)
    E = mr.Sense(maps, traj=traj, basis=B, tolerance=1e-6, toeplitz="sets")
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g).to(device)
    want = E.H(E(x))
    assert (E.N(x) - want).norm() <= 2e-4 * want.norm()
    N = E.N
    count = (
        len(N.makers) if hasattr(N, "makers") else max(1, len(getattr(N, "terms", [])))
    )  # noqa: E501
    assert count == sets
    plan = N.plan()
    if sets == 2**ndim:
        assert "normal:" not in plan
    elif sets == 1:
        assert "one frequency set on the image's own grid" in plan
        assert "Ramp" not in plan
    else:
        assert f"{sets} frequency sets instead of {2**ndim}" in plan


def test_dropped_operators_are_collected_before_memory_is_called_short(monkeypatch):
    """An operator in a reference cycle of the user's own outlives its last
    use until Python's collector runs.  The planner runs the collector before
    it concludes that an operator does not fit whole."""
    monkeypatch.setenv("MRLANG_LINES", "0")  # holds an image of every coil
    import gc
    import weakref

    from mrlang import _stream

    maps = torch.randn(4, 32, 32, dtype=torch.complex64)
    old = mr.Sense(maps.clone(), mask=torch.ones(32, 32))
    old.N(torch.randn(32, 32, dtype=torch.complex64))
    held = weakref.ref(old._factors()[-1].weights)
    cycle = [old]
    cycle.append(cycle)
    gc.collect()
    gc.disable()
    try:
        del old, cycle
        assert held() is not None  # the cycle this test is about
        seen = []

        def free(device):
            seen.append(held() is None)
            return 32 << 10  # too little for the operator below, whole

        monkeypatch.setattr(_stream, "free_memory", free)
        A = mr.Sense(maps, mask=torch.ones(32, 32))
        A.N.plan()
        assert held() is None
        assert seen[-1]  # free memory was read again after collecting
    finally:
        gc.enable()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["traj", "mask", "positions"])
@pytest.mark.parametrize(
    "which", [(0, None, 2), (None, None, 2), (0, 1, 2), (None, None, None)]
)  # noqa: E501
def test_sense_over_several_extra_axes(device, kind, which):
    """Cardiac, respiratory and contrast axes at once: a basis compresses
    its axis, None keeps it item by item (bartorch's encoding axes).  The
    result equals the frames written out, and the normal holds a function
    per item with the bases contracted together: no samples at run time."""
    g = torch.Generator().manual_seed(6)
    spatial, sizes = (12, 10), (4, 3, 5)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g).to(device)
    given = [torch.randn(2, n, generator=g).to(device) for n in sizes]
    bases = tuple(None if j is None else given[j] for j in which)
    if kind == "traj":
        sampling = ((torch.rand(*sizes, 6, 20, 2, generator=g) - 0.5) * 10).to(device)
        w = torch.rand(*sizes, 6, 20, generator=g).to(device)
        extra = {"tolerance": 1e-6}
    elif kind == "mask":
        sampling = (torch.rand(*sizes, *spatial, generator=g) < 0.4).float().to(device)
        w, extra = None, {}
    else:
        sampling = torch.stack(
            [torch.randint(0, n, (*sizes, 30), generator=g) for n in spatial], -1
        ).to(device)
        w, extra = torch.rand(*sizes, 30, generator=g).to(device), {}
    E = mr.Sense(maps, weights=w, basis=bases, **{kind: sampling}, **extra)
    full = mr.Sense(maps, weights=w, basis=(None,) * 3, **{kind: sampling}, **extra)
    want_shape = tuple(n if b is None else 2 for n, b in zip(sizes, bases, strict=True))
    assert E.ishape == (*want_shape, *spatial)
    assert E.oshape == full.oshape and E.oshape[:4] == (3, *sizes)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g).to(device)
    frames = x
    for j, B in enumerate(bases):
        if B is not None:
            frames = torch.tensordot(frames, B.to(x.dtype), dims=([j], [0])).movedim(
                -1, j
            )  # noqa: E501
    ref = full(frames)
    assert (E(x) - ref).norm() <= 1e-5 * ref.norm()
    want = E.H(E(x))
    assert (E.N(x) - want).norm() <= 1e-4 * want.norm()
    plan = E.N.plan()
    assert "NUFFT" not in plan and "Sampled" not in plan
    # One bank of maps, whatever the number of items.
    banks = {
        f.weights.data_ptr()
        for block in E._factors()
        for _, t in getattr(block, "terms", [])
        for f in t._factors()
        if type(f).__name__ == "Coils"
    }
    assert banks <= {maps.data_ptr()}


def test_items_take_turns_on_the_card_when_their_plans_do_not_fit(monkeypatch):
    """Frames with a trajectory each: when the cuFINUFFT plans would not fit
    together, the plan of the item last used is released before the next is
    made.  The rule is checked here with the card stood in for."""
    from mrlang import _nufft, _stream

    g = torch.Generator().manual_seed(7)
    maps = torch.randn(2, 12, 10, dtype=torch.complex64, generator=g)
    traj = (torch.rand(3, 40, 2, generator=g) - 0.5) * 10
    E = mr.Sense(maps, traj=traj, basis=(None,))
    block = next(f for f in E._factors() if hasattr(f, "terms"))
    items = [t._factors()[0] for _, t in block.terms]
    cuda = torch.device("cuda")
    for free, resident in ((1 << 40, True), (1 << 10, False)):
        monkeypatch.setattr(_stream, "free_memory", lambda device, free=free: free)
        text = _nufft.share_the_card(items, cuda)
        assert items[0]._group["resident"] is resident
        assert ("take turns" in text) is not resident
        released = []
        for t in items:
            monkeypatch.setattr(t._points, "kind", "cuda")
            monkeypatch.setattr(t._points, "take", lambda _: 0)
            monkeypatch.setattr(
                t._points,
                "release",
                lambda t=t, released=released: released.append(t),
                raising=False,
            )
        for t in (items[0], items[1], items[1].H, items[2]):
            t._take_turn()
        assert released == ([] if resident else [items[0], items[1]])
    assert _nufft.share_the_card(items, torch.device("cpu")) is None


def _a_stack(g, z, spokes, samples, plane_size):
    plane = (torch.rand(spokes, samples, 2, generator=g) - 0.5) * plane_size
    kz = (torch.arange(z) - z // 2).float()
    traj = torch.cat(
        [
            plane.expand(z, spokes, samples, 2),
            kz[:, None, None, None].expand(z, spokes, samples, 1),
        ],
        -1,
    )
    return traj.reshape(z * spokes, samples, 3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("z", [8, 7])
@pytest.mark.parametrize("weighted", [False, True])
def test_a_full_stack_is_2d_transforms_and_an_fft_along_z(device, z, weighted):
    """bartorch's stack (linop/_sense.py, _stack): blocks of shots at whole
    kz with the same in-plane samples.  The encoding equals the 3-D
    transform, and the normal is the 2-D function applied to every slice."""
    g = torch.Generator().manual_seed(8)
    spatial = (z, 12, 10)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g).to(device)
    traj = _a_stack(g, z, 5, 20, 10).to(device)
    w = None
    if weighted:
        w = torch.rand(5, 20, generator=g).repeat(z, 1).to(device)
    E = mr.Sense(maps, traj=traj, weights=w, tolerance=1e-6)
    R = mr.Sense(maps, traj=traj, weights=w, tolerance=1e-6, stack=False)
    x = torch.randn(spatial, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(E.oshape, dtype=torch.complex64, generator=g).to(device)
    assert E.oshape == R.oshape
    assert (E(x) - R(x)).norm() <= 1e-4 * R(x).norm()
    assert (E.H(y) - R.H(y)).norm() <= 1e-4 * R.H(y).norm()
    want = E.H(E(x))
    assert (E.N(x) - want).norm() <= 1e-4 * want.norm()
    plan = E.N.plan()
    assert "a stack" in plan and "NUFFT" not in plan
    assert "not in the kernel catalog" not in plan
    N = E.N
    if hasattr(N, "host"):  # sets kept in host memory for a card
        held = {tuple(N.host.shape[1:])}
    else:
        held = {
            tuple(f.weights.shape)
            for _, term in getattr(N, "terms", [(1, N)])
            for f in term._factors()
            if type(f).__name__ == "Diagonal"
        }
    # A function of the plane, not of the volume (doubled, on a card).
    assert held <= {(12, 10), (24, 20)} and held


def test_stacks_that_are_not_full_stay_3d():
    g = torch.Generator().manual_seed(9)
    maps = torch.randn(2, 8, 12, 10, dtype=torch.complex64, generator=g)
    traj = _a_stack(g, 8, 5, 20, 10)
    for change in ("missing", "plane", "weights"):
        t, w = traj.clone(), None
        if change == "missing":
            t = t[5:]  # one position along z is absent
        elif change == "plane":
            t[3, :, 0] += 0.3  # one block's spokes differ
        else:
            w = torch.ones(40, 20)
            w[7] = 0.5
        E = mr.Sense(maps, traj=t, weights=w)
        assert "a stack" not in E.N.plan()
        assert "no doubling along it" in E.N.plan()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "spatial, pattern, kept",
    [
        ((16, 12), (16, 1), 1),
        ((8, 10, 12), (8, 10, 1), 2),
        ((8, 10, 12), (8, 1, 1), 1),
        ((8, 10, 12), (8, 10, 12), 3),
        ((9, 10, 11), (9, 10, 1), 2),
    ],
)
def test_cartesian_normal_transforms_only_the_axes_the_pattern_varies_along(
    device, spatial, pattern, kept, monkeypatch
):
    """bartorch's _CartesianNative (varying, src/csrc/ops/grid.c): along the
    readout of a Cartesian scan the two transforms of A^H A cancel.  The
    rewrite is off by default until it measures faster; here it is on."""
    from mrlang import _linop

    monkeypatch.setattr(_linop, "SKIP_CONSTANT_AXES", True)
    monkeypatch.setenv("MRLANG_SHORT", "0")  # one of the patterns is regular
    g = torch.Generator().manual_seed(10)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g).to(device)
    mask = (torch.rand(pattern, generator=g) < 0.5).float().to(device)
    A = mr.Sense(maps, mask=mask)
    x = torch.randn(spatial, dtype=torch.complex64, generator=g).to(device)
    want = A.H(A(x))
    assert (A.N(x) - want).norm() <= 1e-5 * want.norm()
    plan = A.N.plan()
    assert "1 fused kernel" in plan
    transforms = [f for f in A.N._factors() if type(f).__name__ == "FFT"]
    assert [len(f.axes) for f in transforms] == [kept]
    assert ("the normal has no transform" in plan) == (0 < kept < len(spatial))


@pytest.mark.parametrize("device", DEVICES)
def test_phase_encode_tables_skip_the_readout_in_the_normal(device, monkeypatch):
    from mrlang import _linop

    monkeypatch.setattr(_linop, "SKIP_CONSTANT_AXES", True)
    g = torch.Generator().manual_seed(11)
    maps = torch.randn(3, 8, 10, 12, dtype=torch.complex64, generator=g).to(device)
    pos = torch.stack([torch.randint(0, n, (30,), generator=g) for n in (8, 10)], -1)
    E = mr.Sense(maps, positions=pos.to(device))
    x = torch.randn(8, 10, 12, dtype=torch.complex64, generator=g).to(device)
    want = E.H(E(x))
    assert (E.N(x) - want).norm() <= 1e-5 * want.norm()
    plan = E.N.plan()
    assert "1 fused kernel" in plan and "varies along 2 of" in plan


@pytest.mark.parametrize("axes", [(0, 1), (0, 1, 2)])
def test_weights_stored_as_pairs_keep_the_transforms_they_vary_along(axes, monkeypatch):
    """Two numbers of 16 bits for a complex one are not an axis of the image."""
    from mrlang import _linop

    monkeypatch.setattr(_linop, "SKIP_CONSTANT_AXES", True)
    g, shape = torch.Generator().manual_seed(12), (6, 5, 4)
    w = torch.randn(6, 5, 1, dtype=torch.complex64, generator=g)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    F = mr.FFT(shape, axes=axes)
    want = F.H(w * F(x))
    y = (F.H @ mr.Diagonal(w, shape, storage=torch.bfloat16) @ F)(x)
    assert (y - want).norm() <= 1e-2 * want.norm()  # what 16 bits leave


@pytest.mark.parametrize("how", ["sets", "grid", "lines"])
@pytest.mark.parametrize("every", ["frame", "sample"])
@pytest.mark.parametrize("weighted", [False, True])
def test_a_basis_of_one_row_is_a_weight(how, every, weighted):
    """On a card the normal of one coefficient is that of the transform without
    a basis, its samples weighted by the row: a number at each frequency."""
    g = torch.Generator().manual_seed(5)
    n, frames, samples = (12, 14, 16), 6, 500
    traj = (torch.rand(frames, samples, 3, generator=g) - 0.5) * torch.tensor(n[::-1])
    row = (1, frames) if every == "frame" else (1, frames, samples)
    B = torch.randn(row, dtype=torch.complex64, generator=g)
    w = torch.rand(frames, samples, generator=g) if weighted else None
    x = torch.randn(2, 1, *n, dtype=torch.complex64, generator=g)
    A = mr.NUFFT(traj, x.shape, basis=B, weights=w, toeplitz=how)
    one = A._of_one_coefficient()
    assert one.basis is None and one.ishape == A.ishape
    want, got = A.N(x), one.N(x)
    assert (got - want).norm() <= 1e-3 * want.norm()
    assert not any(type(f).__name__ == "Mix" for f in one.N._factors())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(12, 10, 14), (16, 18)])
def test_zero_filled_convolution_agrees_with_the_sets(shape, device):
    """toeplitz="lines": the normal as one convolution on the zero-filled
    grid (the octet kernels' schedule as a product the compiler sees)."""
    g = torch.Generator().manual_seed(3)
    traj = (torch.rand(3000, len(shape), generator=g) - 0.5).to(device)
    traj = traj * torch.tensor(shape, device=device)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g).to(device)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    want = mr.Sense(maps, traj=traj, toeplitz="sets").N(x)
    E = mr.Sense(maps, traj=traj, toeplitz="lines")
    got = E.N(x)
    assert (got - want).norm() / want.norm() < 2e-5
    assert "1 fused kernel" in E.N.plan(device)
    bare = mr.NUFFT(traj, shape, toeplitz="lines").N(x)
    sets = mr.NUFFT(traj, shape, toeplitz="sets").N(x)
    assert (bare - sets).norm() < 2e-5 * bare.norm()
    # With a subspace basis, real and complex.
    frames = 5
    traj = (torch.rand(frames, 400, len(shape), generator=g) - 0.5).to(device)
    traj = traj * torch.tensor(shape, device=device)
    v = torch.randn(3, *shape, dtype=torch.complex64, generator=g).to(device)
    for dtype in (torch.float32, torch.complex64):
        B = torch.randn(3, frames, dtype=dtype, generator=g).to(device)
        want = mr.Sense(maps, traj=traj, basis=B, toeplitz="sets").N(v)
        E = mr.Sense(maps, traj=traj, basis=B, toeplitz="lines")
        assert (E.N(v) - want).norm() / want.norm() < 2e-5
        assert "1 fused kernel" in E.N.plan(device)


def _loadable() -> list[str]:
    """What a library a test compiles needs for ctypes to load it: on Windows
    MinGW's runtime DLLs are not on its path, so they go inside."""
    import sys

    return ["-static"] if sys.platform == "win32" else []


#: The same load, middle and store in the passes of our own transform, and as
#: callbacks of a library's (runtime/cuda/lines/callbacks.cuh), a few images at
#: a time.
AROUND = pytest.mark.parametrize(
    "define",
    [
        (),
        ("MRLANG_LINES_LIBRARY", "MRLANG_LINES_CALLBACKS", "MRLANG_LINES_BATCH=2400"),
    ],
    ids=["passes", "callbacks"],
)


def _line_unit(op, tmp_path):
    """What mri-emit-lines writes for ``op``, a file with the kernel ``k``, and its
    weights.  None where there is no compiler."""
    import pathlib
    import subprocess

    from mrlang._apply import form

    root = pathlib.Path(__file__).resolve().parents[2]
    opt = root / "build" / "compiler" / "mrlang-opt"
    if not opt.exists():
        return None
    # Lengths that are not even too: the kernels here say what they do not take.
    how = {"device": torch.device("cuda"), "dtype": torch.complex64}
    text, weights = form(op, even=True, **how)
    (tmp_path / "k.mlir").write_text(text.replace("@mrlang_kernel(", "@k("))
    unit = tmp_path / "k.cu"
    pipeline = f"builtin.module(func.func(mri-emit-lines{{output={unit}}}))"
    run = [str(opt), str(tmp_path / "k.mlir"), f"--pass-pipeline={pipeline}"]
    subprocess.run([*run, "-o", "/dev/null"], check=True)
    assert unit.exists(), "the pass did not take this product"
    return unit, weights


def _host_line_kernel(op, tmp_path, define=(), more=()):
    """The kernel mri-emit-lines writes for ``op``, compiled for the CPU:
    the line templates (runtime/cuda/lines) run every block of a pass as one
    thread there.  ``more``: objects linked in.  None where there is no compiler."""
    import ctypes
    import pathlib
    import shutil
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[2]
    cxx = shutil.which("c++") or shutil.which("g++")
    made = None if cxx is None else _line_unit(op, tmp_path)
    if made is None:
        return None
    unit, weights = made
    # The same sources nvcc compiles for a card, as plain C++.
    lines = root / "runtime" / "cuda" / "lines"
    lib = tmp_path / "k.so"
    flags = ["-O1", "-std=c++17", "-shared", "-fPIC", f"-I{lines}", "-x", "c++"]
    flags += [f"-D{name}" for name in define]
    flags += _loadable()
    given = [str(lines / "support.cu"), "-x", "none", *map(str, more)]
    subprocess.run(
        [cxx, *flags, str(unit), *given, "-o", str(lib)],
        check=True,
    )
    if "MRLANG_LINES_LIBRARY" in define:  # which calls the runtime library
        from mrlang import _runtime

        _runtime.cpu_lines()
    lib = ctypes.CDLL(str(lib))
    lib.k.library = lib
    return lib.k, weights


@pytest.mark.parametrize("lines", [1, 3, 4, 16])
def test_line_transform_against_numpy(lines, tmp_path):
    """The kernels' own transform at the lengths a card runs, also where a
    line is filled or wanted only in part (zero-filled, cropped)."""
    import ctypes
    import pathlib
    import shutil
    import subprocess

    import numpy as np

    root = pathlib.Path(__file__).resolve().parents[2]
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("needs c++")
    source = root / "runtime" / "cuda" / "lines"
    lib = tmp_path / "t.so"
    flags = ["-O1", "-std=c++17", "-shared", "-fPIC", f"-I{source}", "-x", "c++"]
    flags += _loadable()
    driver = pathlib.Path(__file__).with_name("line_transform_driver.cpp")
    subprocess.run(
        [cxx, *flags, str(driver), str(source / "support.cu"), "-o", str(lib)],
        check=True,
    )
    lib = ctypes.CDLL(str(lib))
    rng = np.random.default_rng(3)
    lengths = [4, 8, 16, 32, 64, 128, 256, 512, 12, 24, 48, 96, 192, 384, 768]
    lengths += [20, 40, 80, 160, 36, 72, 60, 100, 200, 400]
    # Matrices that are not cubes: one factor of two, odd parts of two stages.
    lengths += [
        2,
        6,
        50,
        62,
        124,
        180,
        216,
        230,
        234,
        270,
        348,
        450,
        784,
        800,
        1024,
        1152,
        1536,
    ]
    # 3D-EPI and multiband slices as pulserver's zoo scans them, and the
    # zero-filled ones.
    lengths += [
        90,
        108,
        126,
        136,
        144,
        156,
        210,
        240,
        250,
        252,
        288,
        294,
        300,
        310,
        320,
        336,
        360,
        420,
        432,
        496,
        576,
        640,
        896,
    ]
    for P in lengths:
        order = np.empty(P, np.uint32)
        assert lib.mrlang_test_order(P, order.ctypes) == 0
        assert sorted(order) == list(range(P))
        for part in sorted({P, P // 2 + 1, P // 2, P // 4 + 1, 1}):
            x = rng.standard_normal((lines, P)) + 1j * rng.standard_normal((lines, P))
            x = x.astype(np.complex64)
            x[:, part:] = 0
            y = x.copy()
            assert lib.mrlang_test_transform(P, lines, part, 1, y.ctypes) == 0
            want = np.fft.fft(x.astype(np.complex128), axis=1)[:, order]
            assert np.abs(y - want).max() < 2e-4 * np.abs(want).max(), (P, part)
            z = np.ascontiguousarray(want, dtype=np.complex64)
            assert lib.mrlang_test_transform(P, lines, part, 0, z.ctypes) == 0
            back = P * x.astype(np.complex128)
            err = np.abs(z[:, :part] - back[:, :part]).max()
            assert err < 2e-4 * np.abs(back).max(), (P, part)


#: Lengths the line transform takes, 2^k and 3 2^k, of both kinds.
_LONG = {(8, 10, 12): (16, 24, 32), (10, 12): (24, 32)}


def test_a_signal_model_stays_outside_the_kernel_while_its_images_fit(monkeypatch):
    """On a card: the rule alone, with the free memory stood in for."""
    from mrlang import _apply, _stream
    from mrlang._linop import Pad

    g = torch.Generator().manual_seed(5)
    cube, big = (8, 8, 8), (16, 16, 16)
    Z = Pad((2, 4, *cube), (2, 4, *big), corner=True)
    F = mr.FFT(Z.oshape, axes=(2, 3, 4), centred=False)
    K = mr.Mix(torch.rand(10, *big, generator=g), Z.oshape, axis=1, packed=True)
    C = mr.Coils(torch.rand(2, *cube, generator=g) + 0j, (4, *cube))
    J = mr.Mix(torch.rand(4, 3, *cube, generator=g), (3, *cube), axis=0)
    R = mr.RealPart((3, *cube), 2)
    N = C.H @ Z.H @ F.H @ K @ F @ Z @ C
    images = 2 * 8 * 4 * 8**3
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    for op, lead in ((J.H @ N @ J, 1), (R.H @ J.H @ N @ J @ R, 2)):
        factors = op._factors()
        monkeypatch.setattr(_stream, "available", lambda device: 8 * images)
        parts = _apply._model_apart(factors, cuda)
        assert [len(p._factors()) for p in parts] == [lead, 7, lead]
        assert parts[0].ishape == op.ishape and parts[2].oshape == op.oshape
        assert _apply._model_apart(factors, cpu) is None
        assert _apply._model_apart(N._factors(), cuda) is None
        monkeypatch.setattr(_stream, "available", lambda device: 8 * images - 1)
        assert _apply._model_apart(factors, cuda) is None


@pytest.mark.parametrize("passes", [False, True])
def test_a_fits_product_is_tried_with_its_signal_model_outside(monkeypatch, passes):
    """On a card, without zero-filling (A40, T1, 40 images of 256^2, 8 coils: 4.4 ms in
    one kernel, 0.75 apart): both ways run and give the same, and the score puts the
    parts first where the encoding alone goes through the passes."""
    from mrlang import _apply, _choices, _composed, _stream

    monkeypatch.setattr(_stream, "available", lambda device: 1 << 34)
    a40 = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    monkeypatch.setattr(_choices, "machine", lambda device: a40)
    g = torch.Generator().manual_seed(5)
    maps = torch.randn(8, 64, 48, dtype=torch.complex64, generator=g)
    mask = (torch.rand(10, 64, 1, generator=g) < 0.5).float()
    N = mr.Sense(maps, mask=mask, image_shape=(10, 64, 48)).N
    M = mr.LookLocker(torch.linspace(0.05, 2, 10), (64, 48))
    x = torch.rand(3, 64, 48, generator=g) + 0.5 + 0j
    half = M._approximate(x, None)[1]
    op = half.H @ N @ half
    parts = _apply._model_apart(op._factors(), torch.device("cuda"))
    assert parts[1].ishape == parts[1].oshape == (10, 64, 48)
    y = x
    for part in parts:
        y = part(y)
    assert (y - op(x)).norm() < 1e-5 * y.norm()

    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    whole = _apply._step(op, cpu, torch.complex64)
    fast = object.__new__(_composed.Composed)
    fast.__dict__["seconds"] = lambda card: 1e-6
    step = _apply.Step(fast if passes else parts[1], None, [])
    began = {}

    def pick(what, case, costs, runs, device):
        began.update(costs)
        monkeypatch.undo()
        monkeypatch.setattr(_choices, "example", lambda *of: x)
        monkeypatch.setattr(_apply, "_launch", lambda *of: launch)
        ways = runs()
        assert ways.keys() == costs.keys()
        for way in ways.values():
            way()
        return min(costs, key=costs.get)

    held: list = []
    launch = _apply._launch(_apply.Plan([whole], True), cpu, torch.complex64, held)
    monkeypatch.setattr(_choices, "pick", pick)
    monkeypatch.setattr(_choices, "_give_back", lambda device: 0)
    monkeypatch.setattr(_apply, "_plan", lambda *of: _apply.Plan([step], True))
    assert _apply._apart_pays(op, whole, parts, cuda) or not passes
    assert (began["apart"] < 0.5 * began["whole"]) == passes


@pytest.mark.parametrize("shape", [(8, 10, 12), (10, 12)])
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_generated_line_kernels_on_the_host(shape, coils, storage, tmp_path):
    """What the compiler writes for a card, run on the CPU: the passes'
    geometry and the generated load, middle and store, against the product
    applied the plain way."""
    from mrlang._linop import Pad

    g = torch.Generator().manual_seed(5)
    big = _LONG[shape]
    lead = (coils,) if coils else ()
    Z = Pad((*lead, *shape), (*lead, *big), corner=True)
    axes = tuple(range(len(lead), len(lead) + len(shape)))
    F = mr.FFT((*lead, *big), axes=axes, centred=False)
    K = mr.Diagonal(torch.rand(big, generator=g), (*lead, *big), storage=storage)
    op = Z.H @ F.H @ K @ F @ Z
    if coils:
        maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, shape)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, shape, g, ends=True)


def _plainly(op, x):
    """``op`` as the shipped kernels have it."""
    try:
        return op(x)
    except mr.MissingKernel:
        pytest.skip("the shipped kernels are older than this form (MRLANG_JIT=1)")


def _against_the_plain_way(op, made, shape, g, ends=False, blocks=500):
    import ctypes

    from mrlang._apply import _memref
    from mrlang._linop import resolved

    fn, weights = made
    x = shape  # or the image itself
    if not isinstance(x, torch.Tensor):
        x = torch.randn(shape, dtype=torch.complex64, generator=g)
    y = torch.empty(x.shape, dtype=torch.complex64)
    args = []
    for w in map(resolved, weights):
        args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
    assert fn(*_memref(x), *args, *_memref(y)) == 0
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5
    if not ends:
        return
    # What conjugate gradients asks of it besides: q = A p + lam p, <p, q>.
    from mrlang._native import Ends

    lam, count = 0.7, 5
    parts = torch.zeros(count, dtype=torch.float64)
    asked = Ends(x.data_ptr(), parts.data_ptr(), lam, x.numel(), count, 0)
    ask = fn.library.mrlang_lines_ends
    ask.argtypes, ask.restype = [ctypes.c_void_p], None
    ask(ctypes.byref(asked))
    assert fn(*_memref(x), *args, *_memref(y)) == 0 and asked.done
    want = want + lam * x
    assert (y - want).norm() / want.norm() < 1e-5
    dot = torch.vdot(x.flatten(), want.flatten()).real.double()
    assert abs(parts.sum() - dot) < 1e-5 * abs(dot)
    assert x.numel() < blocks or (parts != 0).sum() > 1  # more than one block
    # Once: the next call is the plain product.
    parts.zero_()
    assert fn(*_memref(x), *args, *_memref(y)) == 0 and not parts.any()
    assert (y - (want - lam * x)).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("complex_basis", [False, True])
@pytest.mark.parametrize("rank", [0, 1, 3, 4])
def test_real_functions_are_made_two_at_a_time(rank, complex_basis):
    from mrlang._nufft import _entries

    g = torch.Generator().manual_seed(4)
    kind = torch.complex64 if complex_basis else torch.float32
    B = torch.randn(rank, 5, dtype=kind, generator=g) if rank else None
    energy = torch.rand(5 * 7, generator=g)
    count = max(rank, 1)
    found, made = {}, 0
    for w, entries in _entries(B, energy):
        assert w.dtype == torch.complex64
        made += 1
        found.update({place: read(w) for place, read in entries})
    every = [(a, b) for b in range(count) for a in range(b + 1)]
    assert sorted(found) == list(range(len(every)))
    for e, (a, b) in enumerate(every):
        want = energy.reshape(5, 7)
        if rank:
            want = want * (B[a].conj() * B[b])[:, None]
        assert rel(found[e].reshape(5, 7) + 0j, want + 0j) < 1e-6
    apart = len(every) - count if complex_basis else 0  # complex, one at a time
    assert made == apart + (len(every) - apart + 1) // 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("spatial", [(16, 20), (8, 10, 12)])
def test_gradients_of_maps_and_weights_keep_the_merged_step(
    device, spatial, rank, lean, monkeypatch
):
    """The derivatives of the transform with coil maps and weights, against
    PyTorch's own through the same product written out; ``lean``: where memory is
    too short to keep what the first pass has made."""
    from mrlang import _nufft, _stream

    if lean:
        monkeypatch.setattr(_stream, "available", lambda _: 0)
    monkeypatch.setattr(_nufft.NUFFT, "_plain", None)  # nothing goes by coil images
    g = torch.Generator().manual_seed(8)
    frames, coils, count = 4, 3, 50
    lead = (rank,) if rank else ()

    def some(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)

    traj = (torch.rand(frames, count, len(spatial), generator=g) - 0.5).to(device) * 8
    basis = torch.randn(rank, frames, generator=g).to(device) if rank else None
    given = some(*lead, *spatial), some(coils, *spatial), some(frames, count).real
    data = some(coils, frames, count)
    # Written out: every sample's exponentials, one matrix.
    axes = [torch.arange(n, device=device) - n // 2 for n in spatial]
    at = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(spatial))
    turns = traj.flip(-1) / torch.tensor(spatial, device=device) @ at.T.float()
    F = torch.polar(torch.ones_like(turns), -2 * math.pi * turns)
    F /= math.sqrt(math.prod(spatial))

    def forward(x, maps, w):
        images = (maps[:, None] * x.reshape(-1, *spatial)).flatten(2)
        if basis is None:
            return w * torch.einsum("tkr,car->ctk", F, images)
        return w * torch.einsum("tkr,car,at->ctk", F, images, basis + 0j)

    def adjoint(y, maps, w):
        rows = torch.ones(1, frames, device=device) if basis is None else basis
        images = torch.einsum("tkr,ctk,at->car", F.conj(), w * y, rows + 0j)
        images = images.reshape(coils, -1, *spatial)
        return (maps.conj()[:, None] * images).sum(0).reshape(*lead, *spatial)

    want = {
        "forward": forward,
        "adjoint": adjoint,
        "normal": lambda x, maps, w: adjoint(forward(x, maps, w), maps, w),
    }
    for name, f in want.items():
        for asked in ((1, 1, 1), (0, 1, 0), (0, 0, 1)):
            first = data if name == "adjoint" else given[0]
            found = []
            for way in (f, None):
                v = [
                    t.clone().requires_grad_(bool(a))
                    for t, a in zip((first, *given[1:]), asked, strict=True)
                ]
                if way is None:
                    A = mr.Sense(v[1], traj=traj, weights=v[2], basis=basis)
                    out = {"forward": A, "adjoint": A.H}.get(name) or A.N
                    out = out(v[0])
                else:
                    out = way(*v)
                g.manual_seed(9)
                back = torch.autograd.grad(
                    out, [t for t in v if t.requires_grad], some(*out.shape)
                )
                found.append([out.detach(), *back])
            # The transform's own error, by coil images too: 2.2e-3 in 2-D, 3e-4 in
            # 3-D on a processor.  A card's kernel is one point narrower than
            # FINUFFT's in 3-D: A.N is 3.1e-3 off, and as much with the card's code
            # run on a processor (test_nufft_on_host.py) for any other samples.
            limit = 4e-3 if len(spatial) == 3 and device == "cuda" else 3e-3
            for a, b in zip(*found, strict=True):
                assert a.dtype == b.dtype and rel(b, a) < limit, (name, asked)


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("way", ["forward", "adjoint", "normal"])
def test_gradients_of_maps_and_weights_are_differentiable(way, rank):
    """Second derivatives, against the same coil by coil: of one coil's images,
    which the maps are multiplied into before the transform."""
    g = torch.Generator().manual_seed(11)
    n, frames = 10, 3
    lead = (rank,) if rank else ()
    traj = (torch.rand(frames, 40, 2, generator=g) - 0.5) * n
    basis = torch.randn(rank, frames, generator=g) if rank else None

    def some(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    maps, w = some(2, n, n), torch.rand(frames, 40, generator=g)
    x = some(2, frames, 40) if way == "adjoint" else some(*lead, n, n)
    one = mr.NUFFT(traj, (*lead, n, n), basis=basis)

    def by_coil(x, maps, w):
        if way == "adjoint":
            return sum(m.conj() * one.H(w * y) for m, y in zip(maps, x, strict=True))
        y = torch.stack([w * one(m * x) for m in maps])
        if way == "forward":
            return y
        return sum(m.conj() * one.H(w * a) for m, a in zip(maps, y, strict=True))

    def merged(x, maps, w):
        A = mr.Sense(maps, traj=traj, weights=w, basis=basis)
        return {"forward": A, "adjoint": A.H, "normal": A.N}[way](x)

    found = []
    for f in (by_coil, merged):
        v = [t.clone().requires_grad_() for t in (x, maps, w)]
        y = f(*v).abs().square().sum()
        first = torch.autograd.grad(y, v, create_graph=True)
        total = sum(t.abs().square().sum() for t in first)
        found.append(torch.autograd.grad(total, v))
    for a, b in zip(*found, strict=True):
        assert rel(b, a) < 1e-2


def test_gradients_of_a_trajectory_are_differentiable():
    """Second derivatives, against the exponentials written out."""
    g = torch.Generator().manual_seed(12)
    n = 10
    traj = (torch.rand(40, 2, generator=g) - 0.5) * n
    x = torch.randn(n, n, dtype=torch.complex64, generator=g)
    r = torch.stack(torch.meshgrid(*[torch.arange(n) - n // 2] * 2, indexing="ij"), -1)

    def written_out(x, traj):
        turns = traj.flip(-1) / n @ r.reshape(-1, 2).T.float()
        return torch.exp(-2j * math.pi * turns) @ x.reshape(-1) / n

    found = []
    for f in (written_out, lambda x, traj: mr.NUFFT(traj, (n, n))(x)):
        v = [t.clone().requires_grad_() for t in (x, traj)]
        first = torch.autograd.grad(f(*v).abs().square().sum(), v, create_graph=True)
        total = sum(t.abs().square().sum() for t in first)
        found.append(torch.autograd.grad(total, v))
    for a, b in zip(*found, strict=True):
        assert rel(b, a) < 5e-3


@pytest.mark.parametrize("of", ["maps", "weights"])
def test_frames_of_their_own_pass_gradients_through_the_normal(of):
    """The normal of all the frames is one operator, which knows what it was made
    from."""
    g = torch.Generator().manual_seed(10)
    n, frames = 16, 3
    traj = (torch.rand(frames, 60, 2, generator=g) - 0.5) * n
    maps = torch.randn(2, n, n, dtype=torch.complex64, generator=g)
    weights = torch.rand(frames, 60, generator=g)
    x = torch.randn(frames, n, n, dtype=torch.complex64, generator=g)
    (maps if of == "maps" else weights).requires_grad_()
    A = mr.Sense(maps, traj=traj, weights=weights, basis=(None,))
    found = []
    for y in (A.N(x), A.H(A(x))):
        given = maps if of == "maps" else weights
        found += torch.autograd.grad((y.conj() * x.flip(0)).sum().real, given)
    assert rel(*found) < 1e-3


@pytest.mark.parametrize("rank", [0, 3])
def test_a_processor_convolves_at_once_within_half_of_the_budget(rank):
    """Frequency sets one after another hold as much on a processor and take four
    times as long; beyond half of the budget the samples are gridded."""
    from mrlang import _runtime

    if _runtime.cpu_lines() is None:
        pytest.skip("the library is not there")
    g = torch.Generator().manual_seed(8)
    n, frames = 64, 8
    maps = torch.randn(2, n, n, n, dtype=torch.complex64, generator=g)
    basis = torch.randn(rank, frames, generator=g) if rank else None
    x = torch.randn(*((rank,) if rank else ()), n, n, n, dtype=torch.complex64)
    traj = (torch.rand(frames, n**3 // 2, 3, generator=g) - 0.5) * n
    entries = rank * (rank + 1) // 2 or 1
    stored = entries * 8 * n**3 * (2 if rank else 4)  # bfloat16 across coefficients

    def normal(budget, **how):
        with mr.memory(budget=budget):
            return mr.Sense(maps, traj=traj, basis=basis, **how).N

    def held(N):
        kept = [getattr(f, "weights", None) for f in N._factors()]
        return [k.numel() * k.element_size() for k in kept if k is not None]

    N = normal(4 * stored)
    assert stored in held(N)
    assert stored in held(normal(stored, toeplitz=True))
    if rank:  # an accuracy that bfloat16 does not have
        assert 2 * stored in held(normal(None, toeplitz=True, psf_tolerance=1e-4))
    tight = normal(stored)
    assert any(isinstance(f, mr.NUFFT) for f in tight._factors())
    assert rel(N(x), tight(x)) < 3e-3


@pytest.mark.parametrize("rank", [0, 3])
def test_a_volume_with_few_samples_is_gridded(rank):
    """By the predicted time, unless asked; and about as exact."""
    g = torch.Generator().manual_seed(6)
    n, coils, frames = 32, 2, 8
    maps = torch.randn(coils, n, n, n, dtype=torch.complex64, generator=g)
    basis = torch.randn(rank, frames, generator=g) if rank else None
    x = torch.randn(*((rank,) if rank else ()), n, n, n, dtype=torch.complex64)

    def normal(samples, **how):
        g.manual_seed(7)
        traj = (torch.rand(frames, samples // frames, 3, generator=g) - 0.5) * n
        return mr.Sense(maps, traj=traj, basis=basis, **how).N

    def gridded(N):
        return any(isinstance(f, mr.NUFFT) for f in N._factors())

    few, many = n**3 // 50, 8 * n**3
    assert gridded(normal(few)) and not gridded(normal(many))
    assert gridded(normal(many, toeplitz=False))
    assert not gridded(normal(few, toeplitz=True))
    exact = normal(few, toeplitz=False, tolerance=1e-6, upsampling=2.0)(x)
    # At the default tolerance a convolution comes to 6e-4 (its function is made
    # tighter in these tests).
    assert rel(normal(few)(x), exact) < 1.2e-3


@pytest.mark.parametrize("shape", [(8, 12, 20), (12, 16), (36, 40), (24,)])
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("centred", [True, False])
def test_generated_line_kernels_for_a_transform_alone(shape, coils, centred, tmp_path):
    """Forward and adjoint on their own (sampling, transform, coil maps):
    a pass along each axis, the maps in the first pass's load and the mask in
    the last one's store, against the plain way."""
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(11)
    lead = (coils,) if coils else ()
    axes = tuple(range(len(lead), len(lead) + len(shape)))
    F = mr.FFT((*lead, *shape), axes=axes, centred=centred)
    mask = (torch.rand(shape, generator=g) < 0.6).float()
    op = mr.Sampling(mask, (*lead, *shape)) @ F
    if coils:
        maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
        op = op @ mr.Coils(maps, shape)
    for which in (op, op.H):
        work = tmp_path / ("adjoint" if which is not op else "forward")
        work.mkdir()
        made = _host_line_kernel(which, work)
        if made is None:
            pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
        fn, weights = made
        x = torch.randn(which.ishape, dtype=torch.complex64, generator=g)
        y = torch.empty(which.oshape, dtype=torch.complex64)
        args = []
        for w in map(resolved, weights):
            args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
        assert fn(*_memref(x), *args, *_memref(y)) == 0
        want = which(x)
        assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("shape", [(8, 10, 12), (10, 12)])
@pytest.mark.parametrize("coils", [0, 2])
@pytest.mark.parametrize("basis", ["real", "bfloat16", "complex"])
def test_generated_line_kernels_with_a_basis_on_the_host(shape, coils, basis, tmp_path):
    """The same with a matrix across coefficients in the innermost pass: the
    subspace normal, for a number of coefficients read at run time."""
    from mrlang._linop import Pad

    g = torch.Generator().manual_seed(6)
    count = 3
    big = _LONG[shape]
    lead = (coils,) if coils else ()
    full = (*lead, count, *big)
    Z = Pad((*lead, count, *shape), full, corner=True)
    axes = tuple(range(len(full) - len(shape), len(full)))
    F = mr.FFT(full, axes=axes, centred=False)
    entries = count * (count + 1) // 2
    if basis == "complex":
        T = torch.randn(entries, *big, dtype=torch.complex64, generator=g)
        for j in range(count):  # a Hermitian matrix has a real diagonal
            T[j + j * (j + 1) // 2].imag = 0
        K = mr.Mix(T, full, axis=len(lead), packed=True)
    else:
        T = torch.randn(entries, *big, generator=g)
        kept = torch.bfloat16 if basis == "bfloat16" else None
        K = mr.Mix(T, full, axis=len(lead), packed=True, storage=kept)
    op = Z.H @ F.H @ K @ F @ Z
    image = (count, *shape)
    if coils:
        maps = torch.randn(coils, 1, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g, ends=True)


@pytest.mark.parametrize("shape", [(8, 10, 12), (10, 12)])
@pytest.mark.parametrize("coils", [0, 2])
@pytest.mark.parametrize("jacobian", ["complex", "real", "bfloat16", "scaled"])
@pytest.mark.parametrize("middle", ["basis", "mask", "own"])
@pytest.mark.parametrize("params, reals", [(3, 2), (7, 0)])
def test_generated_line_kernels_load_through_a_jacobian_on_the_host(
    shape, coils, jacobian, middle, params, reals, tmp_path
):
    """A signal model's derivative before the encoding and its adjoint after
    it: a matrix per voxel in the first pass's load and the last one's store,
    so that the images between are in no volume."""
    from mrlang._linop import Pad

    g = torch.Generator().manual_seed(8)
    count, big = 4, _LONG[shape]
    lead = (coils,) if coils else ()
    full = (*lead, count, *big)
    Z = Pad((*lead, count, *shape), full, corner=True)
    axes = tuple(range(len(full) - len(shape), len(full)))
    F = mr.FFT(full, axes=axes, centred=False)
    if middle == "basis":
        T = torch.randn(count * (count + 1) // 2, *big, generator=g)
        K = mr.Mix(T, full, axis=len(lead), packed=True)
    else:
        # One function for every image, or an encoding of its own for each.
        own = (count,) if middle == "own" else ()
        K = mr.Diagonal(torch.rand(*own, *big, generator=g), full)
    op = Z.H @ F.H @ K @ F @ Z
    if coils:
        maps = torch.randn(coils, 1, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, (count, *shape))
        op = C.H @ op @ C
    dtype = torch.complex64 if jacobian == "complex" else torch.float32
    W = torch.randn(count, params, *shape, dtype=dtype, generator=g)
    kept = torch.bfloat16 if jacobian in ("bfloat16", "scaled") else None
    scale = torch.ones(shape, dtype=torch.complex64)
    if jacobian == "scaled":
        scale = torch.randn(shape, dtype=torch.complex64, generator=g)
    J = mr.Mix(W, (params, *shape), axis=0, storage=kept)
    if reals:
        more = (scale,) if jacobian == "scaled" else ()
        J = J @ mr.RealPart((params, *shape), reals, *more)
    made = _host_line_kernel(J.H @ op @ J, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")

    # The plain way, in PyTorch: no form of its own is needed for it.
    def real(v):
        v = v.clone()
        v[:reals] = v[:reals].real.to(v.dtype)
        return v

    W = W.to(kept or dtype).to(torch.complex64)
    W[:, :reals] *= scale
    x = torch.randn(params, *shape, dtype=torch.complex64, generator=g)
    images = torch.einsum("bk...,k...->b...", W, real(x))
    crop = (..., *(slice(n) for n in shape))
    dims = tuple(range(-len(shape), 0))
    y = torch.fft.fftn(images * maps if coils else images, big, dims)
    if middle == "basis":
        i, j = torch.triu_indices(count, count)
        M = torch.zeros(count, count, *big)
        M[i, j] = M[j, i] = T[i + j * (j + 1) // 2]
        at = "xyz"[: len(shape)]
        y = torch.einsum(f"bk{at},...k{at}->...b{at}", M.to(y.dtype), y)
    else:
        y = y * K.weights
    y = torch.fft.ifftn(y, dim=dims)[crop]
    y = (maps.conj() * y).sum(0) if coils else y
    want = real(torch.einsum("bk...,b...->k...", W.conj(), y))
    _against_the_plain_way(lambda _: want, made, x, g)
    if coils and len(shape) == 2:
        # The CPU library's own way: the model once an image for all coils.
        library = tmp_path / "library"
        library.mkdir()
        made = _host_line_kernel(J.H @ op @ J, library, ("MRLANG_LINES_LIBRARY",))
        _against_the_plain_way(lambda _: want, made, x, g)


@pytest.mark.parametrize("real", [False, True])
def test_joint_by_what_it_is_made_of(real):
    """First and second derivatives by the Jacobian, the images and the maps,
    of the operator, its adjoint and its normal operator."""
    g = torch.Generator().manual_seed(3)

    def random(*shape, dtype=torch.complex64):
        return torch.randn(shape, dtype=dtype, generator=g)

    W = random(5, 2, 6, 4, dtype=torch.float32 if real else torch.complex64)
    given = [W, random(5, 6, 4), random(3, 6, 4)]
    x, y = random(5, 6, 4), random(3, 5, 6, 4)

    def plain(W, m, s, x):
        series = torch.einsum("tpyx,pyx->tyx", W.to(x.dtype), x[:2])
        return s[:, None] * series + m * x[2:, None]

    def back(W, m, s, y):
        return torch.cat(
            [
                torch.einsum("tpyx,cyx,ctyx->pyx", W.to(y.dtype).conj(), s.conj(), y),
                torch.einsum("tyx,ctyx->cyx", m.conj(), y),
            ]
        )

    def normal(W, m, s, x):
        return back(W, m, s, plain(W, m, s, x))

    pairs = [
        (mr.Joint, plain, x),
        (lambda *a: mr.Joint(*a).H, back, y),
        (lambda *a: mr.Joint(*a).N, normal, x),
    ]
    for made, written, v in pairs:
        found = []
        for f in (made, written):
            leaves = [t.clone().requires_grad_() for t in given]
            out = f(*leaves)(v) if f is made else f(*leaves, v)
            first = torch.autograd.grad(
                out.abs().square().sum(), leaves, create_graph=True
            )
            total = sum(t.abs().square().sum() for t in first)
            found.append([out, *first, *torch.autograd.grad(total, leaves)])
        for a, b in zip(*found, strict=True):
            assert (a - b).norm() < 1e-4 * b.norm()


@pytest.mark.parametrize("shape", [(8, 10, 12), (10, 12)])
@pytest.mark.parametrize("jacobian", ["complex", "real"])
@pytest.mark.parametrize("middle", ["own", "basis", "cartesian"])
@pytest.mark.parametrize("params", [3, 7])
def test_generated_line_kernels_load_through_a_joint_derivative_on_the_host(
    shape, jacobian, middle, params, tmp_path
):
    """The coil maps are unknown too: the first pass loads one image of one
    coil through both derivatives, the last one adds to both."""
    from mrlang._linop import Pad

    g = torch.Generator().manual_seed(9)
    count, coils = 4, 3
    small = (coils, count, *shape)
    big = shape if middle == "cartesian" else _LONG[shape]
    full = (coils, count, *big)
    axes = tuple(range(2, len(full)))
    F = mr.FFT(full, axes=axes, centred=middle == "cartesian")
    if middle == "basis":
        T = torch.randn(count * (count + 1) // 2, *big, generator=g)
        K = mr.Mix(T, full, axis=1, packed=True)
    else:
        K = mr.Diagonal(torch.rand(count, *big, generator=g), full)
    op = F.H @ K @ F
    if middle != "cartesian":
        Z = Pad(small, full, corner=True)
        op = Z.H @ op @ Z
    dtype = torch.complex64 if jacobian == "complex" else torch.float32
    W = torch.randn(count, params, *shape, dtype=dtype, generator=g)
    m = torch.randn(count, *shape, dtype=torch.complex64, generator=g)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    J = mr.Joint(W, m, maps)
    made = _host_line_kernel(J.H @ op @ J, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")

    # The plain way, in PyTorch.
    W = J.jac.to(torch.complex64)
    x = torch.randn(J.ishape, dtype=torch.complex64, generator=g)
    dims = tuple(range(-len(shape), 0))
    images = torch.einsum("tp...,p...->t...", W, x[:params])
    y = maps[:, None] * images + m * x[params:, None]
    if middle == "cartesian":
        y = torch.fft.ifftshift(y, dims)
        y = torch.fft.fftshift(torch.fft.fftn(y, dim=dims), dims)
        y = torch.fft.ifftshift(y * K.weights, dims)
        y = torch.fft.fftshift(torch.fft.ifftn(y, dim=dims), dims)
    else:
        y = torch.fft.fftn(y, big, dims)
        if middle == "basis":
            i, j = torch.triu_indices(count, count)
            M = torch.zeros(count, count, *big)
            M[i, j] = M[j, i] = T[i + j * (j + 1) // 2]
            y = torch.einsum("bk...,ck...->cb...", M.to(y.dtype), y)
        else:
            y = y * K.weights
        y = torch.fft.ifftn(y, dim=dims)[(..., *(slice(n) for n in shape))]
    images = (maps[:, None].conj() * y).sum(0)
    want = torch.cat(
        [
            torch.einsum("tp...,t...->p...", W.conj(), images),
            (m.conj() * y).sum(1),
        ]
    )
    _against_the_plain_way(lambda _: want, made, x, g)
    if len(shape) == 2:
        # The CPU library's own way: the model once an image for all coils.
        library = tmp_path / "library"
        library.mkdir()
        made = _host_line_kernel(J.H @ op @ J, library, ("MRLANG_LINES_LIBRARY",))
        _against_the_plain_way(lambda _: want, made, x, g)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(6, 5, 4), (6, 8)])
@pytest.mark.parametrize("jacobian", ["complex", "real"])
def test_joint_derivative_and_its_adjoint(device, shape, jacobian):
    g = torch.Generator().manual_seed(10)
    dtype = torch.complex64 if jacobian == "complex" else torch.float32
    W = torch.randn(5, 3, *shape, dtype=dtype, generator=g).to(device)
    m = torch.randn(5, *shape, dtype=torch.complex64, generator=g).to(device)
    maps = torch.randn(2, *shape, dtype=torch.complex64, generator=g).to(device)
    J = mr.Joint(W, m, maps)
    x = torch.randn(J.ishape, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(J.oshape, dtype=torch.complex64, generator=g).to(device)
    images = torch.einsum("tp...,p...->t...", J.jac.to(x.dtype), x[:3])
    assert rel(J(x), maps[:, None] * images + m * x[3:, None]) < 1e-6
    lhs, rhs = torch.vdot(y.flatten(), J(x).flatten()), torch.vdot(
        J.H(y).flatten(), x.flatten()
    )
    assert abs(lhs - rhs) / abs(lhs) < 1e-5


def ctypes_int(value):
    import ctypes

    return ctypes.c_int64(value)


@pytest.mark.parametrize(
    "shape",
    # The last three have odd factors of 5, 9, 15 and 25.
    [(16, 24, 32), (24, 32), (48,), (20, 36, 40), (60, 100), (80,)],
)
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("middle", ["mask", "basis"])
def test_generated_line_kernels_for_cartesian_normals(shape, coils, middle, tmp_path):
    """Without a zero-fill and with a centred transform: the Cartesian SENSE
    normal, and its subspace form, as line kernels at the image's own size."""
    g = torch.Generator().manual_seed(7)
    count = 3
    rows = (count,) if middle == "basis" else ()
    lead = (coils,) if coils else ()
    full = (*lead, *rows, *shape)
    axes = tuple(range(len(full) - len(shape), len(full)))
    F = mr.FFT(full, axes=axes, centred=True)
    if middle == "mask":
        K = mr.Diagonal((torch.rand(shape, generator=g) > 0.5).float(), full)
    else:
        T = torch.randn(count * (count + 1) // 2, *shape, generator=g)
        K = mr.Mix(T, full, axis=len(lead), packed=True)
    op = F.H @ K @ F
    image = (*rows, *shape)
    if coils:
        maps = torch.randn(coils, *(1,) * len(rows), *shape, dtype=torch.complex64)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("shape", [(16, 24, 32), (24, 32)])
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("middle", ["each", "shared", "basis"])
@AROUND
def test_generated_line_kernels_over_items(shape, coils, middle, define, tmp_path):
    """An axis of items (frames, contrasts) in front of the image's: each
    goes through the same kernels with its own part of the weights."""
    g = torch.Generator().manual_seed(11)
    frames, count = 5, 2
    rows = (count,) if middle == "basis" else ()
    lead = (coils,) if coils else ()
    full = (*lead, frames, *rows, *shape)
    axes = tuple(range(len(full) - len(shape), len(full)))
    F = mr.FFT(full, axes=axes, centred=True)
    if middle == "basis":
        T = torch.randn(count * (count + 1) // 2, *shape, generator=g)
        K = mr.Mix(T, full, axis=len(lead) + 1, packed=True)
    else:
        own = (frames,) if middle == "each" else ()
        K = mr.Diagonal((torch.rand(*own, *shape, generator=g) > 0.5).float(), full)
    op = F.H @ K @ F
    image = (frames, *rows, *shape)
    if coils:
        maps = torch.randn(coils, 1, *(1,) * len(rows), *shape, dtype=torch.complex64)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path, define)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    try:
        _against_the_plain_way(op, made, image, g)
    except mr.MissingKernel:
        pytest.skip(
            "the plain way has no shipped kernel at this rank (runs with MRLANG_JIT=1)"
        )


def test_card_kernels_store_their_text_deflated(tmp_path):
    """A card's kernel is PTX text, most of its library: stored deflated and
    inflated by the runtime with zlib's puff (third_party/puff), the first
    time the kernel is used.  Checked here without a card: the stored image
    goes through the same puff and comes back as the text."""
    import ctypes
    import pathlib
    import re
    import shutil
    import struct
    import subprocess
    import zlib

    from mrlang import _compile, _linop

    root = pathlib.Path(__file__).resolve().parents[2]
    puff = root / "third_party" / "puff" / "puff.c"
    cc = shutil.which("cc")
    if (
        not (root / "build" / "compiler" / "mrlang-opt").is_file()
        or not puff.is_file()
        or not cc
    ):
        pytest.skip(
            "needs the compiler (build/compiler/mrlang-opt), the sources and cc"
        )
    op = mr.Diagonal(torch.ones(4, 4), (4, 4))
    text = _linop.form(op, even=True)[0]
    code = _compile._ir(text, True, "cuda", tmp_path).read_text()
    stored = re.findall(
        r'_kernel_bin_cst = internal constant \[(\d+) x i8\] c"([^"]*)"', code
    )
    assert stored
    lib = tmp_path / "puff.so"
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", str(puff), "-o", str(lib)], check=True
    )
    inflate = ctypes.CDLL(str(lib)).puff
    for size, escaped in stored:
        image = bytes(
            int(escaped[i + 1 : i + 3], 16) for i in range(0, len(escaped), 3)
        )
        assert len(image) == int(size) and image[:4] == b"MRZ1"
        raw, packed = struct.unpack("<II", image[4:12])
        assert packed == len(image) - 12
        out = ctypes.create_string_buffer(raw)
        got, used = ctypes.c_ulong(raw), ctypes.c_ulong(packed)
        assert inflate(out, ctypes.byref(got), image[12:], ctypes.byref(used)) == 0
        assert got.value == raw and out.raw == zlib.decompress(image[12:], -15)
        assert b"Generated by LLVM NVPTX" in out.raw and len(image) < raw


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(16, 20), (8, 10, 12)])
def test_segments_along_the_readout(device, spatial):
    """sum_l diag(b_l) E diag(c_l) over a non-Cartesian SENSE as one operator
    (a basis along the samples, a function per pair of segments), against
    the sum of the chains."""
    g = torch.Generator().manual_seed(3)
    d, coils, count, shots, read = len(spatial), 3, 3, 5, 40
    traj = (torch.rand(shots, read, d, generator=g) - 0.5) * torch.tensor(spatial)
    maps = torch.randn(coils, *spatial, dtype=torch.complex64, generator=g)
    b = torch.randn(count, shots, read, dtype=torch.complex64, generator=g)
    c = torch.randn(count, *spatial, dtype=torch.complex64, generator=g)
    w = torch.rand(shots, read, generator=g) + 0.5
    traj, maps, b, c, w = (t.to(device) for t in (traj, maps, b, c, w))
    E = mr.Sense(maps, traj=traj, weights=w, toeplitz=True)
    A = mr.Segmented(E, b, c, form="basis")
    assert A.ishape == spatial and A.oshape == (coils, shots, read)
    # One shot has few samples for the voxels: a processor grids them.  A card goes by
    # its scores, where the convolution of so few voxels can win.
    few = mr.Sense(maps, traj=traj[:1], weights=w[:1], toeplitz=True)
    few = mr.Segmented(few, b[:, :1], c)
    assert device != "cpu" or "Mix" not in few.N.plan(device)
    assert "Mix" in A.N.plan(device) or "pair" in A.N.plan(device)
    x = torch.randn(spatial, dtype=torch.complex64, generator=g).to(device)
    want = sum(b[i] * E(c[i] * x) for i in range(count))
    got = A(x)
    assert (got - want).norm() <= 2e-3 * want.norm()
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g).to(device)
    left, right = (
        torch.vdot(y.flatten(), got.flatten()),
        torch.vdot(A.H(y).flatten(), x.flatten()),
    )
    assert abs(left - right) <= 1e-4 * abs(left)
    for op in (A, few):
        back = op.H(op(x))
        assert (op.N(x) - back).norm() <= 2e-2 * back.norm()
    # What does not fit the form stays the sum of the chains.
    C = mr.Sense(maps, mask=torch.ones(spatial, device=device))
    bc = torch.randn(count, *spatial, dtype=torch.complex64, generator=g).to(device)
    S = mr.Segmented(C, bc, c)
    want = sum(bc[i] * C(c[i] * x) for i in range(count))
    assert (S(x) - want).norm() <= 1e-5 * want.norm()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(16, 16), (8, 16, 16)])
@pytest.mark.parametrize("centred", [True, False])
def test_wave_encoding(device, spatial, centred):
    """mr.Wave against its chain written out with torch (BART's src/wave.c:
    resize, transform the readout, point-spread function, transform the
    phase encodes, pattern), one fused kernel each way and for the normal."""
    g = torch.Generator().manual_seed(5)
    coils, readout = 4, 48
    wave = dict(max_grad=2.0, max_slew=18000.0, cycles=3, adc=4.0, resolution=0.15)
    maps = torch.randn(coils, *spatial, dtype=torch.complex64, generator=g).to(device)
    mask = (torch.rand(*spatial[:-1], readout, generator=g) > 0.5).float().to(device)
    W = mr.Wave(maps, readout, mask=mask, centred=centred, **wave)
    assert W.ishape == spatial and W.oshape == (coils, *spatial[:-1], readout)
    psf = mr.wave_psf(readout, spatial[:-1], **wave).to(device)
    assert psf.shape == (*spatial[:-1], readout) and torch.allclose(
        psf.abs(), torch.ones(())
    )
    x = torch.randn(spatial, dtype=torch.complex64, generator=g).to(device)

    def fft(v, axes):
        if centred:
            v = torch.fft.ifftshift(v, dim=axes)
        v = torch.fft.fftn(v, dim=axes, norm="ortho")
        return torch.fft.fftshift(v, dim=axes) if centred else v

    def encoded(x):
        start = readout // 2 - spatial[-1] // 2
        wide = torch.zeros(
            coils, *spatial[:-1], readout, dtype=torch.complex64, device=device
        )
        wide[..., start : start + spatial[-1]] = maps * x
        return fft(psf * fft(wide, (-1,)), tuple(range(1, len(spatial))))

    want = mask * encoded(x)
    got = W(x)
    assert (got - want).norm() <= 1e-5 * want.norm()
    back = W.H(got)
    energy = torch.vdot(got.flatten(), got.flatten())
    assert abs(energy - torch.vdot(back.flatten(), x.flatten())) <= 1e-4 * abs(energy)
    assert (W.N(x) - back).norm() <= 1e-5 * back.norm()
    for op in (W, W.H, W.N):
        assert "1 fused kernel" in op.plan(device).splitlines()[0]
    # Wave shuffling: a temporal basis after the transforms.
    frames, count = 5, 2
    basis = torch.randn(count, frames, dtype=torch.complex64, generator=g).to(device)
    masks = (
        (torch.rand(frames, *spatial[:-1], readout, generator=g) > 0.5)
        .float()
        .to(device)
    )
    S = mr.Wave(maps, readout, psf, mask=masks, basis=basis, centred=centred)
    assert S.ishape == (count, *spatial) and S.oshape == (
        coils,
        frames,
        *spatial[:-1],
        readout,
    )
    xs = torch.randn(S.ishape, dtype=torch.complex64, generator=g).to(device)
    each = torch.stack([encoded(xs[a]) for a in range(count)], 1)
    want = masks * torch.einsum("at,ca...->ct...", basis, each)
    assert (S(xs) - want).norm() <= 1e-5 * want.norm()
    assert (S.N(xs) - S.H(want)).norm() <= 1e-5 * S.H(want).norm()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(12, 16), (6, 12, 16)])
def test_sets_of_maps_and_slice_phases(device, spatial):
    """Several sets of maps (soft SENSE, simultaneous multislice): a coil's
    samples are the sum over the sets, each with its own phase if given."""
    g = torch.Generator().manual_seed(9)
    count, coils = 2, 4
    maps = torch.randn(count, coils, *spatial, dtype=torch.complex64, generator=g).to(
        device
    )
    mask = (torch.rand(spatial, generator=g) > 0.4).float().to(device)
    x = torch.randn(count, *spatial, dtype=torch.complex64, generator=g).to(device)
    axes = tuple(range(-len(spatial), 0))

    def fft(v):
        v = torch.fft.fftn(torch.fft.ifftshift(v, dim=axes), dim=axes, norm="ortho")
        return torch.fft.fftshift(v, dim=axes)

    def check(A, want):
        assert A.ishape == (count, *spatial) and A.oshape == (coils, *spatial)
        got = A(x)
        assert (got - want).norm() <= 1e-5 * want.norm()
        back = A.H(got)
        energy = torch.vdot(got.flatten(), got.flatten())
        assert abs(energy - torch.vdot(back.flatten(), x.flatten())) <= 1e-4 * abs(
            energy
        )
        assert (A.N(x) - back).norm() <= 1e-5 * back.norm()

    check(mr.Sense(maps, mask=mask, sets=True), mask * fft((maps * x[:, None]).sum(0)))
    # CAIPI: the second slice shifted by half the field of view along y.
    ky = torch.arange(spatial[-2], device=device).reshape(-1, 1)
    phase = torch.stack([torch.ones_like(ky) + 0j, torch.exp(1j * torch.pi * ky)])
    phase = phase.reshape(count, *(1,) * (len(spatial) - 2), spatial[-2], 1)
    want = mask * (phase[:, None] * fft(maps * x[:, None])).sum(0)
    check(mr.Sense(maps, mask=mask, slice_phase=phase), want)
    # Non-Cartesian with two sets: against the transform of the summed image.
    traj = (
        (torch.rand(300, len(spatial), generator=g) - 0.5) * torch.tensor(spatial)
    ).to(device)
    N = mr.Sense(maps, traj=traj, sets=True)
    one = mr.NUFFT(traj, (coils, *spatial))
    want = one((maps * x[:, None]).sum(0))
    assert (N(x) - want).norm() <= 1e-5 * want.norm()
    back = N.H(want)
    assert (N.N(x) - back).norm() <= 2e-2 * back.norm()


@pytest.mark.parametrize("shape", [(16, 24, 32), (24, 32), (20, 40)])
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("middle", ["function", "basis"])
def test_generated_line_kernels_for_frequency_sets(shape, coils, middle, tmp_path):
    """A frequency set of the Toeplitz normal: the set's linear phase is a
    ramp along each axis, weights that vary along one transformed axis only,
    fused into the kernel's first and last pass."""
    from mrlang._nufft import _Ramp

    g = torch.Generator().manual_seed(13)
    count, ndim = 3, len(shape)
    rows = (count,) if middle == "basis" else ()
    lead = (coils,) if coils else ()
    full = (*lead, *rows, *shape)
    axes = tuple(range(len(full) - ndim, len(full)))
    F = mr.FFT(full, axes=axes, centred=True)
    if middle == "function":
        K = mr.Diagonal(torch.rand(shape, generator=g), full)
    else:
        T = torch.randn(count * (count + 1) // 2, *shape, generator=g)
        K = mr.Mix(T, full, axis=len(lead), packed=True)
    op = F.H @ K @ F
    for axis in range(ndim):
        n = shape[axis]
        ramp = torch.exp(-1j * torch.pi * torch.arange(n) / n).to(torch.complex64)
        P = _Ramp(ramp.reshape(n, *(1,) * (ndim - 1 - axis)), full)
        op = P.H @ op @ P
    image = (*rows, *shape)
    if coils:
        maps = torch.randn(coils, *(1,) * len(rows), *shape, dtype=torch.complex64)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("kind", ["real", "bfloat16", "complex"])
def test_a_packed_matrix_kept_at_some_places(kind):
    """``Mix(..., packed=True, places=table)`` reads the matrix through a
    table of places and takes it as zero where the table is negative: BART's
    ``md_compress`` index, as bartorch's ``compress_psf`` keeps a function
    (src/csrc/substitute/nufft_finufft.c)."""
    from mrlang._linop import keep_places, pack_upper

    torch.manual_seed(0)
    n, shape = 3, (3, 6, 10)
    A = torch.randn(
        n, n, 6, 10, dtype=torch.complex64 if kind == "complex" else torch.float32
    )
    mask = torch.rand(6, 10) > 0.5
    A = (A + A.transpose(0, 1).conj()) * mask
    storage = torch.bfloat16 if kind == "bfloat16" else None
    P = pack_upper(A)
    whole = mr.Mix(P, shape, axis=0, packed=True, storage=storage)
    weights, places = keep_places(P, mask)
    assert tuple(weights.shape) == (6, int(mask.sum())) and places.dtype == torch.int32
    assert int(places.min()) == -1 and (places >= 0).eq(mask).all()
    K = mr.Mix(weights, shape, axis=0, packed=True, storage=storage, places=places)
    x = torch.randn(shape, dtype=torch.complex64)
    F = mr.FFT(shape, axes=(1, 2))
    N = F.H @ K @ F  # as the normal of samples on the grid has it
    # Not to the last bit: a processor takes the whole matrix neighbours at a time.
    assert rel(N(x), (F.H @ whole @ F)(x)) < 1e-6 and K.H is K
    assert "1 fused kernel" in N.plan()
    if kind != "bfloat16":  # alone, the catalog has it in single precision
        assert torch.equal(K(x), whole(x))
    with pytest.raises(ValueError):
        mr.Mix(weights, shape, axis=0, packed=True, places=places.long())
    with pytest.raises(ValueError):
        mr.Mix(weights[:, :-1], shape, axis=0, packed=True, places=places)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("shape", [(32, 32), (16, 16, 16)])
def test_function_kept_only_where_the_samples_reach(shape, streamed):
    """``compress=True`` (the default with ``low_memory``) keeps a subspace
    function at the places of the grid the samples reach in any frequency
    set: bartorch's ``spread_mask`` and ``compress_psf``.  What it drops is
    small, not zero."""
    torch.manual_seed(0)
    n = len(shape)
    r = torch.linspace(0, shape[0] / 2 - 1, shape[0])
    d = torch.nn.functional.normalize(torch.rand(40, n), dim=-1)
    traj = d[:, None, :] * r[None, :, None]  # centre out, one corner of k-space
    B = torch.randn(3, 40)
    out = []
    for compress in (False, True):
        A = mr.NUFFT(traj, (3, *shape), basis=B, toeplitz="sets", compress=compress)
        A._stream_sets = streamed
        out.append(A.N)
    whole, kept = out
    grid = torch.stack(
        torch.meshgrid(*[torch.linspace(-1, 1, s) for s in shape], indexing="ij")
    )
    x = torch.randn(3, *shape, dtype=torch.complex64) * torch.exp(
        -6 * grid.pow(2).sum(0)
    )
    assert rel(kept(x), whole(x)) < 3e-2
    plan = kept.plan()
    assert "of the grid the samples reach" in plan
    assert "not in the kernel catalog" not in plan
    if streamed:
        assert kept.host.dim() == 3 and kept.host.shape[2] < 0.6 * int(
            torch.tensor(shape).prod()
        )
        assert whole.host.shape[2:] == shape
    # A trajectory that fills the grid gives nothing back: kept whole.
    full = (
        torch.rand(40, 4 * int(torch.tensor(shape).prod()) // 40, n) - 0.5
    ) * torch.tensor(shape)
    A = mr.NUFFT(full, (3, *shape), basis=B, toeplitz="sets", compress=True)
    assert "the samples reach" not in A.N.plan()


@pytest.mark.parametrize("shape", [(8, 12, 10), (16, 24)])
@pytest.mark.parametrize("middle", ["mask", "matrix", "places", "frames"])
@pytest.mark.parametrize("planes", [1, 2])
def test_whole_readouts_are_left_alone_inside_the_library_transform(
    shape, middle, planes, tmp_path, monkeypatch
):
    """Where the function does not vary along the last axis the callbacks make
    no transform along it: a batch of the others, read from and written to the
    image's own order (bartorch's grid_index, src/csrc/ops/grid.cuh)."""
    from mrlang import _choices
    from mrlang._linop import keep_places

    g = torch.Generator().manual_seed(12)
    rows = (3,) if middle in ("matrix", "places") else ()
    frames = (5,) if middle == "frames" else ()
    image = (*frames, *rows, *shape)
    full, d = (2, *image), len(shape)
    F = mr.FFT(full, axes=tuple(range(len(full) - d, len(full))), centred=True)
    plane = torch.rand(*frames, *shape[:-1], 1, generator=g) > 0.5
    if rows:
        T = torch.randn(6, *shape[:-1], 1, generator=g).expand(6, *shape).contiguous()
        places = None
        if middle == "places":
            T, places = keep_places(T[..., :1], plane)
            places = places.expand(shape).contiguous()
        K = mr.Mix(T, full, axis=1, packed=True, places=places)
    else:
        K = mr.Diagonal(plane.expand(*frames, *shape).contiguous().float(), full)
    maps = torch.randn(2, *(1,) * (len(image) - d), *shape, dtype=torch.complex64)
    C = mr.Coils(maps, image)
    op = C.H @ F.H @ K @ F @ C
    assert _choices.inside(op) == (1 if middle == "places" else 0)
    op._kept.pop("inside")
    monkeypatch.setattr(_choices, "ALWAYS_PLANES", True)
    assert _choices.inside(op) == 1
    define = ("MRLANG_LINES_LIBRARY", "MRLANG_LINES_CALLBACKS")
    define += (f"MRLANG_LINES_ALONE={planes}", "MRLANG_LINES_BATCH=1200")
    made = _host_line_kernel(op, tmp_path, define)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("shape", [(16, 24, 32), (24, 32)])
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("kind", ["real", "bfloat16", "complex"])
@AROUND
def test_generated_line_kernels_for_a_matrix_kept_at_places(
    shape, coils, kind, define, tmp_path
):
    """The subspace normal of samples on the grid with its matrix kept only
    where they lie: the line kernel reads it through the table of places."""
    from mrlang._linop import keep_places

    g = torch.Generator().manual_seed(8)
    count = 3
    lead = (coils,) if coils else ()
    full = (*lead, count, *shape)
    axes = tuple(range(len(full) - len(shape), len(full)))
    F = mr.FFT(full, axes=axes, centred=True)
    entries = count * (count + 1) // 2
    T = torch.randn(
        entries,
        *shape,
        dtype=torch.complex64 if kind == "complex" else torch.float32,
        generator=g,
    )
    if kind == "complex":
        for j in range(count):  # a Hermitian matrix has a real diagonal
            T[j + j * (j + 1) // 2].imag = 0
    weights, places = keep_places(T, torch.rand(shape, generator=g) > 0.6)
    K = mr.Mix(
        weights,
        full,
        axis=len(lead),
        packed=True,
        storage=torch.bfloat16 if kind == "bfloat16" else None,
        places=places,
    )
    op = F.H @ K @ F
    image = (count, *shape)
    if coils:
        maps = torch.randn(coils, 1, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path, define)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("spatial", [(12, 10), (6, 8, 10)])
@pytest.mark.parametrize("order", ["items first", "basis first"])
def test_items_and_a_subspace_under_one_mask(spatial, order, monkeypatch):
    """A mask over items and frames makes one operator for all the items:
    the image as (coefficients, items, *spatial), one coil loop, and a
    normal of one kernel whose matrix is per item and per sample.  It is the
    operator the items make one by one."""
    from mrlang import _encodings

    g = torch.Generator().manual_seed(9)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    B = torch.randn(2, 6, generator=g)
    sizes = (4, 6) if order == "items first" else (6, 4)
    bases = (None, B) if order == "items first" else (B, None)
    mask = (torch.rand(*sizes, *spatial, generator=g) < 0.4).float()
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", False)
    each = mr.Sense(maps, mask=mask, basis=bases)
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", True)
    E = mr.Sense(maps, mask=mask, basis=bases)
    assert E.ishape == each.ishape and E.oshape == each.oshape
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    y = torch.randn(E.oshape, dtype=torch.complex64, generator=g)
    assert rel(E(x), each(x)) < 1e-6 and rel(E.H(y), each.H(y)) < 1e-6
    assert rel(E.N(x), each.N(x)) < 1e-5
    plan = E.N.plan()
    assert "Sampling" not in plan and "not in the kernel catalog" not in plan
    (K,) = (f for f in E.N._factors() if type(f).__name__ == "Mix")
    assert K.packed and tuple(K.weights.shape) == (3, 4, *spatial)
    # By default together in 2-D only: see _encodings._ITEMS_TOGETHER.
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", None)
    default = mr.Sense(maps, mask=mask, basis=bases)
    blocks = any(hasattr(f, "terms") for f in default._factors())
    assert blocks == (len(spatial) == 3)


@pytest.mark.parametrize("spatial", [(16, 24, 32), (24, 32)])
@pytest.mark.parametrize("kind", ["real", "complex"])
@AROUND
def test_generated_line_kernels_for_a_matrix_per_item(spatial, kind, define, tmp_path):
    """Items between the coefficients and the grid: the normal of a mask
    over items and frames with a basis, whose matrix is per item."""
    g = torch.Generator().manual_seed(10)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    B = torch.randn(
        2, 5, dtype=torch.complex64 if kind == "complex" else torch.float32, generator=g
    )
    mask = (torch.rand(5, 4, *spatial, generator=g) < 0.4).float()
    image = (2, 4, *spatial)
    op = mr.Sense(maps, image, mask=mask, basis=B).N
    assert [type(f).__name__ for f in op._factors()][2] == "Mix"
    made = _host_line_kernel(op, tmp_path, define)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["points", "phase encodes", "points with a basis"])
def test_samples_gathered_and_scattered_by_the_module(device, case, monkeypatch):
    """``mr.Sampled`` reads and writes its table in the module of
    runtime/sampled.h (bartorch's sampled_gather and sampled_scatter,
    src/csrc/ops/grid.c); the index calls of PyTorch, kept for where the
    module is not built, give the same."""
    from mrlang._runtime import sampled_library
    from mrlang._sampled import Sampled

    if sampled_library(torch.device(device).type) is None:
        pytest.skip("the module is not built here")
    g = torch.Generator().manual_seed(11)
    spatial = (6, 8, 10)
    d = 2 if case == "phase encodes" else 3
    frames = 4 if "basis" in case else None
    lead = (frames,) if frames else ()
    pos = torch.stack(
        [torch.randint(0, n, (*lead, 50), generator=g) for n in spatial[:d]], -1
    )
    pos[..., :2, :] = -1  # padding
    pos[..., 2, :] = pos[..., 3, :]  # a place sampled twice
    w = torch.randn(*lead, 50, dtype=torch.complex64, generator=g).to(device)
    B = None
    if frames:
        B = torch.randn(3, frames, dtype=torch.complex64, generator=g).to(device)
    shape = (2, *((3,) if frames else ()), *spatial)
    S = Sampled(pos.to(device), shape, ndim=3, weights=w, basis=B)
    x = torch.randn(S.ishape, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(S.oshape, dtype=torch.complex64, generator=g).to(device)
    got = S(x), S.H(y)
    assert (
        abs(
            torch.vdot(got[0].flatten(), y.flatten())
            - torch.vdot(x.flatten(), got[1].flatten())
        )
        < 1e-3
    )
    monkeypatch.setattr(Sampled, "_run_compiled", lambda self, x: None)
    assert rel(got[0], S(x)) < 1e-6 and rel(got[1], S.H(y)) < 1e-6


@pytest.mark.parametrize("spatial", [(16, 12), (8, 10, 12)])
@pytest.mark.parametrize("low_memory", [False, True])
def test_non_cartesian_items_share_one_coil_loop(spatial, low_memory, monkeypatch):
    """Items with a trajectory each and no basis: in the normal a frequency
    set is one kernel for all the items, their functions side by side, and
    the coils are looped once (bartorch's kernel per item under one coil
    loop).  It is the normal the items make one by one."""
    from mrlang import _encodings

    g = torch.Generator().manual_seed(12)
    n = len(spatial)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    traj = (torch.rand(4, 200, n, generator=g) - 0.5) * torch.tensor(spatial)
    w = torch.rand(4, 200, generator=g)
    kw = {"toeplitz": "sets", "low_memory": low_memory}
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", False)
    each = mr.Sense(maps, traj=traj, weights=w, basis=(None,), **kw)
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", True)
    E = mr.Sense(maps, traj=traj, weights=w, basis=(None,), **kw)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    assert torch.equal(E(x), each(x))
    assert "N" not in E._kept  # the functions are made when asked for
    assert rel(E.N(x), each.N(x)) < 1e-5
    plan = E.N.plan()
    assert "not in the kernel catalog" not in plan
    # A kernel for each set, or passes for them all.
    for text, count in ((plan, 2**n), (each.N.plan(), 4 * 2**n)):
        whole = ": 1 fused kernel" in text.split("\n")[0]
        assert whole or text.count("[1 fused kernel]") == count


@pytest.mark.parametrize("spatial", [(12, 16), (6, 8, 10)])
@pytest.mark.parametrize("masked", [False, True])
def test_cartesian_segments_through_one_coil_loop(spatial, masked):
    """``mr.Segmented`` over ``Sense(maps, mask=...)``: the image times each
    segment's ``c`` is a stack through one coil loop and one transform, and
    ``b`` adds the segments at every sample.  It is the sum of the chains;
    by default only while the stack is small (``cost::segments_in_cache``)."""

    g = torch.Generator().manual_seed(13)
    L = 3
    maps = torch.randn(4, *spatial, dtype=torch.complex64, generator=g)
    mask = (torch.rand(spatial, generator=g) > 0.5).float() if masked else None
    b = torch.randn(L, spatial[-1], dtype=torch.complex64, generator=g)
    c = torch.randn(L, *spatial, dtype=torch.complex64, generator=g)
    E = mr.Sense(maps, mask=mask)
    one = mr.Segmented(E, b, c)
    chains = mr.Segmented(E, b, c, form="chains")
    assert "Mix" in one._name() and "Mix" not in chains._name()
    assert one.ishape == chains.ishape and one.oshape == chains.oshape
    x = torch.randn(one.ishape, dtype=torch.complex64, generator=g)
    y = torch.randn(one.oshape, dtype=torch.complex64, generator=g)
    assert rel(one(x), chains(x)) < 1e-6 and rel(one.H(y), chains.H(y)) < 1e-6
    assert rel(one.N(x), chains.N(x)) < 1e-5
    for op in (one, one.H, one.N):
        assert "not in the kernel catalog" not in op.plan()
    assert "1 fused kernel" in one.N.plan()
    # A large stack stays as chains unless asked for.
    big = (64,) * len(spatial)
    maps = torch.randn(8, *big, dtype=torch.complex64, generator=g)
    c = torch.randn(L, *big, dtype=torch.complex64, generator=g)
    b = torch.randn(L, 64, dtype=torch.complex64, generator=g)
    stack = 8 * 8 * L * 64 ** len(spatial)
    auto = mr.Segmented(mr.Sense(maps), b, c)
    assert ("Mix" in auto._name()) == (stack <= 1 << 20)
    assert "Mix" in mr.Segmented(mr.Sense(maps), b, c, form="basis")._name()


@pytest.mark.parametrize("spatial", [(12, 16), (6, 8, 10)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("centred", [True, False])
def test_wave_segments_through_one_coil_loop(spatial, masked, centred):
    """``mr.Segmented`` over ``mr.Wave``: the segments are a stack through
    the wave encoding's coil loop, transforms and point-spread function,
    and ``b`` adds them at every sample.  It is the sum of the chains."""
    g = torch.Generator().manual_seed(17)
    L, readout = 3, spatial[-1] + 8
    over = (*spatial[:-1], readout)
    maps = torch.randn(4, *spatial, dtype=torch.complex64, generator=g)
    psf = torch.exp(1j * torch.randn(over, generator=g))
    mask = (torch.rand(over, generator=g) > 0.5).float() if masked else None
    b = torch.randn(L, readout, dtype=torch.complex64, generator=g)
    c = torch.randn(L, *spatial, dtype=torch.complex64, generator=g)
    E = mr.Wave(maps, readout, psf, mask=mask, centred=centred)
    one = mr.Segmented(E, b, c)
    chains = mr.Segmented(E, b, c, form="chains")
    assert "Mix" in one._name() and "Mix" not in chains._name()
    assert one.ishape == chains.ishape and one.oshape == chains.oshape
    x = torch.randn(one.ishape, dtype=torch.complex64, generator=g)
    y = torch.randn(one.oshape, dtype=torch.complex64, generator=g)
    assert rel(one(x), chains(x)) < 1e-6 and rel(one.H(y), chains.H(y)) < 1e-6
    assert rel(one.N(x), chains.N(x)) < 1e-5
    for op in (one, one.H, one.N):
        assert "not in the kernel catalog" not in op.plan()
    assert "1 fused kernel" in one.N.plan()


@pytest.mark.parametrize("spatial", [(16, 16), (8, 12, 12)])
@pytest.mark.parametrize("sampling", ["mask", "all", "traj"])
@pytest.mark.parametrize("real", [True, False])
def test_sets_of_maps_with_a_basis(spatial, sampling, real):
    """``mr.Sense(maps, sets=True, basis=...)``: the image is ``(sets,
    coefficients, *spatial)``, the matrix from sets to coils serves every
    coefficient, and what follows is the subspace encoding of the coils.
    It is the sum of each set's own subspace encoding."""
    g = torch.Generator().manual_seed(19)
    S, C, K, T = 2, 4, 3, 6
    maps = torch.randn(S, C, *spatial, dtype=torch.complex64, generator=g)
    B = torch.randn(K, T, dtype=torch.float32 if real else torch.complex64, generator=g)
    if sampling == "traj":
        traj = (torch.rand(T, 40, len(spatial), generator=g) - 0.5) * torch.tensor(
            spatial
        )
        how = {"traj": traj, "weights": torch.rand(T, 40, generator=g) + 0.5}
    elif sampling == "mask":
        how = {"mask": (torch.rand(T, *spatial, generator=g) > 0.5).float()}
    else:
        how = {}
    A = mr.Sense(maps, sets=True, basis=B, **how)
    each = [mr.Sense(maps[s], basis=B, **how) for s in range(S)]
    assert A.ishape == (S, K, *spatial) and A.oshape == each[0].oshape
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    assert rel(A(x), sum(each[s](x[s]) for s in range(S))) < 1e-5
    assert rel(A.H(y), torch.stack([e.H(y) for e in each])) < 1e-5
    assert rel(A.N(x), A.H(A(x))) < (1e-2 if sampling == "traj" else 1e-5)
    if sampling == "traj" and "not in the kernel catalog" in A.N.plan():
        pytest.skip("the library was made before the maps went into the convolution")
    for op in (A, A.H, A.N):
        assert "not in the kernel catalog" not in op.plan()
    if sampling != "traj":
        assert "1 fused kernel" in A.N.plan()


@pytest.mark.parametrize("spatial", [(16, 16), (8, 12, 12)])
@pytest.mark.parametrize("per_shot", [False, True])
def test_simultaneous_slices_of_a_non_cartesian_scan(spatial, per_shot):
    """``mr.Sense(maps, traj=..., slice_phase=...)``: each slice's samples
    times its own phase before the slices add up.  The phases are a basis
    along the samples, so the normal is the frequency sets with a function
    per pair of slices and the maps inside."""
    g = torch.Generator().manual_seed(23)
    S, C, shots, points = 3, 4, 10, 40
    maps = torch.randn(S, C, *spatial, dtype=torch.complex64, generator=g)
    traj = (torch.rand(shots, points, len(spatial), generator=g) - 0.5) * torch.tensor(
        spatial
    )
    w = torch.rand(shots, points, generator=g) + 0.5
    shape = (S, shots) if per_shot else (S, shots, points)
    phase = torch.exp(1j * torch.randn(shape, generator=g))
    A = mr.Sense(maps, traj=traj, weights=w, slice_phase=phase)
    each = [mr.Sense(maps[s], traj=traj, weights=w) for s in range(S)]
    assert A.ishape == (S, *spatial) and A.oshape == each[0].oshape
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    p = phase.unsqueeze(-1) if per_shot else phase
    assert rel(A(x), sum(p[s] * each[s](x[s]) for s in range(S))) < 1e-5
    back = torch.stack([each[s].H(p[s].conj() * y) for s in range(S)])
    assert rel(A.H(y), back) < 1e-5
    assert rel(A.N(x), A.H(A(x))) < 1e-2
    for op in (A, A.H, A.N):
        assert "not in the kernel catalog" not in op.plan()
    assert "1 fused kernel" in A.N.plan()
    B = mr.Sense(maps, traj=traj, weights=w, slice_phase=phase, toeplitz="sets")
    assert f"{2 ** len(spatial)} kernels" in B.N.plan()
    assert rel(A.N(x), B.N(x)) < 1e-5
    with pytest.raises(ValueError, match="phase per set along the samples"):
        mr.Sense(maps, traj=traj, slice_phase=phase[:, :3])


@pytest.mark.parametrize("spatial", [(16, 24), (6, 8, 12)])
@pytest.mark.parametrize("basis", [None, "real", "complex"])
def test_wave_with_acquired_phase_encodes(spatial, basis):
    """``mr.Wave(..., positions=...)``: the acquired phase encodes, each a
    whole oversampled readout, instead of a mask (bartorch ``_WaveNative``).
    The samples are those of the full encoding at the positions, and the
    normal is one function on the grid between the same kernels."""
    g = torch.Generator().manual_seed(29)
    readout = spatial[-1] + 8
    over = (*spatial[:-1], readout)
    maps = torch.randn(4, *spatial, dtype=torch.complex64, generator=g)
    psf = torch.exp(1j * torch.randn(over, generator=g))
    frames = 5
    B = None
    if basis is not None:
        kind = torch.float32 if basis == "real" else torch.complex64
        B = torch.randn(3, frames, dtype=kind, generator=g)
    lead = () if B is None else (frames,)
    pos = torch.stack(
        [torch.randint(0, n, (*lead, 7), generator=g) for n in spatial[:-1]], -1
    )
    W = mr.Wave(maps, readout, psf, positions=pos, basis=B)
    whole = mr.Wave(
        maps,
        readout,
        psf,
        basis=B,
        mask=None if B is None else torch.ones(frames, *over),
    )
    x = torch.randn(W.ishape, dtype=torch.complex64, generator=g)
    k = whole(x)
    if B is None:
        want = k[(slice(None), *pos.unbind(-1))]
    else:
        want = torch.stack(
            [k[(slice(None), f, *pos[f].unbind(-1))] for f in range(frames)], 1
        )
    assert rel(W(x), want) < 1e-6
    y = torch.randn(W.oshape, dtype=torch.complex64, generator=g)
    a, b = (
        torch.vdot(W(x).flatten(), y.flatten()),
        torch.vdot(x.flatten(), W.H(y).flatten()),
    )
    assert abs(a - b) < 1e-4 * abs(a)
    assert rel(W.N(x), W.H(W(x))) < 1e-5
    for op in (W, W.H, W.N):
        assert "not in the kernel catalog" not in op.plan()
    assert "1 fused kernel" in W.N.plan()
    with pytest.raises(ValueError, match="mask or positions"):
        mr.Wave(maps, readout, psf, positions=pos, mask=torch.ones(over))


def test_function_shared_by_operators_over_the_same_samples():
    """The Toeplitz function depends on the samples and their weights, not
    on the maps: a second operator over the same samples takes the first's
    (bartorch ``octet_kept``), and it goes when the last of them does."""
    import gc

    from mrlang import _nufft

    g = torch.Generator().manual_seed(31)
    spatial = (24, 24)
    traj = (torch.rand(500, 2, generator=g) - 0.5) * 24
    w = torch.rand(500, generator=g) + 0.5
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    gc.collect()  # what earlier tests left would go halfway through this one
    before = len(_nufft._FUNCTIONS)
    A = mr.Sense(maps, traj=traj, weights=w)
    B = mr.Sense(2 * maps, traj=traj.clone(), weights=w.clone())
    NA, NB = A.N, B.N
    assert len(_nufft._FUNCTIONS) == before + 1
    x = torch.randn(spatial, dtype=torch.complex64, generator=g)
    assert rel(NB(x), 4 * NA(x)) < 1e-6
    assert rel(NB(x), B.H(B(x))) < 1e-2
    # Other weights, another tolerance or a live trajectory: its own.
    C = mr.Sense(maps, traj=traj, weights=2 * w)
    NC = C.N
    assert len(_nufft._FUNCTIONS) == before + 2
    assert rel(NC(x), 4 * NA(x)) < 1e-5
    D = mr.Sense(maps, traj=traj.clone().requires_grad_(), weights=w)
    ND = D.N
    assert len(_nufft._FUNCTIONS) == before + 2
    del A, B, C, D, NA, NB, NC, ND
    gc.collect()
    assert len(_nufft._FUNCTIONS) == before


def test_a_plan_pointed_at_another_trajectory():
    """Items taking turns hand their transform plan on instead of freeing
    it: the plan is pointed at the next item's samples (bartorch's
    ``side_retarget``).  The result is that of a plan made for them."""
    g = torch.Generator().manual_seed(37)
    spatial = (20, 24)
    first = (torch.rand(300, 2, generator=g) - 0.5) * 20
    second = (torch.rand(300, 2, generator=g) - 0.5) * 20
    x = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    y = torch.randn(3, 300, dtype=torch.complex64, generator=g)
    A, B = mr.NUFFT(first, (3, *spatial)), mr.NUFFT(second, (3, *spatial))
    fresh = mr.NUFFT(second, (3, *spatial))
    want, back = fresh(x), fresh.H(y)
    A(x), A.H(y)  # makes the plan
    assert B._points.take(A._points) == 1
    assert rel(B(x), want) < 1e-6 and rel(B.H(y), back) < 1e-6
    # A makes its own again, and nothing is handed to one that has plans.
    assert rel(A(x), mr.NUFFT(first, (3, *spatial))(x)) < 1e-6
    assert B._points.take(A._points) == 0
    # Not between transforms made differently.
    other = mr.NUFFT(second[:200], (3, *spatial))
    assert other._points.take(B._points) == 0
    assert rel(B(x), want) < 1e-6


@pytest.mark.parametrize("sampling", ["traj", "mask"])
def test_segments_fitted_from_a_field_map(sampling):
    """``mr.FieldCorrected(E, field_map, readout_time)`` fits the segments
    (mri-nufft): the result is the encoding of the image under the phase
    ``exp(2 pi i f t)`` each voxel has at each sample's time, and what
    bartorch's ``FieldCorrected`` gives."""
    pytest.importorskip("mrinufft")
    g = torch.Generator().manual_seed(41)
    n, coils, shots, points = 24, 3, 12, 40
    maps = torch.randn(coils, n, n, dtype=torch.complex64, generator=g)
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij"
    )
    field = 60 * xx + 30 * yy**2  # Hz
    x = torch.randn(n, n, dtype=torch.complex64, generator=g)
    if sampling == "traj":
        traj = (torch.rand(shots, points, 2, generator=g) - 0.5) * n
        E = mr.Sense(maps, traj=traj)
        times = torch.linspace(0, 4e-3, points).expand(shots, points).contiguous()
        along = times[0]
    else:
        E = mr.Sense(maps, mask=torch.ones(n, n))
        times = along = torch.linspace(0, 4e-3, n)
    A = mr.FieldCorrected(E, field, times, segments=6)
    want = torch.zeros(A.oshape, dtype=torch.complex64)
    for j, t in enumerate(along):
        want[..., j] = E(x * torch.exp(2j * torch.pi * field * t))[..., j]
    assert rel(A(x), want) < 2e-3
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    a, b = (
        torch.vdot(A(x).flatten(), y.flatten()),
        torch.vdot(x.flatten(), A.H(y).flatten()),
    )
    assert abs(a - b) < 1e-4 * abs(a)
    try:
        import bartorch.linop as bl
    except ImportError:
        return
    if sampling == "traj":
        other = bl.NoncartesianSense(maps, (n, n), traj=traj)
    else:
        other = bl.CartesianSense(maps, (n, n), pattern=torch.ones(n, n))
    theirs = bl.FieldCorrected(other, field, times, segments=6)
    assert rel(A(x), theirs(x).reshape(A.oshape)) < 1e-5
    with pytest.raises(ValueError, match="one value"):
        mr.FieldCorrected(E, torch.full((n, n), 5.0), times)


@pytest.mark.parametrize("encodes", [(8, 12), (16,)])
@pytest.mark.parametrize("masked", [False, True])
def test_generated_line_kernels_for_wave_encoding(encodes, masked, tmp_path):
    """Wave encoding forward and adjoint: coil maps and the centred
    zero-fill of the readout in the first pass's load, the wave's phase in
    what the readout's pass stores, the mask in the last store; the adjoint
    crops and sums the coils in its last store.  Against the plain way."""
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(23)
    readout, image = 24, 16
    maps = torch.randn(3, *encodes, image, dtype=torch.complex64, generator=g)
    psf = mr.wave_psf(readout, encodes, 4.0, 18000.0, 3, 2.0, 0.1)
    mask = None
    if masked:
        mask = (torch.rand(encodes, generator=g) < 0.6).float()[..., None]
    op = mr.Wave(maps, readout, psf, mask=mask)
    for which in (op, op.H):
        work = tmp_path / ("adjoint" if which is not op else "forward")
        work.mkdir()
        made = _host_line_kernel(which, work)
        if made is None:
            pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
        fn, weights = made
        # The run time's copy of the rules takes what the compiler took.
        from mrlang import _rules

        if _rules.rules_library() is not None:
            assert _rules.passes(which).stages == 2
        x = torch.randn(which.ishape, dtype=torch.complex64, generator=g)
        y = torch.empty(which.oshape, dtype=torch.complex64)
        args = []
        for w in map(resolved, weights):
            args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
        assert fn(*_memref(x), *args, *_memref(y)) == 0
        want = _plainly(which, x)
        assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize(
    "encodes, readout", [((8, 12), 24), ((16,), 24), ((6, 18), 1152)]
)
def test_generated_line_kernels_for_the_wave_normal(encodes, readout, tmp_path):
    """The wave encoding's normal as one chain of line passes that turns:
    zero-fill and coil maps in the first load, readout, the wave's phase,
    phase encodes, the mask, and the same back, the crop and the coil sum
    in the last store.  The block is neither the image nor the answer: its
    sizes are read off the point-spread function.  Against the plain way,
    also for few partitions and a long readout."""
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(29)
    image = 2 * readout // 3
    maps = torch.randn(3, *encodes, image, dtype=torch.complex64, generator=g)
    psf = mr.wave_psf(readout, encodes, 4.0, 18000.0, 3, 2.0, 0.1)
    # Without a mask the phases cancel, and one weight along the readout is left.
    mask = (torch.rand(encodes, generator=g) < 0.6).float()[..., None]
    mask = mask.expand(*encodes, readout).contiguous()
    N = mr.Wave(maps, readout, psf, mask=mask).N
    made = _host_line_kernel(N, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    x = torch.randn(N.ishape, dtype=torch.complex64, generator=g)
    y = torch.empty(N.oshape, dtype=torch.complex64)
    args = []
    for w in map(resolved, weights):
        args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
    assert fn(*_memref(x), *args, *_memref(y)) == 0
    want = _plainly(N, x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("spatial", [(8, 12, 16), (12, 32)])
@pytest.mark.parametrize(
    "kind",
    ["cartesian", "basis", "zero-filled", "wave", "wave basis", "segments", "cine"],
)
def test_generated_line_kernels_with_half_precision_maps(spatial, kind, tmp_path):
    """Coil maps kept as pairs of bfloat16, half the memory of complex64,
    are read by the same first load and last store."""
    from mrlang._linop import Pad

    g = torch.Generator().manual_seed(43)

    def c(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    maps, half, image = c(3, *spatial), torch.bfloat16, spatial
    if kind == "cartesian":
        mask = (torch.rand(spatial, generator=g) < 0.5).float()
        op = mr.Sense(maps, mask=mask, storage=half).N
    elif kind == "basis":
        mask = (torch.rand(5, *spatial, generator=g) < 0.5).float()
        basis = torch.randn(4, 5, generator=g)
        op = mr.Sense(maps, mask=mask, basis=basis, storage=half).N
        image = (4, *spatial)
    elif kind.startswith("wave"):
        frames = (5,) if "basis" in kind else ()
        mask = (torch.rand(*frames, *spatial[:-1], 48, generator=g) < 0.5).float()
        basis = torch.randn(4, 5, generator=g) if frames else None
        psf = c(*spatial[:-1], 48)
        op = mr.Wave(maps, 48, psf, mask=mask, basis=basis, storage=half).N
        image = (4, *spatial) if frames else spatial
    elif kind == "segments":
        mask = (torch.rand(spatial, generator=g) < 0.5).float()
        op = mr.Sense(maps, mask=mask, storage=half)
        op = mr.Segmented(op, c(2, spatial[-1]), c(2, *spatial), form="basis").N
    elif kind == "cine":
        C = mr.Coils(maps.unsqueeze(1), (2, *spatial), storage=half)
        axes = tuple(range(2, 2 + len(spatial)))
        mask = (torch.rand(2, *spatial, generator=g) < 0.5).float()
        op = mr.Sampling(mask, C.oshape) @ mr.FFT(C.oshape, axes=axes) @ C
        op, image = op.N, (2, *spatial)
    else:
        big = tuple(2 * n for n in spatial)
        Z = Pad((3, *spatial), (3, *big), corner=True)
        axes = tuple(range(1, 1 + len(spatial)))
        F = mr.FFT((3, *big), axes=axes, centred=False)
        K = mr.Diagonal(torch.rand(big, generator=g), (3, *big), storage=half)
        C = mr.Coils(maps, spatial, storage=half)
        op = C.H @ Z.H @ F.H @ K @ F @ Z @ C
    made = _host_line_kernel(op, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("encodes", [(8, 12), (16,)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("which", ["real basis", "complex basis", "segments"])
def test_generated_line_kernels_for_several_wave_images(
    encodes, masked, which, tmp_path
):
    """The same chain for several images behind the transforms: a temporal
    basis (wave shuffling), whose matrix at every sample acts where the chain
    turns, and segments along the readout, added up there and spread again."""
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(41)

    def c(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    if which != "segments" and not masked:
        pytest.skip("a basis comes with the pattern of its frames")
    readout, image, frames, rank = 24, 16, 5, 3
    psf = mr.wave_psf(readout, encodes, 4.0, 18000.0, 3, 2.0, 0.1)
    lead = () if which == "segments" else (frames,)
    mask = None
    if masked:
        mask = (torch.rand(*lead, *encodes, generator=g) < 0.6).float()[..., None]
        mask = mask.expand(*lead, *encodes, readout).contiguous()
    maps = c(3, *encodes, image)
    if which == "segments":
        E = mr.Wave(maps, readout, psf, mask=mask)
        N = mr.Segmented(E, c(rank, readout), c(rank, *encodes, image), form="basis").N
    else:
        basis = torch.randn(rank, frames, generator=g)
        if which == "complex basis":
            basis = basis + 1j * torch.randn(rank, frames, generator=g)
        N = mr.Wave(maps, readout, psf, mask=mask, basis=basis).N
    made = _host_line_kernel(N, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    x = c(*N.ishape)
    y = torch.empty(N.oshape, dtype=torch.complex64)
    args = []
    for w in map(resolved, weights):
        args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
    assert fn(*_memref(x), *args, *_memref(y)) == 0
    want = N(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("spatial", [(8, 12, 16), (12, 32)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("which", ["segments", "one map", "slices"])
def test_generated_line_kernels_for_segments(spatial, masked, which, tmp_path):
    """Segments of a Cartesian scan as one line kernel: the image times each
    segment's weights in the first load, the segments added up at every
    sample, the mask, spread again, and all of it back into one image; and
    simultaneous slices, a stack of images under one phase per slice."""
    from mrlang import _encodings
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(37)

    def c(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    L = 3
    mask = (torch.rand(spatial, generator=g) > 0.5).float() if masked else None
    if which == "slices":
        N = _encodings._slices(c(2, L, *spatial), (L, *spatial), mask, c(L, *spatial)).N
    else:
        coils = 1 if which == "one map" else 4
        E = mr.Sense(c(coils, *spatial), mask=mask)
        N = mr.Segmented(E, c(L, spatial[-1]), c(L, *spatial), form="basis").N
    made = _host_line_kernel(N, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    if which != "slices":
        # The readout's weights are kept for one line, not for the volume.
        assert (1, L, spatial[-1]) in [
            tuple(w.shape) for w in map(resolved, weights) if torch.is_tensor(w)
        ]
    x = c(*N.ishape)
    y = torch.empty(N.oshape, dtype=torch.complex64)
    args = []
    for w in map(resolved, weights):
        args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
    assert fn(*_memref(x), *args, *_memref(y)) == 0
    want = N(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("axes", [(2,), (1,), (0, 2), (0,)])
def test_generated_line_kernels_along_some_axes(axes, tmp_path):
    """A transform along some axes of a volume only, forward and adjoint."""
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    g = torch.Generator().manual_seed(29)
    shape = (8, 12, 16)
    w = torch.randn(shape, dtype=torch.complex64, generator=g)
    op = mr.FFT(shape, axes=axes) @ mr.Diagonal(w, shape)
    for which in (op, op.H):
        work = tmp_path / ("adjoint" if which is not op else "forward")
        work.mkdir()
        made = _host_line_kernel(which, work)
        if made is None:
            pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
        fn, weights = made
        x = torch.randn(which.ishape, dtype=torch.complex64, generator=g)
        y = torch.empty(which.oshape, dtype=torch.complex64)
        args = []
        for t in map(resolved, weights):
            args += _memref(t) if isinstance(t, torch.Tensor) else [ctypes_int(t)]
        assert fn(*_memref(x), *args, *_memref(y)) == 0
        # Against torch: not every choice of axes has a plain kernel.
        if which is op:
            want = torch.fft.fftshift(
                torch.fft.fftn(
                    torch.fft.ifftshift(w * x, dim=axes), dim=axes, norm="ortho"
                ),
                dim=axes,
            )
        else:
            want = w.conj() * torch.fft.fftshift(
                torch.fft.ifftn(
                    torch.fft.ifftshift(x, dim=axes), dim=axes, norm="ortho"
                ),
                dim=axes,
            )
        assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("shape", [(8, 12, 20), (12, 16), (9, 10, 14)])
@pytest.mark.parametrize("coils", [0, 3])
@pytest.mark.parametrize("kind", ["zero-filled", "cartesian", "callbacks"])
def test_generated_line_kernels_as_cpu_panels(shape, coils, kind, tmp_path):
    """The same generated kernels with the host as their target: panels of
    lines in a cache-sized buffer, the CPU library's transform, threads
    (lines.cuh under MRLANG_LINES_LIBRARY; any length).  Against the plain
    kernels."""
    from mrlang import _runtime
    from mrlang._apply import _memref
    from mrlang._linop import Pad, resolved

    if kind == "cartesian" and any(n % 2 for n in shape):
        pytest.skip("a centred transform is taken at even lengths")
    _runtime.runtime("cpu")  # the kernel binds to its transform and threads
    g = torch.Generator().manual_seed(31)
    lead = (coils,) if coils else ()
    big = shape if kind != "zero-filled" else tuple(2 * n - 1 for n in shape)
    axes = tuple(range(len(lead), len(lead) + len(shape)))
    F = mr.FFT((*lead, *big), axes=axes, centred=kind != "zero-filled")
    K = mr.Diagonal(torch.rand(big, generator=g), (*lead, *big))
    op = F.H @ K @ F
    if kind == "zero-filled":
        Z = Pad((*lead, *shape), (*lead, *big), corner=True)
        op = Z.H @ op @ Z
    if coils:
        maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, shape)
        op = C.H @ op @ C
    define = ("MRLANG_LINES_LIBRARY",)
    if kind == "callbacks":  # around the whole transform, as cuFFT runs them
        define += ("MRLANG_LINES_CALLBACKS",)
    made = _host_line_kernel(op, tmp_path, define=define)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
    y = torch.empty(op.oshape, dtype=torch.complex64)
    args = []
    for w in map(resolved, weights):
        args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
    before = torch.get_num_threads()
    if coils:  # flat images of fewer coils are left to the plain kernel (worth_turns)
        torch.set_num_threads(min(before, 2 * coils))
    try:
        assert fn(*_memref(x), *args, *_memref(y)) == 0
    finally:
        torch.set_num_threads(before)
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("rank", [None, 3])
def test_odd_lengths_run_inside_the_library_transform(rank, monkeypatch):
    """A normal operator of odd lengths needs no phases for its centre: the function
    is read half a period on (`_runtime.odd_kernel`)."""
    from mrlang import _apply, _choices, _runtime

    if _runtime.callback_lines() is None:
        pytest.skip("cuFFT takes no callbacks here")
    g = torch.Generator().manual_seed(36)
    shape, how = (45, 63, 75), {}
    mask = torch.rand(*(() if rank is None else (12,)), *shape, generator=g) < 0.3
    if rank:
        how["basis"] = torch.linalg.qr(torch.randn(12, rank, generator=g))[0].T
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    x = torch.randn(*(() if rank is None else (rank,)), *shape, dtype=torch.complex64)
    want = mr.Sense(maps, mask=mask.float(), **how).N(x)
    card = {k: v.cuda() for k, v in how.items()}
    for way in ("callbacks", "0", None):
        if way is None:
            monkeypatch.delenv("MRLANG_LINES")
        else:
            monkeypatch.setenv("MRLANG_LINES", way)
        N = mr.Sense(maps.cuda(), mask=mask.float().cuda(), **card).N
        assert rel(N(x.cuda()).cpu(), want) < 1e-6
        step = _apply._step(N, torch.device("cuda"), torch.complex64)
        if way is not None:
            assert getattr(step.fn, "inside", False) == (way == "callbacks")
    assert _choices.mixed(N) == (rank or 1)


@pytest.mark.parametrize("shape", [(6, 5, 75), (9, 75)])
@pytest.mark.parametrize("coils, count", [(0, 5), (2, 3), (2, 9)])
@pytest.mark.parametrize("basis", ["real", "bfloat16", "complex"])
def test_a_matrix_in_cpu_panels_takes_neighbours_together(
    shape, coils, count, basis, tmp_path
):
    """The matrix across coefficients on the host, some neighbours of a row at a
    time (lines.cuh, `mix_places`): rows longer than such a run, and what is left
    at their end.  Against the plain kernels."""
    from mrlang import _runtime
    from mrlang._linop import Pad

    _runtime.runtime("cpu")
    g = torch.Generator().manual_seed(32)
    big, lead = tuple(2 * n for n in shape), (coils,) if coils else ()
    full = (*lead, count, *big)
    Z = Pad((*lead, count, *shape), full, corner=True)
    axes = tuple(range(len(full) - len(shape), len(full)))
    F = mr.FFT(full, axes=axes, centred=False)
    entries = count * (count + 1) // 2
    dtype = torch.complex64 if basis == "complex" else torch.float32
    T = torch.randn(entries, *big, dtype=dtype, generator=g)
    if basis == "complex":  # a Hermitian matrix has a real diagonal
        for j in range(count):
            T[j + j * (j + 1) // 2].imag = 0
    kept = torch.bfloat16 if basis == "bfloat16" else None
    K = mr.Mix(T, full, axis=len(lead), packed=True, storage=kept)
    op, image = Z.H @ F.H @ K @ F @ Z, (count, *shape)
    if coils:
        maps = torch.randn(coils, 1, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path, define=("MRLANG_LINES_LIBRARY",))
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


@pytest.mark.parametrize("coils,items,rank", [(8, 1, 3), (3, 1, 1), (4, 3, 1)])
def test_flat_images_of_all_threads_end_in_one_sum(coils, items, rank, tmp_path):
    """Images at their own size, a coil a thread, add into one sum in the order
    of the coils (lines.cuh, `planes_in_turn`): the same bits whatever the number
    of threads, also more than there are cores, and those of the plain kernel up
    to rounding."""
    from mrlang import _choices, _runtime
    from mrlang._apply import _memref
    from mrlang._linop import resolved

    _runtime.runtime("cpu")
    g = torch.Generator().manual_seed(35)
    shape = (70, 48)  # rows in three groups, the last one shorter

    def real(shape, dtype, device):
        return torch.randn(shape, dtype=dtype, generator=g)

    op = _choices._items(coils, items, rank, shape, False, torch.device("cpu"), real)
    made = _host_line_kernel(op, tmp_path, define=("MRLANG_LINES_LIBRARY",))
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, operands = made
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
    args = []
    for v in map(resolved, operands):
        args += _memref(v) if isinstance(v, torch.Tensor) else [ctypes_int(v)]
    before, seen = torch.get_num_threads(), []
    try:
        for threads in (1, 2, 3, 4, 8, 4, 4):
            torch.set_num_threads(threads)
            y = torch.empty(op.oshape, dtype=torch.complex64)
            if fn(*_memref(x), *args, *_memref(y)) == 0:
                seen.append(y)
    finally:
        torch.set_num_threads(before)
    assert len(seen) >= 4
    assert all(torch.equal(seen[0], y) for y in seen)
    want = op(x)
    assert (seen[0] - want).norm() < 1e-6 * want.norm()


def test_the_cpu_default_in_3d_is_the_convolution_in_panels():
    """In 3-D on the CPU the Toeplitz normal is the zero-filled convolution,
    run by the generated line kernels as panels (lines_cpu_*.so): the same
    operator as the sets and as the gridding, and the fused kernel runs."""
    from mrlang import _runtime

    if _runtime.cpu_lines() is None:
        pytest.skip("lines_cpu_*.so is not built")
    g = torch.Generator().manual_seed(41)
    shape = (10, 12, 14)
    traj = (torch.rand(900, 3, generator=g) - 0.5) * torch.tensor(shape)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    E = mr.Sense(maps, traj=traj)
    N = E.N
    assert "zero-filled" in N.plan() and "1 fused kernel" in N.plan()
    before = _runtime.LINE_CALLS["fused"]
    got = N(x)
    assert _runtime.LINE_CALLS["fused"] == before + 1
    sets = mr.Sense(maps, traj=traj, toeplitz="sets").N(x)
    assert (got - sets).norm() / sets.norm() < 1e-5
    slow = E.H(E(x))
    assert (got - slow).norm() / slow.norm() < 5e-3


def test_compiled_solver_over_the_cpu_line_kernels():
    """The 3-D Toeplitz normal runs through a wrapped kernel on the CPU; the
    compiled loop calls it back instead of asking for its address (found on
    the RTX 4060 with the line kernels forced on)."""
    g = torch.Generator().manual_seed(5)
    n = 12
    maps = torch.randn(3, n, n, n, dtype=torch.complex64, generator=g)
    traj = (torch.rand(4000, 3, generator=g) - 0.5) * n
    x = torch.randn(n, n, n, dtype=torch.complex64, generator=g)
    got, want = (
        mr.cg(mr.Sense(maps, traj=traj, toeplitz=how).N, x, lam=0.1, iters=8)
        for how in (True, "sets")
    )
    assert rel(got, want) < 1e-4


def test_a_mask_beside_the_phases_of_slices_is_seen_as_regular_lines():
    """Slices excited together under a mask of every third line: the mask goes
    into the phases, so that slices and lines fold; one that wants a gradient
    stays, and gets it."""
    from mrlang import _encodings, _lattice

    g = torch.Generator().manual_seed(5)
    y = torch.arange(24)
    maps = torch.randn(3, 4, 24, 20, dtype=torch.complex64, generator=g)
    mask = (y % 3 == 1).float()[:, None].expand(24, 20).contiguous()
    phase = torch.exp(2j * torch.pi * torch.arange(3)[:, None, None] * y[:, None] / 3)
    x = torch.randn(3, 24, 20, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps, mask=mask, slice_phase=phase)
    live = mask.clone().requires_grad_()
    B = mr.Sense(maps, mask=live, slice_phase=phase)
    runs = _lattice._with_bands(A.N._factors())
    assert sum(isinstance(f, tuple) for f, _ in runs) == 2
    assert _encodings._asks_gradient(live) and not _encodings._asks_gradient(mask)
    want = B(x)
    assert rel(A(x), want.detach()) < 1e-6
    assert rel(A.N(x), B.H(want).detach()) < 1e-5
    want.abs().square().sum().backward()
    assert live.grad is not None and live.grad[0].abs().max() == 0
    assert live.grad[1].abs().max() > 0


@pytest.mark.parametrize("splits", [1, 2, 3])
@pytest.mark.parametrize("rank", [0, 3])
def test_zero_filled_normal_a_unit_at_a_time(splits, rank):
    """The generated low-memory schedule: the leading axes split by parity
    (two splits are bartorch's pair of sets, paired.cu), the others
    zero-filled and shared, the function a unit at a time through the
    slots.  Any size and rank; the same answer as the sets."""
    g = torch.Generator().manual_seed(21)
    n = (8, 12, 10)
    basis = torch.randn(rank, 5, generator=g) if rank else None
    lead = (5,) if rank else ()
    scale = torch.tensor(n[::-1], dtype=torch.float32)
    traj = (torch.rand(*lead, 700, 3, generator=g) - 0.5) * scale
    maps = torch.randn(2, *n, dtype=torch.complex64, generator=g)
    x = torch.randn(*((rank,) if rank else ()), *n, dtype=torch.complex64, generator=g)
    want = mr.Sense(maps, traj=traj, basis=basis, toeplitz="sets").N(x)
    E = mr.Sense(maps, traj=traj, basis=basis, toeplitz="lines")
    nufft = next(f for f in E._factors() if isinstance(f, mr.NUFFT))
    nufft._splits = splits
    N = E.N
    plan = N.plan()
    assert f"{2**splits} units" in plan and "host memory" in plan
    for _ in range(2):  # there and back through the slots
        assert rel(N(x), want) < 1e-5


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("schedule", ["lines", "sets"])
def test_a_plan_asked_for_before_the_first_unit_is_there(schedule, rank):
    """What the slot holds until then says nothing of the function: memory that is
    alike along an axis, as fresh memory is, once left a transform out for good."""
    g = torch.Generator().manual_seed(22)
    n = (16, 12, 16)
    basis = torch.randn(rank, 5, generator=g) if rank else None
    scale = torch.tensor(n[::-1], dtype=torch.float32)
    traj = (torch.rand(*((5,) if rank else ()), 700, 3, generator=g) - 0.5) * scale
    maps = torch.randn(2, *n, dtype=torch.complex64, generator=g)
    x = torch.randn(*((rank,) if rank else ()), *n, dtype=torch.complex64, generator=g)

    def made():
        E = mr.Sense(maps, traj=traj, basis=basis, toeplitz=schedule)
        nufft = next(f for f in E._factors() if isinstance(f, mr.NUFFT))
        nufft._splits, nufft._stream_sets = 3, True
        return E.N

    N = made()
    for slot in N._slots():
        slot.zero_()
    assert "host memory" in N.plan()
    assert rel(N(x), made()(x)) < 1e-5


@pytest.mark.parametrize("slab", [1, 2])
@pytest.mark.parametrize("splits", [0, 2])
def test_a_coil_slab_runs_the_whole_operators_kernel(slab, splits):
    """A slab's maps and their adjoint are one slice, so the slab finds the
    fused kernel of the whole operator (found on the RTX: at rank 4 the
    planner took one coil at a time and no kernel matched)."""
    torch.manual_seed(0)
    n = 16
    maps = torch.randn(4, n, n, n, dtype=torch.complex64)
    basis = torch.randn(4, 16)
    traj = (torch.rand(16, 500, 3) - 0.5) * n
    x = torch.randn(4, n, n, n, dtype=torch.complex64)
    ref = mr.Sense(maps, traj=traj, basis=basis, toeplitz="sets").N(x)
    E = mr.Sense(maps, traj=traj, basis=basis, toeplitz="lines")
    nufft = next(f for f in E._factors() if isinstance(f, mr.NUFFT))
    nufft._splits = splits
    N = E.N
    with mr.memory(slab=slab):
        y = N(x)
    assert float((y - ref).norm() / ref.norm()) < 1e-5


@pytest.mark.parametrize(
    "shape, rank, complex_basis",
    [((12, 16, 8), 0, False), ((16, 12), 0, False), ((12, 16, 8), 3, False)]
    + [((12, 16, 8), 3, True), ((16, 12), 2, False)],
)
def test_frequency_sets_made_one_at_a_time(shape, rank, complex_basis):
    """Each set from its own transform at the image's size (bartorch
    ``psf_decomposed``) is the set cut from the doubled grid, which is then
    never made: its gridding workspace was the peak of the whole
    reconstruction on the RTX (5.7 GiB at 192^3, rank 4)."""
    from mrlang import _nufft

    g = torch.Generator().manual_seed(5)
    frames = (5,) if rank else ()
    lead = (rank,) if rank else ()
    basis = None
    if rank:
        kind = torch.complex64 if complex_basis else torch.float32
        basis = torch.randn(rank, 5, dtype=kind, generator=g)
    size = torch.tensor(shape[::-1]).float()
    traj = (torch.rand(*frames, 900, len(shape), generator=g) - 0.5) * size
    w = torch.rand(*frames, 900, generator=g) + 0.5
    x = torch.randn(*lead, *shape, dtype=torch.complex64, generator=g)
    try:
        _nufft.BY_SET, _nufft.PSF_UPSAMPLING = False, 2.0
        for how in ("sets", "lines") if len(shape) == 3 else ("sets",):
            make = lambda how=how: mr.NUFFT(  # noqa: E731
                traj, (*lead, *shape), weights=w, basis=basis, toeplitz=how
            )
            _nufft.BY_SET = False
            old = make().N(x)
            _nufft.BY_SET = True
            # Any number of axes folded: the fine grid halves with each.
            for folds in range(len(shape) + 1):
                _nufft.FOLDS = folds
                F = make()
                assert rel(F.N(x), old) < 1e-5
            assert rel(old, F.H(F(x))) < 5e-3
            # The plan with less upsampling (the CPU's default): the same
            # operator far within the transform's own tolerance.
            _nufft.FOLDS, _nufft.PSF_UPSAMPLING = None, 1.25
            assert rel(make().N(x), old) < 2e-4
            _nufft.PSF_UPSAMPLING = 2.0
    finally:
        _nufft.BY_SET, _nufft.FOLDS = True, None


def test_function_at_the_operators_tolerance_leaves_the_reconstruction():
    """bartorch makes the function at the operator's own tolerance and
    upsampling (psf_conf): the reconstruction is as far from an all-tight
    one as with a tight function, since A^H y is made at that tolerance."""
    from mrlang import _nufft

    g = torch.Generator().manual_seed(11)
    n, rank = 24, 3
    basis = torch.randn(rank, 6, generator=g)
    traj = (torch.rand(6, 2500, 3, generator=g) - 0.5) * n
    maps = torch.randn(3, n, n, n, dtype=torch.complex64, generator=g)
    truth = torch.randn(rank, n, n, n, dtype=torch.complex64, generator=g)

    def solve(function, tolerance):
        _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = function
        E = mr.Sense(maps, traj=traj.clone(), basis=basis, tolerance=tolerance)
        y = mr.Sense(maps, traj=traj, basis=basis, tolerance=1e-6)(truth)
        return mr.cg(E.N, E.H(y), iters=10)

    exact = solve((1e-6, 2.0), 1e-6)
    tight = solve((1e-6, 2.0), 1e-3)
    default = solve((None, None), 1e-3)
    assert rel(default, exact) < 1.5 * rel(tight, exact) + 1e-3


def test_a_tighter_operator_keeps_its_function_at_the_defaults():
    """The function is no tighter than the defaults unless asked: twice
    the time for nothing otherwise (solver thread's sweep, 2026-12-23)."""
    from mrlang import _nufft

    traj = (torch.rand(100, 3) - 0.5) * 8
    was = _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING
    _nufft.PSF_TOLERANCE = _nufft.PSF_UPSAMPLING = None
    try:
        tight = mr.NUFFT(traj, (8, 8, 8), tolerance=1e-5, upsampling=2.0)
        assert _nufft._psf_settings(tight) == (1e-3, 1.25)
        loose = mr.NUFFT(traj, (8, 8, 8), tolerance=1e-2)
        assert _nufft._psf_settings(loose) == (1e-2, 1.25)
        asked = mr.NUFFT(traj, (8, 8, 8), psf_tolerance=1e-5)
        assert _nufft._psf_settings(asked) == (1e-5, 2.0)  # not 1.25 below 1e-4
    finally:
        _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = was


def test_the_line_libraries_are_here():
    """The card libraries of generated kernels ship (two load without a card),
    and the one with cuFFTDx is tried first."""
    from mrlang import _runtime

    if not _runtime.kernel_path("lines_cuda.so").is_file():
        pytest.skip("no card libraries in this build")
    assert _runtime.kernel_path("lines_fast_cuda.so").is_file()
    assert _runtime.kernel_path("callbacks_cuda.so").is_file()
    assert _runtime._passes_libraries() == [_runtime.fast_lines(), _runtime.lines()]


def _as_on_card(
    points, adjoint, batch, image, samples, maps, weights, scale, add, *, layout=None
):
    """``_Points.transform`` made of plain transforms for shared maps."""
    # The bank layouts have their own explicit-sum references in test_nufft_on_host.
    assert layout is None
    w = 1.0 if weights is None else weights
    if adjoint:
        each = torch.empty_like(maps)
        points.run(
            True,
            batch,
            each,
            (samples * (w if weights is None else w.conj())).contiguous(),
        )
        made, to = (each * maps.conj()).sum(0) * scale, image
    else:
        each = torch.empty_like(samples)
        points.run(False, batch, (image * maps).contiguous(), each)
        made, to = each * (w * scale), samples
    to.copy_(to + made if add else made)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("complex_basis", [False, True])
@pytest.mark.parametrize("coils", [1, 3])
def test_fused_coil_transform_with_a_basis(coils, weighted, complex_basis, monkeypatch):
    """The step a card takes for coil maps beside a NUFFT with a basis, here
    over a stand-in for ``transform`` made of plain transforms."""
    from mrlang._nufft import _Points, _SenseNUFFT

    torch.manual_seed(0)
    traj = torch.rand(5, 60, 3) * 8 - 4
    maps = torch.randn(coils, 8, 8, 8, dtype=torch.complex64)
    basis = torch.randn(2, 5, dtype=torch.complex64 if complex_basis else torch.float32)
    weights = torch.rand(5, 60) if weighted else None
    A = mr.Sense(maps, traj=traj, basis=basis, weights=weights)
    nufft, C = A.factors
    cuda = torch.device("cuda")
    steps = (
        _SenseNUFFT.match(C, nufft, cuda),
        _SenseNUFFT.match(nufft.H, C.H, cuda),
    )
    assert all(steps)
    x = torch.randn(A.ishape, dtype=torch.complex64)
    y = torch.randn(A.oshape, dtype=torch.complex64)
    wants = A(x), A.H(y)
    monkeypatch.setattr(_Points, "transform", _as_on_card)
    for step, given, wanted in zip(steps, (x, y), wants, strict=True):
        assert tuple(step.ishape) == tuple(given.shape)
        out = step._apply_native(given)
        assert out.shape == wanted.shape
        assert (out - wanted).norm() < 1e-5 * wanted.norm()
        held = torch.randn_like(out)
        to = held.clone()
        assert step._apply_native(given, to, add=True).data_ptr() == to.data_ptr()
        assert (to - held - wanted).norm() < 1e-5 * wanted.norm()


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("coils, slab", [(5, 1), (4, 2)])
@pytest.mark.parametrize("library", [False, True])
def test_slabs_of_coils_of_a_nufft_add_into_the_answer(
    coils, slab, ranked, library, monkeypatch
):
    """Of the slabs of an adjoint or a normal only the first writes; the others
    are told to add, and only in their last step.  Without the ``library`` the
    transforms are plain ones, as for a card."""
    from mrlang import _apply
    from mrlang._nufft import _Points

    torch.manual_seed(0)
    traj = torch.rand(5, 60, 3) * 8 - 4
    maps = torch.randn(coils, 8, 8, 8, dtype=torch.complex64)
    basis, w = torch.randn(2, 5) if ranked else None, torch.rand(5, 60)
    A = mr.Sense(maps, traj=traj, basis=basis, weights=w, toeplitz=False)
    x = torch.randn(A.ishape, dtype=torch.complex64)
    y = torch.randn(A.oshape, dtype=torch.complex64)
    nufft, C = A.factors
    want = C.H(nufft.H(y)), C.H(nufft.H(nufft(C(x))))
    told, real = [], _Points.transform

    def transform(self, adjoint, *given, **kwargs):
        told.append((adjoint, given[-1]))
        (real if library else _as_on_card)(self, adjoint, *given, **kwargs)

    monkeypatch.setattr(_Points, "transform", transform)
    slabs, rank = coils // slab, 2 if ranked else 1
    for op, given, wanted in ((A.H, y, want[0]), (A.H @ A, x, want[1])):
        for into in (None, torch.full(A.ishape, 3e33, dtype=torch.complex64)):
            told.clear()
            with mr.memory(slab=slab):
                out = _apply._run(op, given, into)
            assert (out - wanted).norm() < 1e-5 * wanted.norm()
            assert into is None or out.data_ptr() == into.data_ptr()
            adds = [add for adjoint, add in told if adjoint]
            assert adds == [k > 0 for k in range(slabs) for _ in range(rank)]
            adds = [add for adjoint, add in told if not adjoint]
            ways = slabs if op is not A.H else 0
            assert adds == [a > 0 for _ in range(ways) for a in range(rank)]


@pytest.mark.parametrize("shape", [(90, 100), (22, 24, 26)])
@pytest.mark.parametrize("weighted", [False, True])
def test_library_applies_maps_weights_and_scale(shape, weighted):
    """The CPU's transform with coil maps against its plain one, over more than
    one block of the products and written to or added."""
    torch.manual_seed(1)
    coils, count = 3, 9000
    traj = (torch.rand(count, len(shape)) - 0.5) * shape[0]
    points = mr.NUFFT(traj, (coils, *shape))._points
    maps = torch.randn(coils, *shape, dtype=torch.complex64)
    weights = torch.randn(count, dtype=torch.complex64) if weighted else None
    x = torch.randn(shape, dtype=torch.complex64)
    y = torch.randn(coils, count, dtype=torch.complex64)
    for adjoint in (False, True):
        for add in (False, True):
            made = []
            for run in (type(points).transform, _as_on_card):
                image, samples = x.clone(), y.clone()
                run(points, adjoint, coils, image, samples, maps, weights, 0.3, add)
                kept, given = (samples, y) if adjoint else (image, x)
                assert torch.equal(kept, given)
                made.append(image if adjoint else samples)
            assert (made[0] - made[1]).norm() < 1e-5 * made[1].norm()


def test_one_coil_as_a_kernel_with_a_basis():
    """The maps' product then has no repeated axes to look for."""
    torch.manual_seed(2)
    kernel = torch.randn(1, 4, 4, dtype=torch.complex64)
    traj = (torch.rand(5, 60, 2) - 0.5) * 16
    given = dict(traj=traj, basis=torch.randn(2, 5), toeplitz=False)
    A = mr.Sense(kernel, (2, 16, 16), kernels=True, **given)
    B = mr.Sense(mr.CoilKernels(kernel, (16, 16)).weights, **given)
    x = torch.randn(A.ishape, dtype=torch.complex64)
    assert (A(x) - B(x)).norm() < 1e-5 * B(x).norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")
@pytest.mark.parametrize("coils", [1, 3])
def test_coil_transform_with_a_basis_on_a_card(coils):
    """Fused there, and the same numbers as on the CPU."""
    torch.manual_seed(0)
    n = 16
    traj = torch.rand(5, 900, 3) * n - n / 2
    maps = torch.randn(coils, n, n, n, dtype=torch.complex64)
    given = dict(basis=torch.randn(2, 5), weights=torch.rand(5, 900))
    settings = dict(tolerance=1e-5, upsampling=2.0)
    A = mr.Sense(maps, traj=traj, **given, **settings)
    given = {k: v.cuda() for k, v in given.items()}
    B = mr.Sense(maps.cuda(), traj=traj.cuda(), **given, **settings)
    assert "coil maps and weights fused" in B.H.plan("cuda")
    x = torch.randn(A.ishape, dtype=torch.complex64)
    y = torch.randn(A.oshape, dtype=torch.complex64)
    assert (B(x.cuda()).cpu() - A(x)).norm() < 1e-4 * A(x).norm()
    assert (B.H(y.cuda()).cpu() - A.H(y)).norm() < 1e-4 * A.H(y).norm()


@pytest.mark.parametrize("kernel", ["adds", "slabs", "another", "elsewhere"])
def test_units_are_summed_whatever_kernel_runs(kernel, monkeypatch):
    """Of units that added into one answer, a later one goes in slabs, or by a kernel
    that writes over the answer, or to an array of its own (random case 724055 on a
    card).
    With a processor's kernels in place of a card's."""
    import dataclasses

    from mrlang import _apply, _runtime, _stream

    monkeypatch.setenv("MRLANG_COMPOSED", "0")  # passes go in no slabs
    g = torch.Generator().manual_seed(5)
    n, rank = 12, 2
    traj = (torch.rand(4, 300, 3, generator=g) - 0.5) * n
    basis = torch.randn(rank, 4, generator=g)
    x = torch.randn(rank, n, n, n, dtype=torch.complex64, generator=g)
    maps = torch.randn(3, n, n, n, dtype=torch.complex64, generator=g)
    A = mr.NUFFT(traj, (3, rank, n, n, n), basis=basis, toeplitz="sets")
    A._stream_sets = True
    N = (A @ mr.Coils(maps, (rank, n, n, n))).N
    assert type(N).__name__ == "_SetWalk" and len(N.makers) == 8
    want = N._apply_native(x)
    N.state[N._adds] = True  # as a card found it before
    keeps, ran = [0], []
    launched, choose = _apply._launched, _stream.choose

    def fake(launch, device, x, out, spend, add):
        if not keeps[0]:
            return launched(launch, device, x, out, spend, add)
        ran.append(kernel)
        y = launched(launch, device, x, None, False, False)
        fused = kernel == "adds" or len(ran) < 3
        _runtime.LINE_CALLS["fused" if fused else "plain"] += 1
        if fused:
            return out.add_(y)
        return out.copy_(y) if kernel == "another" else y

    monkeypatch.setattr(_apply, "_launched", fake)
    monkeypatch.setattr(_runtime, "LINE_CALLS", {"fused": 0, "plain": 0})
    monkeypatch.setattr(_runtime, "tune_lines", lambda keep: keeps.__setitem__(0, keep))
    monkeypatch.setattr(_runtime, "lines_mark", lambda: None)
    monkeypatch.setattr(_runtime, "lines_marked", lambda stream=None: True)
    if kernel == "slabs":

        def in_slabs(*args, **kwargs):
            return dataclasses.replace(choose(*args, **kwargs), slabs=2)

        monkeypatch.setattr(_stream, "choose", in_slabs)
        monkeypatch.setattr(_stream, "run", lambda *a: None)  # its slabs: elsewhere
    into = torch.full_like(x, 7)
    got = N._apply_native(x, into)
    assert (got - want).norm() < 1e-6 * want.norm()
    assert len(ran) == {"adds": 7, "slabs": 0}.get(kernel, 3)
    assert N.state[N._adds] == (kernel in ("adds", "slabs"))
    assert (N._apply_native(x) - want).norm() < 1e-6 * want.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA card")
@pytest.mark.parametrize("splits", [1, 2, 3])
def test_units_add_into_one_answer_on_a_card(splits):
    """The units of the zero-filled convolution after the first add into
    its answer; the result is the sets', application after application."""
    from mrlang import _runtime

    g = torch.Generator().manual_seed(5)
    n, rank = 32, 3
    basis = torch.randn(rank, 5, generator=g).cuda()
    traj = ((torch.rand(5, 4000, 3, generator=g) - 0.5) * n).cuda()
    maps = torch.randn(3, n, n, n, dtype=torch.complex64, generator=g).cuda()
    x = torch.randn(rank, n, n, n, dtype=torch.complex64, generator=g).cuda()
    want = mr.Sense(maps, traj=traj, basis=basis, toeplitz="sets").N(x)
    E = mr.Sense(maps, traj=traj.clone(), basis=basis, toeplitz="lines")
    nufft = next(f for f in E._factors() if isinstance(f, mr.NUFFT))
    nufft._splits = splits
    was = dict(_runtime.LINE_CALLS)
    for _ in range(3):
        got = E.N(x)
        assert (got - want).norm() <= 5e-3 * want.norm()
    assert _runtime.LINE_CALLS["plain"] == was["plain"]
    if splits:
        # Every coil in one call, so that a unit is one kernel and adds.
        assert any(k.startswith("adds") and v for k, v in E.N.state.items())


@pytest.mark.parametrize("spatial", [(12, 16), (8, 10, 12)])
def test_cartesian_items_through_one_coil_loop(spatial, monkeypatch):
    """A mask per item and no basis (cine, phases, contrasts): the items are
    an axis of one operator and its normal is one kernel, with the answers
    of an operator per item."""
    from mrlang import _encodings

    g = torch.Generator().manual_seed(31)
    maps = torch.randn(3, *spatial, dtype=torch.complex64, generator=g)
    mask = (torch.rand(4, 2, *spatial, generator=g) < 0.4).float()
    x = torch.randn(4, 2, *spatial, dtype=torch.complex64, generator=g)
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", True)
    E = mr.Sense(maps, mask=mask, basis=(None, None))
    monkeypatch.setattr(_encodings, "_ITEMS_TOGETHER", False)
    each = mr.Sense(maps, mask=mask, basis=(None, None))
    assert "1 fused kernel" in E.N.plan("cpu").splitlines()[0]
    assert E.oshape == each.oshape
    y = each(x)
    assert (E(x) - y).norm() <= 1e-6 * y.norm()
    assert (E.H(y) - each.H(y)).norm() <= 1e-6 * each.H(y).norm()
    assert (E.N(x) - each.N(x)).norm() <= 1e-6 * each.N(x).norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA card")
def test_the_generated_shared_form_is_the_default_on_a_card():
    """3-D, a real subspace basis, memory to spare: the convolution on the
    zero-filled grid, written by the compiler; within a budget its function
    does not fit, bartorch's pair kernels or the streamed sets."""
    g = torch.Generator().manual_seed(37)
    n, rank = 32, 4
    basis = torch.randn(rank, 6, generator=g).cuda()
    traj = ((torch.rand(6, 3000, 3, generator=g) - 0.5) * n).cuda()
    maps = torch.randn(2, n, n, n, dtype=torch.complex64, generator=g).cuda()
    x = torch.randn(rank, n, n, n, dtype=torch.complex64, generator=g).cuda()
    E = mr.Sense(maps, traj=traj, basis=basis)
    assert "convolution on the grid zero-filled" in E.N.plan("cuda")
    want = mr.Sense(maps, traj=traj.clone(), basis=basis, toeplitz="sets").N(x)
    assert (E.N(x) - want).norm() <= 5e-3 * want.norm()
    with mr.memory(budget="4M"):
        lean = mr.Sense(maps, traj=traj.clone(), basis=basis)
        assert "convolution on the grid zero-filled" not in lean.N.plan("cuda")


@pytest.mark.parametrize("lead", [(3,), (2, 2)])
def test_operators_broadcast_over_leading_axes(lead):
    """An input with axes in front of the operator's own is a batch, as for
    PyTorch's layers: every entry through the kernels of one entry, forward,
    adjoint, normal and in a gradient."""
    g = torch.Generator().manual_seed(5)

    def c(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    space = (4, 12, 20)
    mask = (torch.rand(space, generator=g) < 0.4).float()
    traj = (torch.rand(200, 3, generator=g) - 0.5) * torch.tensor(space)
    maps = c(3, *space)
    for E in (mr.Sense(maps, mask=mask), mr.Sense(maps, traj=traj)):
        for op in (E, E.H, E.N):
            x = c(*lead, *op.ishape)
            each = torch.stack([op(v) for v in x.reshape(-1, *op.ishape)])
            for _ in range(2):  # the second time by the short way
                y = op(x)
                assert y.shape == (*lead, *op.oshape)
                assert torch.allclose(y.reshape(each.shape), each, atol=1e-4)
        x = c(*lead, *E.ishape).requires_grad_()
        (E(x).abs() ** 2).sum().backward()
        assert torch.allclose(x.grad, 2 * E.N(x.detach()), atol=1e-2, rtol=1e-3)
    with pytest.raises(ValueError):
        E(c(3, 5, 12, 20))
    live = maps.clone().requires_grad_()
    (mr.Sense(live, mask=mask)(c(*lead, *space)).abs() ** 2).sum().backward()
    assert live.grad.shape == maps.shape


def test_a_new_name_for_the_axes_is_no_copy():
    """A layout change that leaves the entries where they are takes no memory
    and no step, and what comes out is still nobody else's."""
    from mrlang._native import Pool, Program
    from mrlang._shape import Permute, Reshape

    g = torch.Generator().manual_seed(4)
    maps = torch.randn(3, 16, 20, dtype=torch.complex64, generator=g)
    mask = (torch.rand(2, 3, 16, 20, generator=g) < 0.5).float()
    A = mr.Sense(maps, mask=mask, basis=(None, None))
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    kept = x.clone()
    y = A.N(x)
    assert (y - A.H(A(x))).norm() < 1e-5 * y.norm()
    assert "a copy" not in A.N.plan()
    pool = Pool([x, torch.empty_like(x)])
    program = Program(A.N, pool)
    assert len(program.steps) == 1 and program.native and len(pool.buffers) == 2
    # In place on what a view shows would write to the caller's array.
    R = Reshape((40, 48), x.shape)
    for op in (
        R,
        2.0 * R,
        Permute((40, 1, 48), (1, 0, 2)) @ Reshape((40, 1, 48), x.shape),
    ):
        z = op(x)
        assert z.data_ptr() != x.data_ptr() and torch.equal(x, kept)
        z.zero_()
        assert torch.equal(x, kept)
    assert Permute((4, 1, 5), (1, 0, 2))._view and not Permute((4, 5), (1, 0))._view
    want = mr.cg(A.N, y, iters=6, lam=0.1)
    N = A.N
    again = mr.cg(lambda v: N(v), y, iters=6, lam=0.1)
    assert (want - again).norm() < 1e-5 * again.norm()


@pytest.mark.parametrize(
    "kind",
    ["cine", "cine basis", "grid basis", "slices", "segments", "wave", "wave basis"]
    + ["wave segments"],
)
@pytest.mark.parametrize("spatial", [(16, 20), (8, 12, 16)])
def test_every_encoding_takes_maps_in_half_precision(kind, spatial):
    """Half the memory for the coil maps, still one kernel (none missing from
    the catalog), and the answer to the precision of bfloat16."""
    g = torch.Generator().manual_seed(8)

    def c(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    def pattern(*shape):
        return (torch.rand(*shape, generator=g) < 0.5).float()

    maps, B, nx = c(3, *spatial), torch.randn(3, 5, generator=g), spatial[-1]
    if kind == "cine":
        given = dict(mask=pattern(2, *spatial), basis=(None,))
    elif kind == "cine basis":
        given = dict(mask=pattern(2, 5, *spatial), basis=(None, B))
    elif kind == "grid basis":
        at = [torch.randint(0, n, (5, 60), generator=g) for n in spatial]
        given = dict(positions=torch.stack(at, -1), basis=B)
    elif kind == "slices":
        maps = c(2, 3, *spatial)
        given = dict(mask=pattern(*spatial), sets=True, slice_phase=c(2, *spatial))
    else:
        given = dict(mask=pattern(*spatial))
    if kind.startswith("wave"):
        frames = (5,) if "basis" in kind else ()
        lines = pattern(*frames, *spatial[:-1], 1)
        given = dict(mask=lines.expand(*lines.shape[:-1], 3 * nx).contiguous())
        if frames:
            given["basis"] = B
        given["psf"] = mr.wave_psf(3 * nx, spatial[:-1], 4.0, 18000.0, 4, 5.0, 0.1)
    b, coefficients = c(3, 3 * nx if "wave" in kind else nx), c(3, *spatial)

    def encoding(storage):
        if kind.startswith("wave"):
            E = mr.Wave(maps, 3 * nx, storage=storage, **given)
        else:
            E = mr.Sense(maps, storage=storage, **given)
        if "segments" in kind:
            E = mr.Segmented(E, b, coefficients, form="basis")
        return E

    E, half = encoding(None), encoding(torch.bfloat16)
    x = c(*E.ishape)
    y, z = _plainly(E.N, x), _plainly(half.N, x)
    assert 0 < (y - z).norm() < 1e-2 * y.norm()
    assert E.N.plan().split(" on ")[0] == half.N.plan().split(" on ")[0]
    k = E(x)
    assert (k - half(x)).norm() < 1e-2 * k.norm()
    assert (E.H(k) - half.H(k)).norm() < 1e-2 * E.H(k).norm()


@pytest.mark.parametrize("real", [True, False])
def test_the_function_of_gridded_samples_is_summed_where_they_lie(real, monkeypatch):
    """Through the compiled scatter and without it, with padding, the first
    place of the grid sampled, and the positions given back."""
    from mrlang import _runtime

    g = torch.Generator().manual_seed(5)
    spatial, frames = (12, 10, 8), 9
    pos = torch.stack([torch.randint(0, n, (frames, 40), generator=g) for n in spatial])
    pos = pos.movedim(0, -1)
    pos[:, -3:], pos[:, 0] = -1, 0
    B = torch.randn(3, frames, generator=g).to(torch.complex64)
    if not real:
        B = B * torch.exp(1j * torch.randn(3, frames, generator=g))
    w = torch.rand(frames, 40, generator=g)

    def make():
        shape = (2, 3, *spatial)
        return mr.Sampled(pos, shape, ndim=3, weights=w, basis=B)

    A = make()
    assert torch.equal(A.positions, pos)
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    want = A.H(A(x))
    torch.testing.assert_close(A.N(x), want)
    monkeypatch.setattr(_runtime, "sampled_library", lambda kind: None)
    plain = make()
    torch.testing.assert_close(plain.H(plain(x)), want)
    torch.testing.assert_close(plain.N(x), want)


@pytest.mark.parametrize("basis", [False, True])
def test_samples_given_by_their_flat_places(basis):
    """As a gridding kernel writes them: 32 bits, any number of sample axes,
    kept without a copy, and coils as kernels."""
    g = torch.Generator().manual_seed(6)
    spatial, lead = (12, 10, 8), (5,) if basis else ()
    pos = torch.stack(
        [torch.randint(0, n, (*lead, 6, 7), generator=g) for n in spatial], -1
    )
    pos[..., -1, :] = -1
    z, y, x = pos.unbind(-1)
    places = torch.where(z < 0, -1, (z * 10 + y) * 8 + x).to(torch.int32)
    w = torch.rand(places.shape, generator=g)
    k = torch.randn(3, 5, 5, 5, dtype=torch.complex64, generator=g)
    B = torch.randn(2, 5, generator=g).to(torch.complex64) if basis else None
    image = (2, *spatial) if basis else spatial
    A = mr.Sense(k, image, places=places, weights=w, basis=B, kernels=True)
    flat = {"weights": w.flatten(-2), "basis": B, "kernels": True}
    C = mr.Sense(k, image, positions=pos.flatten(-3, -2), **flat)
    S = next(f for f in A._factors() if isinstance(f, mr.Sampled))
    assert S._table[0].data_ptr() == places.data_ptr()
    assert torch.equal(S.positions, pos)
    v = torch.randn(image, dtype=torch.complex64, generator=g)
    assert A.oshape == (3, *lead, 6, 7)
    torch.testing.assert_close(A(v).flatten(-2), C(v))
    torch.testing.assert_close(A.H(A(v)), C.H(C(v)))
    torch.testing.assert_close(A.N(v), C.N(v))
    with pytest.raises(ValueError, match="outside the grid"):
        mr.Sense(k, image, places=places + 960, basis=B, kernels=True)


@pytest.mark.parametrize("shots", (32, 20))
@pytest.mark.parametrize("form", ("basis", "auto"))
def test_segments_of_a_readout_go_along_its_samples(shots, form):
    """Weights of one readout, of 32 samples: with 32 shots they fit the shots
    as well, and were applied to these; with 20 the basis was not taken."""
    g = torch.Generator().manual_seed(0)
    rand = lambda *s: torch.randn(*s, dtype=torch.complex64, generator=g)  # noqa: E731
    traj = (torch.rand(shots, 32, 2, generator=g) - 0.5) * 14
    A = mr.Sense(rand(4, 16, 16), traj=traj)
    b, c, x = rand(3, 32), rand(3, 16, 16), rand(16, 16)
    wanted = sum(b[s] * A(c[s] * x) for s in range(3))
    S = mr.Segmented(A, b, c, form=form)
    assert form == "auto" or any(
        getattr(f, "basis", None) is not None for f in S._factors()
    )
    torch.testing.assert_close(S(x), wanted, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("form", ("basis", "auto", "chains"))
@pytest.mark.parametrize("along", ("mask", "traj"))
def test_one_segment_is_weighted_as_several_are(along, form):
    """The weights of a lone segment were applied twice and the mask left out."""
    g = torch.Generator().manual_seed(0)
    rand = lambda *s: torch.randn(*s, dtype=torch.complex64, generator=g)  # noqa: E731
    n = 8, 10
    where = {
        "mask": (torch.rand(n, generator=g) < 0.6).float(),
        "traj": (torch.rand(6, 10, 2, generator=g) - 0.5) * 6,
    }
    A = mr.Sense(rand(3, *n), **{along: where[along]})
    for count in (1, 2):
        b, c, x = rand(count, 10), rand(count, *n), rand(*n)
        wanted = sum(b[s] * A(c[s] * x) for s in range(count))
        S = mr.Segmented(A, b, c, form=form)
        torch.testing.assert_close(S(x), wanted, rtol=1e-4, atol=1e-4)
        both = S.H(S(x))
        assert (S.N(x) - both).norm() < 5e-3 * both.norm()


@pytest.mark.parametrize("shots", (32, 20))
def test_off_resonance_goes_along_the_readout(shots):
    """Against the exact matrix, with as many shots as samples in one and not."""
    n = 16
    g = torch.Generator().manual_seed(0)
    rand = lambda *s: torch.randn(*s, dtype=torch.complex64, generator=g)  # noqa: E731
    traj, field = (torch.rand(shots, 32, 2, generator=g) - 0.5) * 14, rand(
        n, n
    ).real * 30
    time, maps, x = torch.linspace(0, 8e-3, 32), rand(4, n, n), rand(n, n)
    turns = 2j * math.pi * time.double()[:, None] * field.reshape(-1).double()
    U, s, V = torch.linalg.svd(torch.exp(turns), full_matrices=False)
    b = (U[:, :8] * s[:8]).T.to(torch.complex64).contiguous()
    c = V[:8].reshape(8, n, n).to(torch.complex64)
    A = mr.FieldCorrected(mr.Sense(maps, traj=traj), field, time, coefficients=(b, c))
    r = torch.arange(n) - n // 2
    at = torch.stack(torch.meshgrid(r, r, indexing="ij"), -1).reshape(-1, 2).flip(-1)
    phase = -2j * math.pi * (traj.reshape(-1, 2).double() @ at.T.double()) / n
    exact = torch.exp(phase + turns.repeat(shots, 1)) / n
    y = (exact @ (maps * x).reshape(4, -1).T.to(torch.complex128)).T.reshape(
        4, shots, 32
    )
    assert (A(x) - y).norm() < 5e-3 * y.norm()


def test_maps_in_double_and_an_image_in_single_are_told_apart(monkeypatch):
    monkeypatch.setenv("MRLANG_JIT", "0")
    maps = torch.randn(3, 8, 8, dtype=torch.complex128)
    A = mr.Sense(maps, mask=torch.ones(8, 8))
    for op in (A, A.H, A.N):
        with pytest.raises(mr.MissingKernel, match="maps.to"):
            op(torch.ones(op.ishape, dtype=torch.complex64))


@pytest.mark.parametrize("way", ["there", "back", "normal"])
@pytest.mark.parametrize("threads", [1, 4])
def test_coils_of_rows_within_a_budget(way, threads, tmp_path, monkeypatch):
    """A transform along one axis alone has passes and no kernel of its own, which
    the trial of the ways through it has to know."""
    from mrlang import _wisdom

    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    shape, g = (8, 64, 32), torch.Generator().manual_seed(8)
    noise = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    acquired = mr.Diagonal((torch.rand(32, generator=g) < 0.5).float(), shape)
    A = acquired @ mr.FFT(shape, (2,)) @ mr.Coils(noise(*shape), shape[1:])
    op = {"there": A, "back": A.H, "normal": A.H @ A}[way]
    x = noise(*op.ishape)
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        want = op(x)
        with mr.memory(budget=3 * 64 * 32 * 8):
            got = op(x)
    finally:
        torch.set_num_threads(before)
    assert (got - want).norm() < 1e-6 * want.norm()


def test_operators_that_a_solve_drops_leave_no_plan_behind():
    """A solve plans the slabs of each operator once.  An operator made in it may lie
    where one that was dropped lay before: ten images went by the plan of two, and eight
    of them kept what the memory held."""
    from mrlang import _apply, _stream

    g = torch.Generator().manual_seed(3)
    x = torch.randn(10, 8, 6, dtype=torch.complex64, generator=g)
    with mr.memory(budget=1), _stream.reserve(x, 4):
        for k in range(40):
            some = x[: 2 if k % 2 else 10]
            y = torch.full_like(some, torch.nan)
            _stream.run(mr.Roll(some.shape, 3, 1), some, _apply._run, y)
            assert torch.equal(y, some.roll(3, 1)), (k, len(some))


def test_a_plan_for_a_card_names_which(monkeypatch):
    """A trial on the way starts kernels, which need the card's number."""
    from mrlang import _apply

    asked = []
    monkeypatch.setattr(_apply, "describe", lambda op, at: asked.append(at) or "")
    F = mr.FFT((8, 8), axes=(0, 1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    for device in ("cuda", "cuda:0", "cpu"):
        F.plan(device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    F.plan("cuda")
    assert list(map(str, asked)) == ["cuda:1", "cuda:0", "cpu", "cuda"]
