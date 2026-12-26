"""The function of samples off the grid, kept on every line only from the first
to the last entry they reach (``compress_psf`` of bartorch, by lines)."""

import math
import pathlib
import warnings

import mrlang as mr
import pytest
import torch
from mrlang._linop import Pad, keep_runs, run_places
from test_columns_on_host import WAYS
from test_frontend import _against_the_plain_way, _host_line_kernel


COMPILER = pathlib.Path(__file__).parents[2] / "build/compiler/mrlang-opt"


@pytest.fixture(autouse=True)
def compiled_here(monkeypatch):
    """The libraries that are shipped may be older than these forms."""
    if COMPILER.exists():
        monkeypatch.setenv("MRLANG_JIT", "1")


def _runs(shape, g):
    """A run for every line of a grid: whole ones, none at all, and some that go
    past the end."""
    n = shape[-1]
    first = torch.randint(0, n, shape[:-1], generator=g)
    length = torch.randint(0, n + 1, shape[:-1], generator=g)
    length[0], length[1, 0], length[1, 1] = 0, n, 1
    inside = (torch.arange(n) - first[..., None]) % n < length[..., None]
    return run_places(first, length), inside


@pytest.mark.skipif(not COMPILER.exists(), reason="shipped inside line kernels only")
@pytest.mark.parametrize("coils", [0, 2])
@pytest.mark.parametrize("kind", ["real", "bfloat16", "complex"])
def test_a_matrix_kept_as_runs_is_the_matrix_with_zeros(coils, kind):
    g = torch.Generator().manual_seed(2)
    count, big = 3, (6, 8, 10)
    entries = count * (count + 1) // 2
    dtype = torch.complex64 if kind == "complex" else torch.float32
    T = torch.randn(entries, *big, dtype=dtype, generator=g)
    places, inside = _runs(big, g)
    lead = (coils,) if coils else ()
    how = dict(axis=len(lead), packed=True)
    how["storage"] = torch.bfloat16 if kind == "bfloat16" else None
    kept = keep_runs(T, places)
    assert kept.shape == (entries, int(inside.sum()))
    K = mr.Mix(kept, (*lead, count, *big), places=places, runs=True, **how)
    want = mr.Mix(T * inside, (*lead, count, *big), **how)
    x = torch.randn(K.ishape, dtype=torch.complex64, generator=g)
    assert torch.equal(K(x), want(x))


@pytest.mark.parametrize("coils", [0, 2])
@pytest.mark.parametrize("kind", ["real", "bfloat16", "complex"])
@pytest.mark.parametrize("split", [False, True], ids=["whole", "unit"])
@pytest.mark.parametrize("way", WAYS)
def test_generated_line_kernels_read_runs(coils, kind, split, way, tmp_path):
    """The zero-filled subspace normal: lines with nothing are left out."""
    g = torch.Generator().manual_seed(6)
    count, shape = 4 if coils else 3, (8, 10, 12)
    big = (8 if split else 16, 20, 24)
    lead = (coils,) if coils else ()
    full = (*lead, count, *big)
    Z = Pad((*lead, count, *shape), full, corner=True)
    F = mr.FFT(full, axes=tuple(range(len(full) - 3, len(full))), centred=False)
    dtype = torch.complex64 if kind == "complex" else torch.float32
    T = torch.randn(count * (count + 1) // 2, *big, dtype=dtype, generator=g)
    if kind == "complex":
        for j in range(count):  # a Hermitian matrix has a real diagonal
            T[j + j * (j + 1) // 2].imag = 0
    places, _ = _runs(big, g)
    K = mr.Mix(
        keep_runs(T, places),
        full,
        axis=len(lead),
        packed=True,
        storage=torch.bfloat16 if kind == "bfloat16" else None,
        places=places,
        runs=True,
    )
    op = Z.H @ F.H @ K @ F @ Z
    image = (count, *shape)
    if coils:
        maps = torch.randn(coils, 1, *shape, dtype=torch.complex64, generator=g)
        C = mr.Coils(maps, image)
        op = C.H @ op @ C
    made = _host_line_kernel(op, tmp_path, *WAYS[way])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    _against_the_plain_way(op, made, image, g)


def _spokes(n, frames, spokes):
    """Radial samples through a volume, each frame with spokes of its own."""
    i = torch.arange(frames * spokes) + 0.5
    z, a = 1 - 2 * i / len(i), i * math.pi * (1 + math.sqrt(5))
    r = (1 - z**2).sqrt()
    d = torch.stack([r * a.cos(), r * a.sin(), z], -1) * torch.tensor(n[::-1])
    along = (torch.arange(2 * max(n)) - max(n)) / (2 * max(n))
    return (d[:, None] * along[:, None]).reshape(frames, -1, 3)


@pytest.mark.parametrize("splits", [0, 1, 2])
def test_the_function_kept_where_the_samples_reach(splits, monkeypatch):
    """Close to the whole one, and off by about what the plan says."""
    from mrlang import _nufft

    n, frames, g = (24, 28, 32), 6, torch.Generator().manual_seed(1)
    B = torch.linalg.qr(torch.randn(frames, 3, generator=g))[0].T.contiguous()
    traj = _spokes(n, frames, 60)
    x = torch.randn(3, *n, dtype=torch.complex64, generator=g)
    monkeypatch.setattr(_nufft, "REACH", 2.0)  # a small grid is all edge
    made = {}
    for compress in (None, True):
        how = dict(basis=B, toeplitz="lines", storage=torch.bfloat16)
        A = mr.NUFFT(traj, x.shape, compress=compress, **how)
        A._splits = splits
        made[compress] = A.N
    whole, cut = made[None], made[True]
    said = cut.plan()
    assert "of the function is kept" in said and "kept" not in whole.plan()
    percent = float(said.split("what is left out has ")[1].split(" %")[0])
    off = float((cut(x) - whole(x)).norm() / whole(x).norm())
    assert 0 < off < 0.011 * percent < 0.05
    # An image that does not fill the field of view.
    inside = torch.zeros_like(x)
    inside[:, 6:-6, 6:-6, 6:-6] = 1
    smooth = torch.nn.functional.avg_pool3d(inside.real, 5, 1, 2).to(x.dtype)
    assert float((cut(smooth) - whole(smooth)).norm() / whole(smooth).norm()) < 1e-3


def test_a_schedule_counts_the_part_that_is_kept():
    from mrlang import _choices, _schedules

    m = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    n, long = (256,) * 3, (512,) * 3
    whole, cut = (
        {
            (s.name, s.splits, s.slots): s
            for s in _schedules.found(m, 6, 4, n, long, storage=2, kept=k)
        }
        for k in (1.0, 0.6)
    )
    for key, s in whole.items():
        other = cut[key]
        if key[0] != "lines" or key[1] == 3:
            assert other == s
        else:
            assert other.held < s.held and other.seconds < s.seconds
    one = 2 * 10 * 512**3
    assert whole["lines", 0, 0].held - cut["lines", 0, 0].held == pytest.approx(
        0.4 * one, rel=1e-3
    )


def test_samples_that_miss_part_of_k_space_are_named():
    n = (32, 32, 32)
    traj = _spokes(n, 6, 60)
    B = torch.randn(3, 6)
    how = dict(toeplitz="lines", storage=torch.bfloat16, compress=True)
    half = traj.reshape(6, 60, -1, 3)[:, :, :32].clone()
    half[..., 2].abs_()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mr.NUFFT(traj, (3, *n), basis=B, **how).N is not None
    with pytest.warns(UserWarning, match="can diverge"):
        mr.NUFFT(half.reshape(6, -1, 3).contiguous(), (3, *n), basis=B, **how).N.plan()
