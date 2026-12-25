"""The function of samples off the grid, kept on every line only from the first
to the last entry they reach (``compress_psf`` of bartorch, by lines)."""

import mrlang as mr
import pytest
import torch
from mrlang._linop import Pad, keep_runs, run_places
from test_columns_on_host import WAYS
from test_frontend import _against_the_plain_way, _host_line_kernel


def _runs(shape, g):
    """A run for every line of a grid: whole ones, none at all, and some that go
    past the end."""
    n = shape[-1]
    first = torch.randint(0, n, shape[:-1], generator=g)
    length = torch.randint(0, n + 1, shape[:-1], generator=g)
    length[0], length[1, 0], length[1, 1] = 0, n, 1
    inside = (torch.arange(n) - first[..., None]) % n < length[..., None]
    return run_places(first, length), inside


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
