"""The shared C++ arithmetic and memory guards of a dense pass boundary."""

import pathlib
import shutil
import subprocess

import pytest


def test_dense_line_boundary(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs C++")
    here = pathlib.Path(__file__).resolve().parent
    executable = tmp_path / "line_boundary"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            f"-I{here.parents[1] / 'runtime'}",
            str(here / "line_boundary.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)


def test_dense_boundary_catalog_includes_normal(monkeypatch):
    """The catalog must publish both ends of a chain, not only A and A.H."""
    import itertools

    import mrlang as mr
    import torch
    from mrlang._linop import form

    root = pathlib.Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "tools"))
    import build_kernels

    forms = set(build_kernels.both_parities(build_kernels.catalog()))
    g = torch.Generator().manual_seed(930240)
    for ndim, centred in itertools.product((2, 3), (True, False)):
        shape = (8,) * ndim
        over = (*shape[:-1], 12)
        maps = torch.randn(2, 3, *shape, dtype=torch.complex64, generator=g)
        psf = torch.randn(over, dtype=torch.complex64, generator=g)
        mask = (torch.rand(over, generator=g) > 0.3).float()
        A = mr.Wave(maps, over[-1], psf, mask=mask, sets=True, centred=centred)
        for op, even in itertools.product((A, A.H, A.N), (True, False)):
            text = form(op, even=even)[0]
            assert (text, even) in forms, (ndim, centred, op, even)


@pytest.mark.parametrize("where", ["processor", "card"])
@pytest.mark.parametrize("way", ["there", "back", "both"])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("centred", [True, False])
def test_generated_dense_boundary(tmp_path, where, way, ndim, centred):
    """Wave's dense map-set boundary is a contraction, not a coil image bank."""
    import mrlang as mr
    import torch
    from mrlang._apply import _memref, form
    from mrlang._linop import resolved
    from test_frontend import ctypes_int
    from test_lined_on_host import kernel

    def case(seed):
        rng = torch.Generator().manual_seed(seed)
        shape = (8,) * (ndim - 1) + (8 + 4 * (seed % 2),)
        over = (*shape[:-1], shape[-1] + 4)
        coils, sets = 3 + seed % 3, 2 + seed % 2

        def sample(*size):
            return torch.randn(*size, dtype=torch.complex64, generator=rng)

        maps = sample(coils, sets, *shape)
        psf = sample(*over)
        mask = (torch.rand(over, generator=rng) > 0.35).float()
        A = mr.Wave(
            maps.transpose(0, 1),
            over[-1],
            psf,
            mask=mask,
            sets=True,
            centred=centred,
        )
        op = {"there": A, "back": A.H, "both": A.N}[way]
        lo = over[-1] // 2 - shape[-1] // 2
        hi = over[-1] - shape[-1] - lo
        phase = tuple(range(1, ndim))

        def transform(v, axes, inverse=False):
            if centred:
                v = torch.fft.ifftshift(v, dim=axes)
            f = torch.fft.ifftn if inverse else torch.fft.fftn
            v = f(v, dim=axes, norm="ortho")
            return torch.fft.fftshift(v, dim=axes) if centred else v

        def there(x):
            v = torch.einsum("cs...,s...->c...", maps.cdouble(), x.cdouble())
            v = torch.nn.functional.pad(v, (lo, hi))
            v = transform(v, (-1,)) * psf.cdouble()
            return transform(v, phase) * mask

        def back(y):
            v = transform(y.cdouble() * mask, phase, inverse=True)
            v = transform(v * psf.cdouble().conj(), (-1,), inverse=True)
            v = v[..., lo : lo + shape[-1]]
            return torch.einsum("cs...,c...->s...", maps.cdouble().conj(), v)

        x, y = sample(*A.ishape), sample(*A.oshape)
        given = y if way == "back" else x
        want = {"there": there, "back": back, "both": lambda v: back(there(v))}[way](
            given
        )
        return op, given, want

    fn = None
    # Disjoint fresh seeds for each contraction/shape/centering combination;
    # processor and simulated card see the same inputs for paired checks.
    case_id = ("there", "back", "both").index(way) * 4 + (ndim - 2) * 2 + centred
    first = 930000 + 20 * case_id
    for seed in range(first, first + 20):
        op, given, want = case(seed)
        fn = fn or kernel(op, tmp_path, where)
        if fn is None:
            pytest.skip("needs mrlang-opt and the host C++ compiler")
        weights = form(op, device=torch.device("cuda"), dtype=torch.complex64)[1]
        weights = list(map(resolved, weights))
        args = []
        for w in weights:
            args += _memref(w) if isinstance(w, torch.Tensor) else [ctypes_int(w)]
        out = torch.full(op.oshape, 7 + 0j)
        assert fn(*_memref(given), *args, *_memref(out)) == 0, seed
        assert float((out.cdouble() - want).norm() / want.norm()) < 2e-5
        if way == "both":
            # Decline before the first write: an intermediate row may not
            # overwrite a source needed by a later row.
            saved = given.clone()
            assert fn(*_memref(given), *args, *_memref(given)) == 1, seed
            assert torch.equal(given, saved)
