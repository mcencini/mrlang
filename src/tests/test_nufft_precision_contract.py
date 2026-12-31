"""The native NUFFT's fixed-precision buffers do not follow torch defaults."""

import ctypes
from contextlib import nullcontext
from types import SimpleNamespace

import mrlang as mr
import pytest
import torch
from mrlang import _nufft


def test_gridded_kernel_lines_are_host_float32(monkeypatch):
    # The CUDA API writes float values into a host pointer, not a torch tensor.
    # Exercise the actual frontend and ABI shape, independent of any card.
    spatial = (8, 10, 12)
    fine = (12, 16, 20)
    calls = []

    def grid(handle, size):
        size[:] = fine
        return 1

    def kernel(handle, d, at):
        calls.append(d)
        count = spatial[2 - d] // 2 + 1
        out = (ctypes.c_float * count).from_address(at.value)
        out[:] = [d + i / 4 for i in range(count)]
        return 0

    points = SimpleNamespace(
        kind="cuda",
        device=torch.device("cpu"),
        given=(None, spatial, 1e-4, 1.25),
        framed=None,
        handle=1,
        lib=SimpleNamespace(
            mrlang_cuda_nufft_plan=lambda *_: 1,
            mrlang_cuda_nufft_grid=grid,
            mrlang_cuda_nufft_kernel=kernel,
        ),
    )
    points._framed = lambda: _nufft._Points._framed(points)
    monkeypatch.setattr(_nufft, "_LINES", {})
    monkeypatch.setattr(_nufft, "gridded_takes", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    empty = torch.empty

    def host_float(*args, **kwargs):
        line = empty(*args, **kwargs)
        # Fail before the raw native write if the allocation is incorrect.
        assert line.device.type == "cpu"
        assert line.dtype == torch.float32
        return line

    monkeypatch.setattr(torch, "empty", host_float)
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.device("meta"):
            size, lines = _nufft._Points.grid(points)
            points.framed = None
            assert _nufft._Points.grid(points)[1] is lines
    finally:
        torch.set_default_dtype(default)

    assert size == fine
    assert calls == [2, 1, 0]  # No native work on a cache hit.
    for axis, line in enumerate(lines):
        expected = [2 - axis + i / 4 for i in range(spatial[axis] // 2 + 1)]
        assert line.tolist() == expected


def test_unweighted_toeplitz_entries_are_complex64():
    # Inspect the energy constructed in the actual method before any native
    # code is called; the unweighted and explicitly weighted paths must agree.
    op = SimpleNamespace(
        spatial=(4, 6),
        _scale=0.25,
        weights=None,
        _points=SimpleNamespace(count=7),
        traj=SimpleNamespace(device=torch.device("cpu")),
        _part=None,
        _whole_axes=lambda: (False, False),
        _scheduled=lambda: SimpleNamespace(name="lines"),
        _zero_filled=lambda points, energy, big, whole: energy,
    )
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        energy = _nufft.NUFFT._toeplitz_made(op)
        ((weights, _),) = _nufft._entries(None, energy)
    finally:
        torch.set_default_dtype(default)
    assert energy.dtype == torch.float32
    assert weights.dtype == torch.complex64
    assert weights.tolist() == [0.0625 + 0j] * 7


@pytest.mark.parametrize("schedule", ["grid", "sets"])
def test_unweighted_toeplitz_is_independent_of_default_dtype(schedule):
    spatial = (12, 10)
    rng = torch.Generator().manual_seed(7)
    traj = (torch.rand(64, 2, generator=rng, dtype=torch.float32) - 0.5) * torch.tensor(
        spatial[::-1], dtype=torch.float32
    )
    x = torch.randn(spatial, dtype=torch.complex64, generator=rng)
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        expected = mr.NUFFT(traj, spatial, toeplitz=schedule, storage=torch.float32).N(
            x
        )
        torch.set_default_dtype(torch.float64)
        actual = mr.NUFFT(traj, spatial, toeplitz=schedule, storage=torch.float32).N(x)
    finally:
        torch.set_default_dtype(default)
    assert actual.dtype == expected.dtype == torch.complex64
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_a_plane_for_the_passes_has_two_axes(monkeypatch):
    calls = []

    def grid(_, size):
        size[:] = (1, 16, 20)
        return 1

    def kernel(_, d, at):
        calls.append(d)
        (ctypes.c_float * 1).from_address(at.value)[0] = d + 1
        return 0

    points = SimpleNamespace(
        device=torch.device("cpu"),
        given=(None, (10, 12), 1e-4, 1.25),
        handle=1,
        lib=SimpleNamespace(
            mrlang_cuda_nufft_plan=lambda *_: 1,
            mrlang_cuda_nufft_grid=grid,
            mrlang_cuda_nufft_kernel=kernel,
        ),
    )
    monkeypatch.setattr(_nufft, "_LINES", {})
    fine, lines = _nufft._Points._framed(points)
    assert fine == (16, 20) and [len(v) for v in lines] == [6, 7]
    assert calls == [1, 0] and [float(v[0]) for v in lines] == [2, 1]
