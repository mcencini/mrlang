"""The card's non-uniform FFT on the CPU: its kernels over the samples
(runtime/cuda/nufft_points.cuh) and what cuFFT calls as it reads and writes the
fine grid (nufft_fine.cuh), against the sum over all samples and voxels."""

import ctypes
import math
import re
import sys

import card_on_host
import numpy as np
import pytest

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    # An installed wheel is tested without the repository around it.
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]

TOOLS = card_on_host.RUNTIME.parent / "tools"
Three, Arrays = ctypes.c_int * 3, ctypes.c_void_p * 3


class Points(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_int) for n in ("dim", "width")),
        *((n, Three) for n in ("fine", "bin")),
        *((n, ctypes.c_int) for n in ("per", "blocks")),
        *((n, ctypes.c_int64) for n in ("count", "grid")),
        *((n, ctypes.c_float) for n in ("sigma", "beta")),
        ("places", ctypes.c_void_p),
        ("turn", ctypes.c_float * 3),
        *((n, ctypes.c_void_p) for n in "order first held bin_of block_of row".split()),
        ("each", ctypes.c_int64),
    ]


class Fine(ctypes.Structure):
    _fields_ = [
        *((n, Three) for n in ("modes", "fine")),
        ("kernel", Arrays),
        *((n, ctypes.c_void_p) for n in ("image", "maps")),
        *((n, ctypes.c_uint) for n in ("voxels", "grid", "items", "batch")),
        ("scale", ctypes.c_float),
        *((n, ctypes.c_int) for n in ("one", "add")),
    ]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("nufft")
    return card_on_host.library(
        "nufft_points.cuh", out, f"-I{card_on_host.RUNTIME / 'cuda'}"
    )


def pointer(a):
    return None if a is None else a.ctypes.data


def filled(kind, **values):
    """The structure, which also keeps the arrays it points at."""
    s = kind()
    s.kept = values
    for name, v in values.items():
        if isinstance(v, np.ndarray):
            v = v.ctypes.data
        elif isinstance(v, list | tuple):
            v = [pointer(u) if isinstance(u, np.ndarray) else u for u in v]
            v = (Arrays if name == "kernel" else Three)(*v)
        setattr(s, name, v)
    return s


def width_and_shape(tolerance, sigma):
    """cuFINUFFT's (`setup_spreadinterp`)."""
    w = math.ceil(-math.log(tolerance) / (math.pi * math.sqrt(1 - 1 / sigma)))
    return w, 0.97 * math.pi * (1 - 1 / (2 * sigma)) * w


def kernel_at(z, w, sigma, beta):
    """The kernel on [-1, 1]: FINUFFT's prolate function at an upsampling of
    1.25 (tools/nufft_kernel.py), else cuFINUFFT's own."""
    if sigma != 1.25:
        inside = np.sqrt(np.maximum(1 - z**2, 0)) - 1
        return np.where(np.abs(z) < 1, np.exp(beta * inside), 0)
    sys.path.insert(0, str(TOOLS))
    import nufft_kernel

    sys.path.remove(str(TOOLS))
    value = nufft_kernel.prolate(nufft_kernel.shape(w), np.clip(z, -1, 1))
    return np.where(np.abs(z) < 1, value, 0)


class Plan:
    """What cuFINUFFT's plan holds, made as its setpts and makeplan make it."""

    def __init__(self, modes, k, sigma=1.25, tolerance=1e-3, edge=6, per=40):
        self.modes, self.k, dim = modes, k, len(modes)
        w, beta = width_and_shape(tolerance, sigma)
        self.fine = [2 * math.ceil(max(sigma * n, 2 * w) / 2) for n in modes]
        placed = [
            (x / (2 * math.pi) + 0.5) % 1.0 * n
            for x, n in zip(k, self.fine, strict=True)
        ]
        bins = [-(-n // edge) for n in self.fine]
        where, stride = np.zeros(k.shape[1], int), 1
        for x, b in zip(placed, bins, strict=True):
            where += np.minimum((x / edge).astype(int), b - 1) * stride
            stride *= b
        held = np.bincount(where, minlength=stride)
        blocks = -(-held // per)
        integers = {
            "order": np.argsort(where, kind="stable"),
            "first": np.cumsum(held) - held,
            "held": held,
            "bin_of": np.repeat(np.arange(stride), blocks),
            "block_of": np.concatenate([[0], np.cumsum(blocks)]),
        }
        self.grid = math.prod(self.fine)
        self.points = filled(
            Points,
            dim=dim,
            width=w,
            fine=[*self.fine, 1, 1][:3],
            bin=[*[edge] * dim, 1, 1][:3],
            per=per,
            blocks=int(blocks.sum()),
            count=k.shape[1],
            grid=self.grid,
            sigma=sigma,
            beta=beta,
            # In units of the grid, side by side, and what makes radians of them.
            places=np.stack(
                [x * n / (2 * np.pi) for x, n in zip(k, modes, strict=True)], -1
            ).astype(np.float32),
            turn=(ctypes.c_float * 3)(*(2 * np.pi / n for n in modes)),
            **{n: v.astype(np.int32) for n, v in integers.items()},
        )
        # The kernel's transform, by a fine sum over its width.
        t = (np.arange(4000) + 0.5) / 4000 * w - w / 2
        kernel = kernel_at(2 * t / w, w, sigma, beta) * w / 4000
        self.kernel = [
            np.array(
                [
                    (-1) ** i * (kernel * np.cos(2 * np.pi * i * t / n)).sum()
                    for i in range(n // 2 + 1)
                ],
                np.float32,
            )
            for n in self.fine
        ]

    def around(self, image, maps, items, batch, scale=1.0, add=0):
        voxels = math.prod(self.modes)
        return filled(
            Fine,
            modes=[*self.modes, 1, 1][:3],
            fine=[*self.fine, 1, 1][:3],
            kernel=[*self.kernel, None, None][:3],
            image=image,
            maps=maps,
            voxels=voxels,
            grid=self.grid,
            items=items,
            batch=batch,
            scale=scale,
            one=int(maps is not None),
            add=add,
        )

    def fft(self, grids, sign):
        lines = grids.reshape(-1, *self.fine[::-1])
        axes = tuple(range(1, lines.ndim))
        out = np.fft.fftn(lines, axes=axes) if sign < 0 else np.fft.ifftn(
            lines, axes=axes, norm="forward"
        )  # fmt: skip
        return out.astype(np.complex64)

    def exact(self):
        """The matrix from the image, x fastest, to the samples."""
        E = np.ones((self.k.shape[1], 1), complex)
        for x, n in zip(self.k, self.modes, strict=True):
            line = np.exp(-1j * np.outer(x, np.arange(n) - n // 2))
            E = (line[:, :, None] * E[:, None, :]).reshape(len(E), -1)
        return E


def noise(rng, *shape):
    v = rng.standard_normal((*shape, 2)).astype(np.float32)
    return v.view(np.complex64)[..., 0].copy()


def off(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def positions(rng, dim, count=500):
    k = rng.uniform(-math.pi, math.pi, (dim, count))
    k[:, :3] = [[-math.pi, 0.0, math.pi * (1 - 1e-7)]] * dim  # both edges
    k[:, 3:200] *= 0.1  # and most of the samples about the centre
    return k


every_plan = pytest.mark.parametrize("modes", [(40,), (18, 13), (12, 9, 14)])
# Upsampling, tolerance, and the error cuFINUFFT has there: a kernel's own at the
# default, so that what the kernels here add would show at the finer one.
every_accuracy = pytest.mark.parametrize(
    "sigma, tolerance, error",
    [(1.25, 1e-3, 2e-3), (1.25, 1e-4, 2e-4), (2.0, 1e-5, 2e-5)],
)


@every_plan
@every_accuracy
def test_forward_reads_the_exact_sum(lib, modes, sigma, tolerance, error):
    rng = np.random.default_rng(0)
    plan = Plan(modes, positions(rng, len(modes)), sigma, tolerance)
    coils, voxels, count = 2, math.prod(modes), plan.k.shape[1]
    image, maps = noise(rng, voxels), noise(rng, coils, voxels)
    weights, there = noise(rng, count), noise(rng, coils, count)
    exact = (maps * image) @ plan.exact().T * weights
    # A batch of three, of which there are two: the third is left alone.
    grids = noise(rng, 3, plan.grid)
    how = plan.around(image, maps, items=coils, batch=3)
    lib.fine_load(ctypes.byref(how), ctypes.c_void_p(pointer(grids)))
    assert not grids[2].any()
    grids = plan.fft(grids, -1)
    for add in (0, 1):
        out = there.copy()
        assert lib.points_gather(
            ctypes.byref(plan.points),
            *(ctypes.c_void_p(pointer(a)) for a in (weights, grids, out)),
            add,
            coils,
        )
        assert off(out - add * there, exact) < error


@every_plan
@every_accuracy
def test_adjoint_writes_the_exact_sum(lib, modes, sigma, tolerance, error):
    rng = np.random.default_rng(1)
    plan = Plan(modes, positions(rng, len(modes)), sigma, tolerance)
    coils, voxels, count = 2, math.prod(modes), plan.k.shape[1]
    samples, maps = noise(rng, coils, count), noise(rng, coils, voxels)
    weights, there = noise(rng, count), noise(rng, voxels)
    exact = (samples * weights.conj()) @ plan.exact().conj()
    grids = np.zeros((coils, plan.grid), np.complex64)
    assert lib.points_spread(
        ctypes.byref(plan.points),
        *(ctypes.c_void_p(pointer(a)) for a in (weights, samples, grids)),
        coils,
    )
    grids = plan.fft(grids, 1)
    image = noise(rng, coils, voxels)  # one a coil, written over
    how = plan.around(image, None, items=coils, batch=coils, scale=0.5)
    lib.fine_store(ctypes.byref(how), ctypes.c_void_p(pointer(grids)))
    assert off(image, 0.5 * exact) < error
    image = there.copy()  # or added up over the coils, one at a time
    for c in range(coils):
        how = plan.around(image, maps[c], items=1, batch=1, add=1)
        lib.fine_store(ctypes.byref(how), ctypes.c_void_p(pointer(grids[c])))
    assert off(image - there, (maps.conj() * exact).sum(0)) < error


def transformed(lib, trips, how, grid, forward, bits=None):
    """In place, by nufft_lines.cuh or in the two ``trips`` of nufft_trips.cuh."""
    run = lib.fine_trips if trips else lib.fine_lines
    if trips and bits is None:  # all of it: without, some adjoints take three trips
        x, y, z = how.fine
        bits = np.full(-(-x // 128) * y * z, 0xFFFFFFFF, np.uint32)
    at = [None if a is None else ctypes.c_void_p(pointer(a)) for a in (grid, bits)]
    return run(ctypes.byref(how), at[0], forward, at[1])


@pytest.mark.parametrize(
    "trips, modes",
    [
        *((False, m) for m in ((16, 12, 24), (12, 9, 14), (22, 9, 28))),
        *((True, (x, y, 14)) for x, y in ((12, 128), (15, 192), (10, 200), (9, 256))),
    ],
)
def test_passes_along_the_axes_are_the_transform_with_callbacks(lib, trips, modes):
    """In a grid that holds anything."""
    rng = np.random.default_rng(4)
    plan, voxels = Plan(modes, positions(rng, 3)), math.prod(modes)
    image, maps = noise(rng, voxels), noise(rng, 1, voxels)
    for some in (maps, None):
        how = plan.around(image, some, items=1, batch=1, scale=0.5)
        grid, want = noise(rng, plan.grid), noise(rng, plan.grid)
        lib.fine_load(ctypes.byref(how), ctypes.c_void_p(pointer(want)))
        want = plan.fft(want, -1).ravel()
        assert transformed(lib, trips, how, grid, 1)
        assert off(grid, want) < 1e-6
        for add in (0, 1):
            grid, got, want = noise(rng, plan.grid), image.copy(), image.copy()
            how = plan.around(want, some, items=1, batch=1, scale=0.5, add=add)
            back = plan.fft(grid, 1).ravel().copy()
            lib.fine_store(ctypes.byref(how), ctypes.c_void_p(pointer(back)))
            how = plan.around(got, some, items=1, batch=1, scale=0.5, add=add)
            assert transformed(lib, trips, how, grid, 0)
            assert off(got, want) < 1e-6


def touched(lib, plan):
    """The bits of nufft_points.cuh, and the same a point of the grid."""
    x, y, z = plan.fine
    bits = np.zeros((z, y, -(-x // 128)), np.uint32)
    assert lib.points_touch(ctypes.byref(plan.points), ctypes.c_void_p(pointer(bits)))
    k = np.arange(x) // 4
    return bits, (bits[..., k // 32] >> (k % 32).astype(np.uint32) & 1).astype(bool)


@pytest.mark.parametrize("trips", [False, True])
@pytest.mark.parametrize("tolerance", [1e-2, 1e-3])
def test_what_no_sample_touches_is_neither_written_nor_read(lib, trips, tolerance):
    rng = np.random.default_rng(6)
    modes = (32, 128 if trips else 12, 14)
    plan = Plan(modes, positions(rng, 3, 260)[:, 190:], tolerance=tolerance)
    bits, seen = touched(lib, plan)
    assert 0.005 < seen.mean() < 0.9
    image, voxels = noise(rng, math.prod(modes)), math.prod(modes)
    count = plan.k.shape[1]
    # Spread lands inside, and nowhere are four neighbours marked for nothing.
    grid = np.zeros(plan.grid, np.complex64)
    given = [None, noise(rng, count), grid]
    given = [ctypes.c_void_p(pointer(a)) for a in given]
    assert lib.points_spread(ctypes.byref(plan.points), *given, 1)
    landed = grid.reshape(seen.shape) != 0
    assert not landed[~seen].any()
    assert (np.add.reduceat(landed, np.arange(0, plan.fine[0], 4), -1) > 0).sum() == (
        seen[..., ::4].sum()
    )
    # Forward: the samples are the same, and the rest of the grid is left as it was.
    how = plan.around(image, None, items=1, batch=1)
    there = noise(rng, plan.grid)
    whole, part = there.copy(), there.copy()
    assert transformed(lib, trips, how, whole, 1)
    assert transformed(lib, trips, how, part, 1, bits)
    assert np.array_equal(whole[seen.ravel()], part[seen.ravel()])
    # Adjoint: what is there does not count.
    clean = np.where(seen.ravel(), there, 0).astype(np.complex64)
    answers = []
    for grid, known in ((clean, None), (there.copy(), bits)):
        answers.append(np.zeros(voxels, np.complex64))
        how = plan.around(answers[-1], None, items=1, batch=1)
        assert transformed(lib, trips, how, grid, 0, known)
    assert np.array_equal(*answers)


def test_a_grid_the_passes_do_not_take_is_left_to_cufft(lib):
    rng = np.random.default_rng(5)
    for modes in ((18, 13), (12, 9, 26)):  # a plane, and an edge of 34 = 2 x 17
        plan = Plan(modes, positions(rng, len(modes)))
        how = plan.around(noise(rng, math.prod(modes)), None, items=1, batch=1)
        grid = np.zeros(plan.grid, np.complex64)
        assert not transformed(lib, False, how, grid, 1)


def test_the_kernel_in_the_repository_is_the_tools():
    sys.path.insert(0, str(TOOLS))
    import nufft_kernel

    sys.path.remove(str(TOOLS))
    kept = card_on_host.RUNTIME / "cuda" / "nufft_kernel_125.inc"
    number = re.compile(r"-?\d\.\d{16}E[-+]\d+")
    a, b = kept.read_text(), nufft_kernel.text()
    assert number.sub("", a) == number.sub("", b)
    a, b = ([float(v) for v in number.findall(t)] for t in (a, b))
    assert np.allclose(a, b, rtol=0, atol=1e-9)


def spread(lib, plan, samples):
    grid = np.zeros(plan.grid, np.complex64)
    assert lib.points_spread(
        ctypes.byref(plan.points),
        None,
        *(ctypes.c_void_p(pointer(a)) for a in (samples, grid)),
        1,
    )
    return grid


def test_fixed_point_loses_nothing_beside_the_tolerance(lib):
    """Spread in double precision by hand, with samples that differ by five
    orders of magnitude in one block, as about the centre of k-space."""
    rng = np.random.default_rng(2)
    plan = Plan((18, 13), positions(rng, 2, 1500), 2.0, 1e-5, per=1024)
    samples = noise(rng, 1500)
    samples[:50] *= 1e5
    p, w = plan.points, plan.points.width
    exact = np.zeros(plan.fine[::-1], complex)
    at = [
        ((np.float32(x) * 0.15915494 + 0.5) % 1.0) * n
        for x, n in zip(plan.k, plan.fine, strict=True)
    ]
    for j in range(1500):
        lines, places = [], []
        for x, n in zip(at, plan.fine, strict=True):
            start = math.ceil(x[j] - w / 2)
            z = 2 / w * (start - x[j] + np.arange(w))
            lines.append(kernel_at(z, w, p.sigma, p.beta))
            places.append((start + np.arange(w)) % n)
        exact[np.ix_(places[1], places[0])] += samples[j] * np.outer(lines[1], lines[0])
    assert off(spread(lib, plan, samples), exact.ravel()) < 3e-6


def test_no_sum_leaves_the_integers(lib):
    """Every sample of a block at one place, all of one sign and equal phase."""
    for tolerance in (0.1, 0.02, 1e-3):  # widths from 2
        for sigma in (1.25, 2.0):
            k = np.zeros((3, 1024)) + 1e-9
            plan = Plan((12, 9, 14), k, sigma, tolerance, per=1024)
            for v in (1.0, -1.0, 1j, -1 - 1j):
                samples = np.full(1024, v, np.complex64)
                grid = spread(lib, plan, samples) / v
                top = grid[np.abs(grid).argmax()]
                assert abs(top.imag) < 1e-3 and 1 < top.real < 1035


def test_scale_of_the_samples_does_not_matter(lib):
    rng = np.random.default_rng(3)
    plan = Plan((18, 13), positions(rng, 2))
    samples = noise(rng, plan.k.shape[1])
    grid = spread(lib, plan, samples)
    for scale in (1e-20, 1e20):
        assert off(spread(lib, plan, samples * np.float32(scale)) / scale, grid) < 1e-6
    assert not spread(lib, plan, samples * 0).any()
    for bad in (np.nan, np.inf):  # is not lost in the integers
        samples[7] = bad
        assert np.isnan(spread(lib, plan, samples)).any()


class Library:
    """The card's library as ``_Points`` calls it, by the exact sum."""

    def __init__(self, plan):
        self.exact = plan.exact()
        self.calls, self.told = [], []

    plans, there = 0, False

    def mrlang_cuda_nufft_planned(self, handle):
        return self.there

    def mrlang_cuda_nufft_plan(self, handle, room, stream):
        if room is not None:  # without, it only says how much a transform needs
            self.plans, self.there = self.plans + 1, True
        return 0

    def mrlang_cuda_nufft_release(self, handle):
        self.there = False

    def mrlang_cuda_nufft_room(self, handle, how):
        return 64

    def mrlang_cuda_nufft_bits(self, handle, how):
        return 32

    def mrlang_cuda_nufft_apply(self, handle, how):
        h = how._obj
        self.calls.append((h.transforms, h.add))
        self.told.append((h.touched is not None, h.known))
        count, voxels = self.exact.shape

        def seen(at, *shape):
            size = 2 * math.prod(shape)
            floats = np.ctypeslib.as_array((ctypes.c_float * size).from_address(at))
            return floats.view(np.complex64).reshape(shape)

        t = h.transforms
        maps = seen(h.maps, t, voxels) if h.maps else np.ones((1, 1))
        weights = seen(h.weights, count) if h.weights else np.ones(1)
        image = seen(h.image, *(() if h.maps else (t,)), voxels)
        samples = seen(h.samples, t, count)
        if h.adjoint:
            to = image
            made = (samples * weights.conj()) @ self.exact.conj() * maps.conj()
            made = made.sum(0) if h.maps else made
        else:
            to, made = samples, (maps * image) @ self.exact.T * weights
        to[...] = made * h.scale + (to if h.add else 0)
        return 0


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("weighted", [False, True])
def test_what_the_card_is_asked_for(rank, weighted, monkeypatch):
    """Scale, weights, basis and maps as they are handed down, against the CPU."""
    import contextlib
    import types

    import mrlang as mr
    import torch
    from mrlang import _nufft

    rng = np.random.default_rng(4)
    frames, count, coils, spatial = 5, 30, 2, (9, 8)
    k = rng.uniform(-math.pi, math.pi, (2, frames * count))
    traj = torch.tensor(k.T / (2 * math.pi) * spatial[::-1], dtype=torch.float32)
    traj = traj.reshape(frames, count, 2)
    basis = torch.randn(rank, frames) if rank else None
    weights = torch.tensor(noise(rng, frames, count)) if weighted else None
    image = (rank, *spatial) if rank else spatial
    maps = torch.tensor(noise(rng, coils, *spatial))
    A = mr.NUFFT(
        traj, (coils, *image), weights=weights, basis=basis, tolerance=1e-6
    )  # fmt: skip
    x, y = torch.tensor(noise(rng, *image)), torch.tensor(noise(rng, *A.oshape))
    C = mr.Coils(maps, image)
    forward, adjoint, alone = A(C(x)), C.H(A.H(y)), A.H(y)

    lib = Library(Plan(spatial[::-1], k))
    monkeypatch.setattr(_nufft, "_LAST", {})
    monkeypatch.setattr(A._points, "kind", "cuda")
    monkeypatch.setattr(A._points, "lib", lib)
    monkeypatch.setattr(A._points, "places", traj.clone(), raising=False)
    monkeypatch.setattr(A._points, "version", A._points.places._version, raising=False)
    monkeypatch.setattr(A._points, "touched", None, raising=False)
    monkeypatch.setattr(A._points, "seen_on", None, raising=False)
    monkeypatch.setattr(A._points, "_apply", lib.mrlang_cuda_nufft_apply)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    stream = types.SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    fused = _nufft._SenseNUFFT(A, maps)
    into = torch.full(fused.oshape, math.nan, dtype=torch.complex64)
    assert fused._apply_native(x, into).data_ptr() == into.data_ptr()
    assert off(into.numpy(), forward.numpy()) < 1e-5
    assert lib.calls == [(coils, int(a > 0)) for a in range(max(rank, 1))]
    back = _nufft._SenseNUFFT(A.H, maps)._apply_native(y)
    assert off(back.numpy(), adjoint.numpy()) < 1e-5
    assert off(A.H._apply_native(y).numpy(), alone.numpy()) < 1e-5
    assert off(A._apply_native(C(x)).numpy(), forward.numpy()) < 1e-5
    # What the samples touch is found out by the second transform in a row.
    some = [(False, 0), (True, 0), (True, 1)]
    assert lib.told[:3] == some and set(lib.told[3:]) == {(True, 1)}
    # One plan so far, and another once the trajectory has been written to.
    assert lib.plans == 1 and A._points.radians is None
    A._points.places.mul_(1.0)
    A._apply_native(C(x))
    assert lib.plans == 2


def test_the_samples_of_a_series_are_remembered(monkeypatch):
    """One image after the other, there and back: what each touches is found once,
    unless there are more images than are remembered."""
    import types

    from mrlang import _nufft

    class Image(_nufft._Points):
        def __init__(self):
            self.device, self.handle = types.SimpleNamespace(index=0), None
            self.lib = Library(types.SimpleNamespace(exact=lambda: None))
            self.touched = self.seen_on = None

        def __del__(self):
            pass

        def run(self, stream=1):
            how = _nufft._Transform(stream=stream)
            self._look(how)
            return how.touched is not None, how.known

    monkeypatch.setattr(_nufft, "_LAST", {})
    monkeypatch.setattr(_nufft, "REMEMBERED", 3)
    empty = _nufft.torch.empty
    monkeypatch.setattr(_nufft.torch, "empty", lambda n, dtype, device: empty(n))
    series = [Image() for _ in range(3)]
    first = [(a.run(), a.run()) for a in series]
    assert first == [((False, 0), (True, 0))] * 3
    assert {a.run() for a in series for _ in range(2)} == {(True, 1)}
    assert series[0].run(stream=2) == (False, 0)  # not in order with the first
    more = [Image() for _ in range(3)]
    assert [(a.run(), a.run()) for a in more] == first
    assert all(a.touched is None for a in series)
