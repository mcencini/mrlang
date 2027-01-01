"""The card's non-uniform FFT on the CPU: its kernels over the samples
(runtime/cuda/nufft_points.cuh) and what cuFFT calls as it reads and writes the
fine grid (nufft_fine.cuh), against the sum over all samples and voxels."""

import ctypes
import math
import re
import sys
import threading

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


class MapLayout(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_int64) for n in ("coil", "set", "image")),
        *((n, ctypes.c_int) for n in ("sets", "pairs")),
    ]


class Fine(ctypes.Structure):
    _fields_ = [
        *((n, Three) for n in ("modes", "fine")),
        ("kernel", Arrays),
        *((n, ctypes.c_void_p) for n in ("image", "maps")),
        *((n, ctypes.c_uint) for n in ("voxels", "grid", "items", "batch")),
        ("scale", ctypes.c_float),
        *((n, ctypes.c_int) for n in ("one", "add")),
        ("layout", MapLayout),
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

    def around(self, image, maps, items, batch, scale=1.0, add=0, layout=None):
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
            layout=MapLayout(voxels, 0, 0, 1, 0) if layout is None else layout,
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


@pytest.mark.parametrize("modes", [(18, 13), (16, 24), (12, 9, 14)])
@pytest.mark.parametrize("weighted", [False, True])
def test_passes_with_the_cards_samples(lib, modes, weighted):
    """The general passes around these kernels, and with the transform of the kernel as
    cuFINUFFT gives it: signs that take k = 0 to the middle of the grid, where the
    centred transform of the passes has it already.  Samples were read half a grid off.
    """
    import mrlang as mr
    import torch
    from mrlang import _composed, _nufft

    rng = np.random.default_rng(3)
    plan = Plan(modes, positions(rng, len(modes)), 1.25, 1e-3)
    spatial, count = modes[::-1], plan.k.shape[1]
    traj = np.stack([x * n / (2 * np.pi) for x, n in zip(plan.k, modes, strict=True)])
    maps, weights = noise(rng, 3, *spatial), noise(rng, count)
    given = {"weights": torch.from_numpy(weights)} if weighted else {}
    traj = torch.from_numpy(traj.T.astype(np.float32))
    F = mr.NUFFT(traj, (3, *spatial), **given)

    class OnACard:
        kind, given = "cuda", (traj, spatial)

        def _framed(self):
            lines = zip(plan.kernel, modes, strict=True)
            lines = [torch.from_numpy(line[: n // 2 + 1]) for line, n in lines]
            return tuple(plan.fine[::-1]), lines[::-1]

    alone = threading.Lock()  # the emulated card has one shared memory
    place, whole = ctypes.c_void_p, ctypes.c_int64
    numbers = (place, place, place, whole, place, place)

    def gather(_, w, row, each, grid, samples, add, stream):
        here = ctypes.byref(plan.points)
        with alone:
            return not lib.points_gather(here, *map(place, (w, grid, samples)), add, 1)

    def spread(_, w, row, each, samples, grid, stream):
        ctypes.memset(grid, 0, 8 * plan.grid)  # a processor's writes
        here = ctypes.byref(plan.points)
        with alone:
            return not lib.points_spread(here, *map(place, (w, samples, grid)), 1)

    points = _nufft._Centred(OnACard())
    calls = (
        ctypes.CFUNCTYPE(ctypes.c_int, *numbers, ctypes.c_int, place)(gather),
        ctypes.CFUNCTYPE(ctypes.c_int, *numbers, place)(spread),
    )
    points.told.gather, points.told.spread = (ctypes.cast(f, place) for f in calls)
    points.told.count = count
    points.told.size[:] = [*[1] * (3 - len(modes)), *points.fine]
    F._points.passes = points

    A = F @ mr.Coils(torch.from_numpy(maps), spatial)
    x, y = noise(rng, *spatial), noise(rng, 3, count)
    E = plan.exact() / math.sqrt(math.prod(modes))
    E = E * weights[:, None] if weighted else E
    flat = maps.reshape(3, -1)
    there = (flat * x.reshape(-1)) @ E.T
    back = (flat.conj() * (y @ E.conj())).sum(0)
    both = (flat.conj() * (there @ E.conj())).sum(0)
    device = torch.device("cpu")
    for op, v, want in ((A, x, there), (A.H, y, back), (A.H @ A, x, both)):
        ways = _composed.ways(op, device, lacking=False)
        assert ways
        for name, way in ways.items():
            got = way._apply_native(torch.from_numpy(v)).numpy()
            assert off(got.reshape(want.shape), want) < 4e-3, name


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


@pytest.mark.parametrize("modes", [(7, 9), (6, 5, 7)])
@pytest.mark.parametrize("pairs", [False, True])
@pytest.mark.parametrize("sets", [1, 3])
def test_strided_map_bank_in_both_image_passes(lib, modes, pairs, sets):
    """The coefficient is a view inside each coil/set. The grid load and both
    forms of the grid store take it without writing any other coefficient.
    """
    rng = np.random.default_rng(20261227 + sets + len(modes))
    plan = Plan(modes, positions(rng, len(modes), 213), 2.0, 1e-5)
    voxels, coils, coeffs = math.prod(modes), 3, 4
    X = noise(rng, sets, coeffs, voxels)
    maps = noise(rng, coils, sets, coeffs, voxels)
    if pairs:
        raw = (maps.view(np.uint32) >> 16).astype(np.uint16)
        maps = (raw.astype(np.uint32) << 16).view(np.complex64)
        stored_maps = raw.reshape(coils, sets, coeffs, voxels, 2)
    else:
        stored_maps = maps
    a = 2
    image, stored = X[:, a], stored_maps[:, :, a]
    layout = MapLayout(
        sets * coeffs * voxels, coeffs * voxels, coeffs * voxels, sets, int(pairs)
    )
    E = plan.exact()
    count = E.shape[0]
    expected = np.einsum("csi,si->ci", maps[:, :, a].astype(complex), image) @ E.T
    grids = np.empty((coils + 1, plan.grid), np.complex64)
    how = plan.around(image, stored, coils, coils + 1, layout=layout)
    lib.fine_load(ctypes.byref(how), ctypes.c_void_p(pointer(grids)))
    assert not grids[-1].any()
    grids = plan.fft(grids, -1)
    samples = np.empty((coils, count), np.complex64)
    assert lib.points_gather(
        ctypes.byref(plan.points),
        None,
        ctypes.c_void_p(pointer(grids)),
        ctypes.c_void_p(pointer(samples)),
        0,
        coils,
    )
    assert off(samples, expected) < 2e-5

    samples = noise(rng, coils, count)
    expected = np.einsum(
        "csi,ci->si", maps[:, :, a].astype(complex).conj(), samples @ E.conj()
    )
    grids = np.zeros((coils, plan.grid), np.complex64)
    assert lib.points_spread(
        ctypes.byref(plan.points),
        None,
        ctypes.c_void_p(pointer(samples)),
        ctypes.c_void_p(pointer(grids)),
        coils,
    )
    grids = plan.fft(grids, 1)
    for callback in (False, True):
        for add in (0, 1):
            into = X.copy()
            if callback:
                for c in range(coils):
                    how = plan.around(
                        into[:, a],
                        stored[c],
                        1,
                        1,
                        scale=0.25,
                        add=bool(add or c),
                        layout=layout,
                    )
                    lib.fine_store(
                        ctypes.byref(how), ctypes.c_void_p(pointer(grids[c]))
                    )
            else:
                how = plan.around(
                    into[:, a], stored, coils, coils, scale=0.25, add=add, layout=layout
                )
                lib.fine_store_pass(ctypes.byref(how), ctypes.c_void_p(pointer(grids)))
            assert off(into[:, a] - add * X[:, a], 0.25 * expected) < 2e-5
            assert np.array_equal(into[:, :a], X[:, :a])
            assert np.array_equal(into[:, a + 1 :], X[:, a + 1 :])


def touched(lib, plan):
    """The bits of nufft_points.cuh, and the same a point of the grid."""
    x, y, z = plan.fine
    bits = np.zeros((z, y, -(-x // 128)), np.uint32)
    assert lib.points_touch(ctypes.byref(plan.points), ctypes.c_void_p(pointer(bits)))
    k = np.arange(x) // 4
    return bits, (bits[..., k // 32] >> (k % 32).astype(np.uint32) & 1).astype(bool)


@pytest.mark.parametrize("tolerance", [1e-2, 1e-3])
def test_the_points_marked_are_those_the_samples_touch(lib, tolerance):
    """Spread lands inside, and nowhere are four neighbours marked for nothing."""
    rng = np.random.default_rng(6)
    plan = Plan((32, 12, 14), positions(rng, 3, 260)[:, 190:], tolerance=tolerance)
    _, seen = touched(lib, plan)
    assert 0.005 < seen.mean() < 0.9
    samples = noise(rng, plan.k.shape[1])
    landed = spread(lib, plan, samples).reshape(seen.shape) != 0
    assert not landed[~seen].any()
    landed = np.add.reduceat(landed, np.arange(0, plan.fine[0], 4), -1) > 0
    assert landed.sum() == seen[..., ::4].sum()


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
        self.calls = []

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

    def mrlang_cuda_nufft_bits(self, handle):
        return 32

    def mrlang_cuda_nufft_apply(self, handle, how):
        h = how._obj
        self.calls.append((h.transforms, h.add))
        count, voxels = self.exact.shape

        def seen(at, *shape):
            size = 2 * math.prod(shape)
            floats = np.ctypeslib.as_array((ctypes.c_float * size).from_address(at))
            return floats.view(np.complex64).reshape(shape)

        t = h.transforms
        weights = seen(h.weights, count) if h.weights else np.ones(1)
        samples = seen(h.samples, t, count)
        if h.maps:
            layout = h.layout

            def strided(at, shape, strides, dtype):
                dtype = np.dtype(dtype)
                last = sum((n - 1) * s for n, s in zip(shape, strides, strict=True)) + 1
                buf = (ctypes.c_char * (last * dtype.itemsize)).from_address(at)
                return np.ndarray(
                    shape,
                    dtype=dtype,
                    buffer=buf,
                    strides=tuple(s * dtype.itemsize for s in strides),
                )

            shape = (t, layout.sets, voxels)
            if layout.pairs:
                pairs = strided(
                    h.maps,
                    (*shape, 2),
                    (2 * layout.coil, 2 * layout.set, 2, 1),
                    np.uint16,
                )
                maps = (pairs.astype(np.uint32) << 16).view(np.complex64)[..., 0]
            else:
                maps = strided(
                    h.maps, shape, (layout.coil, layout.set, 1), np.complex64
                )
            image = strided(
                h.image, (layout.sets, voxels), (layout.image, 1), np.complex64
            )
            if h.adjoint:
                to, made = image, np.einsum(
                    "csi,ci->si",
                    maps.conj(),
                    (samples * weights.conj()) @ self.exact.conj(),
                )
            else:
                to, made = (
                    samples,
                    np.einsum("csi,si->ci", maps, image) @ self.exact.T * weights,
                )
        else:
            image = seen(h.image, t, voxels)
            if h.adjoint:
                to, made = image, (samples * weights.conj()) @ self.exact.conj()
            else:
                to, made = samples, image @ self.exact.T * weights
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
    monkeypatch.setattr(A._points, "kind", "cuda")
    monkeypatch.setattr(A._points, "lib", lib)
    monkeypatch.setattr(A._points, "places", traj.clone(), raising=False)
    monkeypatch.setattr(A._points, "version", A._points.places._version, raising=False)
    monkeypatch.setattr(A._points, "touched", None, raising=False)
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
    # One plan so far, and another once the trajectory has been written to.
    assert lib.plans == 1 and A._points.radians is None
    A._points.places.mul_(1.0)
    A._apply_native(C(x))
    assert lib.plans == 2


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("kind", ["sets", "coefficients", "pairs"])
@pytest.mark.parametrize("simulated", [True, False], ids=["mock", "rebuilt"])
def test_native_admits_a_map_bank(rank, kind, simulated, monkeypatch):
    """The planner must pass the original strided bank, and the same descriptor
    must apply the encoding and its adjoint, even when a basis is present.
    The mocked library interprets the ABI in double-precision sums.
    """
    import mrlang as mr
    import torch
    from mrlang import _nufft
    from mrlang._linop import as_given

    rng = np.random.default_rng(814028 + rank)
    frames, count, coils, spatial = 4, 17, 3, (6, 9)
    k = rng.uniform(-math.pi, math.pi, (2, frames * count))
    traj = torch.tensor(
        k.T / (2 * math.pi) * spatial[::-1], dtype=torch.float32
    ).reshape(frames, count, 2)
    basis = torch.tensor(noise(rng, rank, frames)) if rank else None
    weights = torch.tensor(noise(rng, frames, count))
    image = (rank, *spatial) if rank else spatial
    A = mr.NUFFT(traj, (coils, *image), weights=weights, basis=basis, tolerance=1e-6)
    sets = 2 if kind == "sets" else 1
    if kind == "sets":
        maps = torch.tensor(noise(rng, coils, sets, *image))
        C = mr.Mix(maps, (sets, *image))
    else:
        maps = torch.tensor(noise(rng, coils, *image))
        C = mr.Coils(maps, image, storage=torch.bfloat16 if kind == "pairs" else None)
        if kind == "pairs":
            maps = torch.view_as_complex(as_given(C).float())
    x, y = torch.tensor(noise(rng, *C.ishape)), torch.tensor(noise(rng, *A.oshape))
    # Reference: plain multiplication and separate native NUFFT, not the matcher.
    coil_images = (
        torch.einsum("cs...,s...->c...", maps, x) if kind == "sets" else maps * x
    )
    expected = A._apply_native(coil_images.contiguous())
    back = A.H._apply_native(y)
    expected_back = (
        torch.einsum("cs...,c...->s...", maps.conj(), back)
        if kind == "sets"
        else (maps.conj() * back).sum(0)
    )
    fused = _nufft._SenseNUFFT.match(C, A, x.device)
    reverse = _nufft._SenseNUFFT.match(A.H, C.H, x.device)
    assert fused is not None and reverse is not None
    assert (
        fused.maps.untyped_storage().data_ptr()
        == as_given(C).untyped_storage().data_ptr()
    )
    assert fused.ishape == C.ishape and fused.oshape == A.oshape
    if simulated:
        lib = Library(Plan(spatial[::-1], k))
        lib.mrlang_cpu_nufft_sense = lib.mrlang_cuda_nufft_apply
        monkeypatch.setattr(A._points, "lib", lib)
    assert off(fused._apply_native(x).numpy(), expected.numpy()) < 2e-5
    assert off(reverse._apply_native(y).numpy(), expected_back.numpy()) < 2e-5
    if simulated:
        assert lib.calls == [(coils, int(a > 0)) for a in range(max(rank, 1))] + [
            (coils, 0)
        ] * max(rank, 1)
    # Both directions must also add directly to the given output (no new image bank).
    for native, given, answer in ((fused, x, expected), (reverse, y, expected_back)):
        into = torch.tensor(noise(rng, *native.oshape))
        before = into.clone()
        assert native._apply_native(given, into, add=True).data_ptr() == into.data_ptr()
        assert off((into - before).numpy(), answer.numpy()) < 2e-5


@pytest.mark.parametrize("group", range(4))
@pytest.mark.parametrize("simulated", [True, False], ids=["mock", "rebuilt"])
def test_fresh_map_banks_against_double(group, simulated, monkeypatch):
    """Fresh independent 2-D/3-D encodings with a mix of set counts, basis ranks,
    half storage, sample weights and strides. The native call consumes the
    bank; an explicit DFT in complex128 is the independent reference.
    """
    import types

    import mrlang as mr
    import torch
    from mrlang import _nufft
    from mrlang._linop import as_given

    for seed in range(918000 + group * 30, 918030 + group * 30):
        rng = np.random.default_rng(seed)
        dim = int(rng.integers(2, 4))
        spatial = tuple(int(n) for n in rng.integers(3, 8, size=dim))
        frames, count, coils = (int(n) for n in rng.integers([2, 7, 2], [5, 18, 5]))
        rank = int(rng.integers(0, 4))
        kind = int(rng.integers(0, 3))
        sets = int(rng.integers(1, 4)) if kind == 0 else 1
        image = (rank, *spatial) if rank else spatial
        k = rng.uniform(-math.pi, math.pi, (dim, frames * count))
        traj = torch.tensor(
            k.T / (2 * math.pi) * spatial[::-1], dtype=torch.float32
        ).reshape(frames, count, dim)
        # Use the *stored* trajectory in the explicit sum.
        k = (
            traj.numpy().reshape(-1, dim).T.astype(float)
            * (2 * math.pi / np.array(spatial[::-1]))[:, None]
        )
        exact = Plan.exact(types.SimpleNamespace(k=k, modes=spatial[::-1])) / math.sqrt(
            math.prod(spatial)
        )
        basis = torch.tensor(noise(rng, rank, frames)) if rank else None
        weights = (
            torch.tensor(noise(rng, frames, count)) if rng.integers(0, 2) else None
        )
        A = mr.NUFFT(
            traj, (coils, *image), basis=basis, weights=weights, tolerance=1e-5
        )
        if kind == 0:
            maps = torch.tensor(noise(rng, coils, sets, *image))
            C = mr.Mix(maps, (sets, *image))
            M = maps.numpy().reshape(coils, sets, max(rank, 1), -1).astype(complex)
        else:
            C = mr.Coils(
                torch.tensor(noise(rng, coils, *image)),
                image,
                storage=torch.bfloat16 if kind == 2 else None,
            )
            maps = as_given(C)
            if kind == 2:
                maps = torch.view_as_complex(maps.float())
            M = maps.numpy().reshape(coils, 1, max(rank, 1), -1).astype(complex)
        x = torch.tensor(noise(rng, *C.ishape))
        y = torch.tensor(noise(rng, *A.oshape))
        X = x.numpy().reshape(sets, max(rank, 1), -1).astype(complex)
        Y = y.numpy().reshape(coils, -1).astype(complex)
        B = np.ones((1, frames)) if rank == 0 else basis.numpy().astype(complex)
        W = np.broadcast_to(
            np.ones((frames, count)) if weights is None else weights.numpy(),
            (frames, count),
        ).reshape(-1)
        R = B.repeat(count, axis=1) * W
        forward = np.einsum("csai,sai,pi,ap->cp", M, X, exact, R, optimize=True)
        adjoint = np.einsum(
            "csai,cp,pi,ap->sai", M.conj(), Y, exact.conj(), R.conj(), optimize=True
        )
        fused = _nufft._SenseNUFFT.match(C, A, x.device)
        reverse = _nufft._SenseNUFFT.match(A.H, C.H, x.device)
        assert fused is not None and reverse is not None, seed
        if simulated:
            lib = Library(
                types.SimpleNamespace(
                    exact=lambda exact=exact, spatial=spatial: exact
                    * math.sqrt(math.prod(spatial))
                )
            )
            lib.mrlang_cpu_nufft_sense = lib.mrlang_cuda_nufft_apply
            monkeypatch.setattr(A._points, "lib", lib)
        assert (
            off(fused._apply_native(x).numpy().reshape(forward.shape), forward) < 2e-4
        ), seed
        assert (
            off(reverse._apply_native(y).numpy().reshape(adjoint.shape), adjoint) < 2e-4
        ), seed

        expected_normal = np.einsum(
            "csai,cp,pi,ap->sai",
            M.conj(),
            forward,
            exact.conj(),
            R.conj(),
            optimize=True,
        )
        normal = (
            reverse._apply_native(fused._apply_native(x))
            .numpy()
            .reshape(expected_normal.shape)
        )
        assert off(normal, expected_normal) < 4e-4, seed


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
            at, known = self._look(stream)
            if at is not None and not known:
                self._remember(stream, at)
            return at is not None, known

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


@pytest.fixture(scope="module")
def separable_points(tmp_path_factory):
    return card_on_host.library(
        "nufft_points.cuh",
        tmp_path_factory.mktemp("separable"),
        f"-I{card_on_host.RUNTIME / 'cuda'}",
        "-DMRLANG_SEPARABLE_POINTS",
    )


@every_plan
@every_accuracy
def test_separable_sampling_pass(lib, separable_points, modes, sigma, tolerance, error):
    """Match both independent sums and the production callbacks on the CPU."""
    test_forward_reads_the_exact_sum(separable_points, modes, sigma, tolerance, error)
    test_adjoint_writes_the_exact_sum(separable_points, modes, sigma, tolerance, error)
    rng = np.random.default_rng(151186)
    count = 300
    plan = Plan(modes, positions(rng, len(modes), count), sigma, tolerance, per=11)
    row = noise(rng, 10)
    plan.points.row, plan.points.each = pointer(row), count // len(row)
    weights = noise(rng, count)
    samples, grids = noise(rng, 2, count), noise(rng, 2, plan.grid)

    def evaluate(module):
        result = samples.copy()
        p = ctypes.byref(plan.points)
        w = ctypes.c_void_p(pointer(weights))
        assert module.points_gather(
            p,
            w,
            ctypes.c_void_p(pointer(grids)),
            ctypes.c_void_p(pointer(result)),
            1,
            2,
        )
        spread = np.zeros_like(grids)
        assert module.points_spread(
            p, w, ctypes.c_void_p(pointer(samples)), ctypes.c_void_p(pointer(spread)), 2
        )
        return result, spread

    for got, want in zip(evaluate(separable_points), evaluate(lib), strict=True):
        if card_on_host.TURNS:
            np.testing.assert_array_equal(got, want)
        else:  # Threaded emulation can add contributions in another order.
            assert off(got, want) < 1e-6


def test_pending_touch_bits_cannot_be_borrowed_or_retired(monkeypatch):
    """Interrupt before enqueue, fail, retry, then evict while still in use."""
    import types
    import weakref

    import torch
    from mrlang import _nufft

    stream = types.SimpleNamespace(cuda_stream=1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(_nufft, "_LAST", {})
    published = []

    class Image(_nufft._Points):
        def __init__(self):
            self.device, self.handle = torch.device("cpu"), None
            self.touched = self.seen_on = None
            self.lib = types.SimpleNamespace(
                mrlang_cuda_nufft_bits=lambda _: 128,
                mrlang_cuda_nufft_samples=self.mark,
            )

        def mark(self, handle, told, bits, known, on):
            published.append((bits, known, on))
            if len(published) == 2:
                # A nested producer still needs its own buffer, even on the
                # same stream: this call has not enqueued any writes yet.
                other, ready = self._look(on)
                assert not ready and other.data_ptr() != bits
                return 0
            return 1

        def grid(self):
            return (3, 5, 7), ()

        def _sorted(self, stream, size):
            return None

        def __del__(self):
            pass

    image = Image()
    image.between(False)
    assert published == [(None, False, 1)]
    assert image.between(False) is None and image.touched is None
    image.between(False)
    bits = weakref.ref(image.touched)
    assert published[-1] == (bits().data_ptr(), False, 1)
    _, kept = image.between(False)
    assert published[-1] == (bits().data_ptr(), True, 1)
    stream.cuda_stream = 2
    image.between(False)
    assert published[-1] == (None, False, 2)
    assert image.touched is None and kept[-1] is bits()
    del kept
    assert bits() is None

    # Retargeting transfers a plan, never the masks keyed by old coordinates.
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    donor = Image()
    donor.lib = image.lib
    image.lib.mrlang_cuda_nufft_take = lambda *args: 1
    image.lib.mrlang_cuda_nufft_plan = lambda *args: 0
    image.kind = donor.kind = "cuda"
    image._room = lambda: torch.empty(16)
    image.between(False)
    donor.between(False)
    donor.between(False)
    assert image.touched is not None and donor.touched is not None
    assert image.take(donor) == 1
    assert image.touched is donor.touched is image.seen_on is donor.seen_on is None
