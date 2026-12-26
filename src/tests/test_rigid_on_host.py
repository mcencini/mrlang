"""The card's kernels for rigid motion (runtime/cuda/rigid.cu), run on the CPU against
the CPU's own code, which test_rigid.py checks."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _rigid
from mrlang._runtime import rigid_library, runtime
from test_algebra import cplx, rel
from test_rigid import SHOTS, VOXEL, masks, poses

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
    pytest.mark.skipif(rigid_library("cpu") is None, reason="no rigid module"),
]
SHAPE, COILS = (6, 12, 10), 3


@pytest.fixture(scope="module")
def entry(tmp_path_factory):
    lib = card_on_host.library("rigid", tmp_path_factory.mktemp("rigid"))
    # Declared as `_runtime._module` declares a card's: the host's and a stream.
    lib.mrlang_cuda_rigid.argtypes = [
        *rigid_library("cpu").mrlang_cpu_rigid.argtypes,
        ctypes.c_void_p,
    ]
    lib.mrlang_cuda_rigid.restype = ctypes.c_int64
    run = _rigid._on_card(lib.mrlang_cuda_rigid, lambda: b"")
    # The card's transform takes what the host's does.
    return lambda device: (run, runtime("cpu").mrlang_cpu_fft_c2c_f32, True)


@pytest.fixture
def both(entry, monkeypatch):
    """A function's answers from the host's kernels and from the card's."""

    def run(function):
        host = function()
        with monkeypatch.context() as m:
            m.setattr(_rigid, "_entry", entry)
            return host, function()

    return run


def close(pair, within=1e-6):
    for a, b in zip(*pair, strict=True):
        assert rel(b, a) < within


def met(f, d, seed):
    """What a gradient by the shifts ``d`` of ``f`` is taken with: noise, and the change
    of ``f`` along them.  With noise alone the gradient is a sum that nearly cancels,
    and its rounding, 2.4e-6 of it on one processor, says nothing about the kernels."""
    with torch.no_grad():
        change = f(d + 0.1) - f(d)
        noise = cplx(*change.shape, seed=seed)
        return noise + change * (noise.norm() / change.norm())


# The second and third have an axis whose length the kernels leave to the runtime,
# the others odd factors: 31, 11 with 9 and 13, 17 (by a table) and 3 x 9.
SHAPES = [SHAPE, (6, 9, 10), (6, 12, 7), (6, 4, 62), (22, 18, 26), (2, 54, 34)]


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_a_volume_moved(shape, both):
    turns, shifts = poses()
    x, g = cplx(*shape, seed=1), cplx(*shape, seed=2)
    still = shifts[1]

    def pose(d):
        return mr.RigidTransform(shape, VOXEL, turns[1], d)

    def moved():
        at, d = x.clone().requires_grad_(), still.clone().requires_grad_()
        T = pose(d)
        y, z = T(at), T.H(at)
        there, back = (
            torch.autograd.grad(of, (at, d), g, retain_graph=True) for of in (y, z)
        )
        along = _rigid._jvp(lambda x, d: pose(d)(x), (x, still), (x, still))
        return [y.detach(), z.detach(), there[0], back[0], along, there[1], back[1]]

    host, card = both(moved)
    close((host[:5], card[:5]), 2e-6)
    # The gradient by the shift is a sum over all voxels of terms of either sign, whose
    # rounding goes with the size of the terms: it may come out a fourth of what such a
    # sum has on average (22 x 18 x 26), and its error stays.
    for of, a, b in zip((pose, lambda d: pose(d).H), host[5:], card[5:], strict=True):
        by = [
            _rigid._jvp(lambda d, of=of: of(d)(x), (still,), (e,))
            for e in torch.eye(3, dtype=still.dtype)
        ]
        terms = (g.conj() * torch.stack(by)).real.norm()
        assert float((b - a).norm()) < 2e-6 * float(terms)


def lines(kind):
    if kind in ("lattice", "random"):
        return {"masks": masks(kind, SHAPE)}
    # Two slices at once, half a field of view apart, and a factor a line.
    nz, ny, _ = SHAPE
    phases = torch.zeros(nz, nz // 2, dtype=torch.complex64)
    for g in range(nz // 2):
        phases[g, g], phases[g + nz // 2, g] = 1, -1j
    where = [
        [(g, y) for g in range(nz // 2) for y in range(s, ny, SHOTS)]
        for s in range(SHOTS)
    ]
    where = torch.tensor(where)
    more = {"weights": cplx(*where.shape[:2], seed=5)}
    if kind == "a basis":
        more["basis"] = cplx(2, SHOTS, seed=6)
    return {"positions": where, "slice_phase": phases, **more}


@pytest.mark.parametrize("kernels", [False, True])
@pytest.mark.parametrize("room", ["least", "half a volume"])
@pytest.mark.parametrize("kind", ["lattice", "random", "slices", "a basis"])
def test_lines_of_shots(kind, room, kernels, both, monkeypatch):
    maps = cplx(COILS, *SHAPE, seed=1)
    phase = maps[1]
    if kernels:
        scale = torch.rand(SHAPE, generator=torch.Generator().manual_seed(7))
        maps = mr.CoilKernels(cplx(COILS, 4, 5, 4, seed=4), SHAPE, 2.0, scale)
    E = mr.ShotSense(maps, voxel_size=VOXEL, moving_phase=phase, **lines(kind))
    if room == "least":  # a coil at a time
        monkeypatch.setattr(_rigid._ShotLines, "_room", _rigid._ShotLines._least)

    def answers():
        turns, shifts = poses()
        d = shifts.clone().requires_grad_()
        A = E.posed(turns, shifts)
        x, y = cplx(*A.ishape, seed=2), cplx(*A.oshape, seed=3)
        g = met(lambda d: E.posed(turns, d)(x), d, 3)
        (found,) = torch.autograd.grad(E.posed(turns, d)(x), d, g)
        return A(x), A.H(y), A.N(x), found

    close(both(answers), 2e-6)
