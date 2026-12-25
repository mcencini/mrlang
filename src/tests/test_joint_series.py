"""Priors across the frames of a series, a few places along the readout at a time
(mrlang._across): the images are those of all frames in memory."""

import mrlang as mr
import numpy as np
import pytest
import torch
from mrlang import _across

COILS, FRAMES = 3, 5
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def off(got, want):
    return float((got.cpu() - want.cpu()).norm() / want.norm())


def series(shape, real=False, field=False):
    z, y = torch.arange(shape[0])[:, None], torch.arange(shape[1])
    mask = ((z + y) % 2 == 0).float()[:, :, None]
    phase = torch.polar(torch.ones(shape), torch.randn(shape)) if real else None
    A = mr.Sense(cplx(COILS, *shape), mask=mask, phase=phase)
    if field:
        times = 1e-3 * torch.arange(shape[1])[:, None]
        A = mr.FieldCorrected(A, 50 * torch.rand(shape), times)
    x = cplx(2, *shape, seed=1)
    time = torch.tensor([[1, 0.5, 0.2, 0.7, 1], [0, 1, 0.3, 0.1, 0.4]])
    x = torch.einsum("rt,rzyx->tzyx", time.to(x.dtype), x)
    return A, A(x) + 0.3 * cplx(FRAMES, *A.oshape, seed=2)


def low_rank(**how):
    how = {"block": 4, "randshift": True, "seed": 3} | how
    return mr.priors.LocallyLowRank(how.pop("axes", (-3, -2, -1)), 0.05, **how)


HOWS = [
    {},
    {"randshift": False},
    {"block": (2, 4, 5)},
    {"axes": (-2, -1)},
    {"axes": (-3, -2), "joint_axes": 0},  # not along the readout
    {"scaled": False},
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("passes", [1, 3])
@pytest.mark.parametrize("nx", [24, 26, 27])  # with a last block over the edge
@pytest.mark.parametrize("how", HOWS, ids=str)
def test_low_rank_blocks_as_with_all_frames_in_memory(
    how, nx, passes, device, monkeypatch
):
    A, y = series((4, 8, nx))
    b, iters = A.H(y), 6
    want = mr.fista(A.N, b, low_rank(**how), step=0.01, iters=iters)
    split = [(0, 6)] if passes == 1 else [(0, 1), (1, 4), (4, 6)]
    monkeypatch.setattr(_across._Sweep, "passes", lambda *_: split)
    given = dict(prepare=A.H, step=0.01, iters=iters, device=device)
    got = mr.joint_series(A.N, y, low_rank(**how), **given)
    assert off(got, want) < 2e-6
    assert off(want, b * float((want * b.conj()).sum().real / b.norm() ** 2)) > 0.01


@pytest.mark.parametrize("real, field", [(True, False), (False, True), (True, True)])
def test_a_known_phase_and_a_field_map(real, field):
    A, y = series((4, 8, 18), real, field)
    how = {"iters": 5, "continuation": 0.5, "pqr": (0.05, 0.5, 4.0)}
    want = mr.fista(A.N, A.H(y), low_rank(), step=0.01, **how)
    got = mr.joint_series(A.N, y, low_rank(), prepare=A.H, step=0.01, **how)
    assert off(got, want) < 2e-6


def test_priors_that_leave_the_places_apart(tmp_path):
    A, y = series((4, 8, 30))
    b = A.H(y)
    np.save(tmp_path / "y.npy", y.numpy())
    y = np.load(tmp_path / "y.npy", mmap_mode="r")
    tv = mr.priors.TotalVariation(0, 2.0)
    how = {"iters": 60, "cg_iters": 60, "cg_tol": 0.0}
    want = mr.admm(A.N, b, tv, **how)
    path = tmp_path / "x.npy"
    got = mr.joint_series(A.N, y, tv, path, prepare=A.H, scratch=str(tmp_path), **how)
    assert isinstance(got, np.memmap)
    assert off(torch.from_numpy(np.load(path)), want) < 3e-4
    l1 = mr.priors.L1(0.5, joint_axes=0)
    want = mr.fista(A.N, b, l1, step=0.01, iters=5)
    got = mr.joint_series(A.N, b, l1, step=0.01, iters=5)
    assert off(got, want) < 2e-6


def test_the_memory_allowed_decides_on_the_passes():
    A, y = series((4, 8, 64))
    few = _across._few(mr._layout._flat(A.N), None, A.H(y[0]), torch.device("cpu"))
    steps = [(0.01, 0.01)] * 20
    sweep = _across._Sweep(
        few, low_rank().moved((0, 3, 1, 2)), (5, 64, 4, 8), steps, (1, 1, 4)
    )
    place = 8 * 5 * 4 * 8
    assert sweep.passes(1 << 40) == [(0, 20)]
    for room in (60, 100, 150):
        passes = sweep.passes(room * place)
        assert [p[0] for p in passes[1:]] == [p[1] for p in passes[:-1]]
        assert all(3 * sweep.held(*p) + 12 <= room for p in passes)
        assert len(passes) > 1
    # Every place is brought, stepped as often as there are iterations, and done.
    seen = {"bring": 0, "step": 0, "done": 0}
    for what, *_, places in sweep.order(0, 20):
        seen[what] += len(places)
    assert seen == {"bring": 64, "step": 64 * 20, "done": 64}


def test_what_it_cannot_do_is_refused():
    A, y = series((4, 8, 12))
    with pytest.raises(ValueError, match="leave the places"):
        mr.joint_series(A.N, y, mr.priors.Wavelet((-1,), 0.1), prepare=A.H)
    with pytest.raises(ValueError, match="overlap"):
        mr.joint_series(A.N, y, low_rank(overlapping=True), prepare=A.H)
    with pytest.raises(ValueError, match="joint_axes"):
        mr.joint_series(A.N, y, low_rank(axes=(-3, -2)), prepare=A.H)
    traj = torch.rand(6, 30, 3) * 4 - 2
    N = mr.Sense(cplx(COILS, 4, 8, 12), traj=traj).N
    with pytest.raises(ValueError, match="places along the readout"):
        mr.joint_series(N, y, low_rank())
    with pytest.raises(TypeError, match="tol"):
        mr.joint_series(A.N, y, low_rank(), prepare=A.H, tol=1e-3)
