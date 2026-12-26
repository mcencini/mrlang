"""The hand-written kernels of pulses and pools as a card runs them, on the CPU
against the CPU's own: loops over blocks and warps, sums and what is kept."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _pools, _pulse
from test_pools import KINDS, LENGTHS, VOXELS, voxels
from test_pulse import DT, SAMPLES, case

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    # An installed wheel is tested without the repository around it.
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]


@pytest.fixture(scope="module")
def pulse(tmp_path_factory):
    return card_on_host.build("pulse", tmp_path_factory.mktemp("pulse"))


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    return card_on_host.build("pools", tmp_path_factory.mktemp("pools"))


class Library:
    """Host tensors go to the card's kernels."""

    def __init__(self, name, fn):
        setattr(self, f"mrlang_cpu_{name}", lambda *given: fn(*given, None))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pulses(dtype, pulse, monkeypatch):
    given = {
        k: v.repeat(5, 1)[:150] if k == "positions" else v
        for k, v in case(dtype=dtype).items()
    }  # noqa: E501
    for k in ("off_resonance", "maps"):
        given[k] = given[k].repeat(*(1,) * (given[k].ndim - 1), 5)[..., :150]
    more = {"T1": torch.linspace(0.5, 40, 150), "T2": torch.linspace(0.2, 20, 150)}

    def everything():
        for play, inputs in ((mr.spinors, given), (mr.play_pulse, {**given, **more})):
            leaves = {k: v.clone().requires_grad_() for k, v in inputs.items()}
            if play is mr.spinors:
                leaves["dt"] = torch.linspace(DT, 3 * DT, SAMPLES).requires_grad_()
            out = play(**{"dt": DT, **leaves})
            out = torch.cat(out) if isinstance(out, tuple) else out
            yield out.detach()
            by = torch.cos(torch.arange(out.numel(), dtype=dtype)).view(out.shape)
            yield from torch.autograd.grad(out, list(leaves.values()), by.to(out.dtype))

    host = list(everything())
    room = _pulse._room
    monkeypatch.setattr(_pulse, "_room", lambda kind, *a: room("cuda", *a))
    monkeypatch.setattr(_pulse, "pulse_library", lambda kind: Library("pulse", pulse))
    monkeypatch.setattr(_pulse, "ROOM", 1)  # so 128 points at a time, then 22
    for a, b in zip(everything(), host, strict=True):
        assert (a - b).norm() < (1e-5 if dtype == torch.float32 else 1e-12) * b.norm()


@pytest.mark.parametrize("letters, bound", KINDS)
def test_pools(letters, bound, pools, monkeypatch):
    tissue = voxels(letters, bound, False, "cpu")
    g = torch.Generator().manual_seed(2)
    along = {k: 0.1 * v * torch.randn(VOXELS, generator=g) for k, v in tissue.items()}
    given = tissue, LENGTHS, letters, bound
    entries = _pools._compiled(*given).shape[1]
    grad = torch.randn((2, 2 + len(LENGTHS), entries, 304), generator=g)

    def everything():
        yield _pools.operators(*given, ("T1", None))
        yield from _pools.operators_and_rates(*given, along)
        yield from _pools.back_to_tissue(*given, grad, along).values()

    host = list(everything())
    monkeypatch.setattr(_pools, "pools_library", lambda kind: Library("pools", pools))
    for a, b in zip(everything(), host, strict=True):
        assert (a - b).norm() < 1e-5 * b.norm()


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    return card_on_host.library(
        "epg_adjoint", tmp_path_factory.mktemp("adjoint"), "-O1"
    )


@pytest.mark.parametrize("states", [6, 12, 20, 30])
@pytest.mark.parametrize("kind", ["one axis", "two", "shaped", "diffusion and flow"])
def test_the_sweep_back_through_a_train(kind, states, sweep, monkeypatch):
    """With few orders in registers and with more on the stack."""
    from mrlang import _adjoint

    n, rows, axes = 150, 40, kind != "one axis"
    T1, T2 = torch.linspace(300, 2500, n), torch.linspace(20, 300, n)
    maps = {"T1": T1, "T2": T2, "B1": torch.linspace(0.7, 1.2, n)}
    if axes:
        maps["B0"] = torch.linspace(-30, 40, n)
    if kind == "diffusion and flow":
        maps["D"] = torch.linspace(0, 3e-9, n)
        maps["velocity"] = torch.linspace(-0.1, 0.1, n)
    shape = mr.PulseShape(torch.hann_window(64), 1e-3) if kind == "shaped" else None

    def gradients():
        given = {k: v.clone().requires_grad_() for k, v in maps.items()}
        flips = torch.linspace(0.3, 1.2, rows).requires_grad_()
        times = torch.linspace(4e-3, 9e-3, rows).requires_grad_()
        train = mr.Train().invert(0.95).wait(10e-3)
        for i in range(rows):
            train.pulse(flips[i], 0.4 * i * i * axes, shape).wait(times[i] / 2)
            train.sample(0.4 * i * i * axes).wait(times[i] / 2)
            train.spoil() if i % 13 == 12 else train.dephase(1 + (i % 7 == 6))
        size = {"crusher_dephasing_rad": 12.0, "voxel_size_m": 1e-3}
        y = mr.EPGSequence(train, states=states, **size)(**given)
        by = torch.polar(torch.ones(y.numel()), torch.arange(float(y.numel())))
        by = by.view(y.shape)
        return torch.autograd.grad(y, [flips, times, *given.values()], by)

    host, calls = gradients(), []

    class Card:
        def mrlang_cpu_epg_adjoint(self, problem, groups, dual, threads):
            p, at_once = problem._obj, 128
            numbers = 3 * p.sets * p.states * (1 + dual)
            kept = (-(-p.rows // p.stretch) + p.stretch) * numbers
            slots = torch.empty(at_once * kept)
            entries = p.rows * _adjoint.PER_ROW + p.samples * _adjoint.PER_SAMPLE
            shape = at_once // 32, entries, 1 + dual
            sums, into = torch.zeros(shape, dtype=torch.float64), p.by_train
            p.trajectory, p.by_train = slots.data_ptr(), sums.data_ptr()
            run = sweep.mrlang_cuda_epg_adjoint
            run.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32]
            run.argtypes += [ctypes.c_void_p]
            assert run(ctypes.byref(p), at_once, dual, None) == 0
            total = sums.sum(0)
            ctypes.memmove(into, total.data_ptr(), 8 * total.numel())
            calls.append(p.states)

    monkeypatch.setattr(_adjoint, "adjoint_library", lambda kind: Card())
    card = gradients()
    assert calls == [states]
    for a, b in zip(card, host, strict=True):
        assert (a - b).norm() < 1e-4 * b.norm()
