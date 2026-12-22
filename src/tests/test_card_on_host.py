"""The hand-written kernels of pulses and pools as a card runs them, on the CPU
against the CPU's own: loops over blocks and warps, sums and what is kept."""

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _pools, _pulse
from test_pools import LENGTHS, VOXELS, voxels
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


@pytest.mark.parametrize("letters, bound", [("", True), ("B", False), ("B", True)])
def test_pools(letters, bound, pools, monkeypatch):
    tissue = voxels(letters, bound, False, "cpu")
    g = torch.Generator().manual_seed(2)
    along = {k: 0.1 * v * torch.randn(VOXELS, generator=g) for k, v in tissue.items()}
    given = tissue, LENGTHS, letters, bound
    entries = _pools._in_closed_form(*given).shape[1]
    grad = torch.randn((2, 2 + len(LENGTHS), entries, 304), generator=g)

    def everything():
        yield _pools.operators(*given, ("T1", None))
        yield from _pools.operators_and_rates(*given, along)
        yield from _pools.back_to_tissue(*given, grad, along).values()

    host = list(everything())
    monkeypatch.setattr(_pools, "pools_library", lambda kind: Library("pools", pools))
    for a, b in zip(everything(), host, strict=True):
        assert (a - b).norm() < 1e-5 * b.norm()
