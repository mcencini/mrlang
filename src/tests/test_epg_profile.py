"""Runtime premises of the generated CPU EPG profile gathers."""

import math

import pytest
import torch
from mrlang import _adjoint, _epg


def _case():
    # A two-knot hard pulse in the last shape, made without a pulse library.
    t = _epg.Train().pulse(1.0).sample().tables(1)
    t.phased = True
    t.factors.fill_(1)
    t.pulse_ints = torch.nn.functional.pad(t.pulse_ints, (0, 1), value=1)
    t.pulse_values = torch.nn.functional.pad(t.pulse_values, (0, 1), value=1)
    t.profile = torch.zeros(1, 2, 2, 8)
    t.profile[0, 1, 0, 0] = 1.0
    t.profile[0, 1, 1, 0] = math.cos(0.5)
    t.profile[0, 1, 1, 3] = -math.sin(0.5)
    b1 = torch.tensor([-1.0, 0, 1, 2, 3]).repeat_interleave(2)[1::2]
    tissue = dict(T1=torch.full_like(b1, 1000), T2=torch.full_like(b1, 100), B1=b1)
    return t, tissue, torch.empty(1, 5, dtype=torch.complex64)


def test_cpu_profile_clamps_at_both_ends():
    t, tissue, out = _case()
    _epg.simulate(t, tissue, out)
    expected = -1j * tissue["B1"].clamp(0, 1).sin()
    torch.testing.assert_close(out[0], expected)
    tissue["B1"] = torch.tensor(1.0).expand(5)
    _epg.simulate(t, tissue, out)
    torch.testing.assert_close(out, expected[-1].expand_as(out))


@pytest.fixture()
def no_launch(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("invalid inputs reached a kernel")

    for mod in (_epg, _adjoint):
        monkeypatch.setattr(mod, "kernel", lambda *args: object())
        monkeypatch.setattr(mod, "call", fail)


@pytest.mark.parametrize("index", [-1, 2])
@pytest.mark.parametrize("back", [False, True])
def test_cached_shape_ids_are_rechecked(no_launch, index, back):
    t, tissue, out = _case()
    with torch.inference_mode():
        t.pulse_ints = t.pulse_ints.clone()
        cached = t.on(out.device, None)
        cached[0][0, 5] = index
        with pytest.raises(ValueError, match="shape index"):
            if back:
                _adjoint._generated(t, tissue, out[:, None], "profile")
            else:
                _epg.simulate(t, tissue, out)


@pytest.mark.parametrize(
    "bad",
    [
        torch.empty(2, 1, 8),
        torch.empty(2, 2, 7),
        torch.empty(2, 2, 8, 1),
        torch.empty(2, 2, 8, dtype=torch.float64),
        torch.empty(2, 2, 16)[..., ::2],
        torch.frombuffer(bytearray(129), offset=1, dtype=torch.float32).view(2, 2, 8),
    ],
)
def test_invalid_profile_descriptor(no_launch, bad):
    t, tissue, out = _case()
    t._profiles = {("cpu", False): bad}
    with pytest.raises(ValueError, match="EPG profile"):
        _epg.simulate(t, tissue, out)


@pytest.mark.parametrize(
    "where, value",
    [
        ("B1", math.nan),
        ("B1", math.inf),
        ("B1", 3e38),
        (1, math.nan),
        (8, 0),
        (8, math.inf),
    ],
)
def test_undefined_knot_is_refused(no_launch, where, value):
    t, tissue, out = _case()
    if where == "B1":
        tissue["B1"][-1] = value
    else:
        t.pulse_values[0, where] = value
    with pytest.raises(ValueError, match="EPG profile knot"):
        _epg.simulate(t, tissue, out)


@pytest.mark.parametrize("bad", ["shape", "scale", "rows", "voxels"])
def test_profile_input_capacity(no_launch, bad):
    t, tissue, out = _case()
    if bad == "shape":
        t.pulse_ints = t.pulse_ints[:, :5]
    if bad == "scale":
        t.pulse_values = t.pulse_values[:, :8]
    if bad == "rows":
        t.pulse_values = t.pulse_values.repeat(2, 1)
    if bad == "voxels":
        tissue["B1"] = tissue["B1"][:-1]
    with pytest.raises(ValueError, match="EPG"):
        _epg.simulate(t, tissue, out)


@pytest.mark.parametrize("bad", ["index", "pair", "drive"])
def test_transmit_table_is_checked(no_launch, bad):
    t, tissue, out = _case()
    t.pulse_ints = torch.nn.functional.pad(t.pulse_ints, (0, 1))
    tissue.update(drive=torch.ones(5, 1), drive_phase=torch.zeros(5, 1))
    if bad == "index":
        t.pulse_ints[0, 6] = 1
    if bad == "pair":
        t.pulse_ints[0, 0] |= _epg.ARRAY
    if bad == "drive":
        tissue["drive"][0, 0] = math.nan
    with pytest.raises(ValueError, match="EPG"):
        _epg.simulate(t, tissue, out)


def test_last_float_knot_still_has_a_signed_far_slope():
    # Simulate the largest legal descriptor without allocating eight GiB.
    bins = 2**28
    last = torch.tensor(bins - 1, dtype=torch.int32).float()
    raw = last.to(torch.int32)
    assert int(raw) == bins
    assert int(raw.clamp_max(bins - 2) * 8 + 15) == 2**31 - 1


def test_whole_profile_and_transmit_extent():
    t, tissue, out = _case()
    t.pulse_ints = torch.nn.functional.pad(t.pulse_ints, (0, 2))
    t.pulse_ints[0, 0] |= _epg.ARRAY
    profile = t.profile.repeat(2, 1, 1, 1)
    args = t.on(out.device, None), profile, tissue["B1"], 5
    _epg._check_profile(*args, torch.ones(6, 5), pools=True, whole=True)
    with pytest.raises(ValueError, match="transmit"):
        _epg._check_profile(*args, torch.ones(4, 5), pools=True, whole=True)
    with pytest.raises(ValueError, match="profile"):
        _epg._check_profile(*args, None, pools=True)
