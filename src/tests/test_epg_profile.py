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


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "back, derivative", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("shims", [False, True])
def test_checked_tensors_reach_generated_entry(
    monkeypatch, native, back, derivative, shims
):
    """Observe the actual launch packet with a recording kernel."""
    import ctypes

    from mrlang import _call

    if native:
        if _call.extension() is None:
            pytest.skip("needs the native CPU argument packer")
    else:
        monkeypatch.setattr(_call, "extension", lambda: None)
    monkeypatch.setattr(_epg, "REPEATED", False)
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    t, tissue, out = _case()
    kind = "profile" + "+flow+diffusion+shims" * shims
    if shims:
        t.pulse_ints = torch.nn.functional.pad(t.pulse_ints, (0, 1))
        tissue["drive"] = torch.ones(5, 1)
        tissue["drive_phase"] = torch.zeros(5, 1)
    # Force nonzero view offsets in addition to the strided B1 input.
    t.pulse_ints = torch.cat([t.pulse_ints] * 2)[1:]
    t.pulse_values = torch.cat([t.pulse_values] * 2)[1:]
    t.profile = torch.cat([t.profile] * 2)[1:]
    module = _adjoint if back else _epg
    checked = {}
    received = []
    check = module._check_profile
    extra = {}
    if derivative:
        amp = out.new_ones(10)[1::2]
        chain = torch.ones(2, 10)[:, 1::2]
        jac = out.new_empty((1, 3, 8))[:, 1:, 1:6]
        extra = dict(wrt=("T1", "T2"), amplitude=amp, chain=chain, jacobian=jac)

    def observe(fixed, profile, b1, voxels, driven, *args, **kwargs):
        check(fixed, profile, b1, voxels, driven, *args, **kwargs)
        assert not checked and voxels == 5
        inputs = {0: fixed[0], 7: fixed[1], 47: b1, 67 + 10 * shims: profile}
        if shims:
            inputs[86] = driven
        if derivative:
            ar, ai = torch.view_as_real(amp).unbind(-1)
            inputs.update(
                {
                    84 + 17 * shims: ar,
                    89 + 17 * shims: ai,
                    94 + 17 * shims: chain,
                    101 + 17 * shims: torch.view_as_real(jac).flatten(-2),
                }
            )
        for start, tensor in inputs.items():
            ptr = tensor.data_ptr()
            checked[start] = (ptr, ptr, 0, *tensor.shape, *tensor.stride())

    words = 84 + 17 * shims + (22 + 7 * shims) * back + 26 * derivative

    @ctypes.CFUNCTYPE(None, *([ctypes.c_int64] * words))
    def record(*packet):
        received.append(packet)

    def kernel(form, *args):
        wrt = (0, 1) if derivative else ()
        assert form == _epg.epg_form(wrt, True, True, False, 0, kind, back=back)
        return record

    class Recorded(Exception):
        pass

    def launch(fn, *given, kind):
        assert checked and kind == "cpu" and fn is record
        # Check arity before dispatching to the fixed-size ctypes callback.
        assert (
            sum(3 + 2 * t.ndim if isinstance(t, torch.Tensor) else 1 for t in given)
            == words
        )
        _call.call(fn, *given, kind=kind)
        raise Recorded  # No kernel outputs to consume.

    monkeypatch.setattr(module, "_check_profile", observe)
    monkeypatch.setattr(module, "kernel", kernel)
    monkeypatch.setattr(module, "call", launch)
    with pytest.raises(Recorded):
        if back:
            _adjoint._generated(t, tissue, out[:, None], kind)
        else:
            _epg.simulate(t, tissue, out, **extra)
    (packet,) = received
    assert packet[81 + 17 * shims] == 2 * out.shape[-1]
    for start, descriptor in checked.items():
        assert packet[start : start + len(descriptor)] == descriptor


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


def _repeat_case():
    t, tissue, out = _case()
    n = 12
    t.pulse_ints = t.pulse_ints.repeat(n, 1)
    t.pulse_ints[:, 2] += torch.arange(n)
    t.pulse_ints[:, 4] += torch.arange(n)
    t.pulse_values = t.pulse_values.repeat(n, 1)
    t.sample_ints = t.sample_ints.repeat(n, 1)
    t.sample_ints[:, 2] += torch.arange(n)
    t.sample_times = t.sample_times.repeat(n, 1)
    t.factors = t.factors.repeat(n)
    t.profile = t.profile.repeat(2, 1, 1, 1)
    return t, tissue, out.repeat(n, 1)


@pytest.mark.parametrize("single", [True, False])
def test_generated_pulse_row_views(single, monkeypatch):
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    monkeypatch.setattr(_epg, "REPEATED", False)
    t, tissue, out = _case() if single else _repeat_case()
    t.profile = t.profile[:1]
    expected = torch.empty_like(out)
    _epg.simulate(t, tissue, expected)

    # Offset into storage with extra columns per row. A singleton row may
    # have a noncanonical stride while remaining contiguous.
    def view(tensor):
        padded = torch.nn.functional.pad(tensor, (0, 3, 1, 0))[1:]
        if single:
            padded = padded.as_strided(padded.shape, (0, 1))
        assert padded.is_contiguous() and padded.storage_offset() > 0
        return padded

    t.pulse_ints, t.pulse_values = view(t.pulse_ints), view(t.pulse_values)
    if single:
        t.pulse_ints[:, 5] = 0
        selected = t.profile[:, 1:]
        t.profile = selected.as_strided(selected.shape, (0, 0, 8, 1))
        assert t.profile.is_contiguous() and t.profile.storage_offset() > 0
    _epg.simulate(t, tissue, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    t.pulse_ints[-1, 5] = 2
    with pytest.raises(ValueError, match="shape index"):
        _epg.simulate(t, tissue, out)


@pytest.fixture()
def native(monkeypatch):
    from mrlang import _repeats

    class Fail:
        profile_check = None

        def __getattr__(self, name):
            pytest.fail(f"invalid profile reached {name}")

    monkeypatch.setattr(_repeats, "repeats_library", lambda kind: Fail())
    monkeypatch.setattr(_adjoint, "adjoint_library", lambda kind: Fail())
    return _repeats


@pytest.mark.parametrize("bad", ["shape", "nan", "knots", "array", "tangent"])
def test_handwritten_adjoint_rejects_bad_profile(native, bad):
    t, tissue, out = _case()
    direction = None
    if bad == "shape":
        t.pulse_ints[0, 5] = -1
    if bad == "nan":
        tissue["B1"][-1] = torch.nan
    if bad == "knots":
        t.profile = t.profile[:, :, :1]
    if bad == "array":
        t.pulse_ints[0, 0] |= _epg.ARRAY
    if bad == "tangent":
        direction = {"B1": torch.ones(4)}
    with pytest.raises(ValueError, match="EPG"):
        _adjoint.adjoint(t, tissue, torch.ones_like(out), direction)


@pytest.mark.parametrize("bad", ["shape", "nan", "knots", "period", "rotations"])
def test_repeat_shortcut_rechecks_profile_cache(native, bad):
    t, tissue, out = _repeat_case()
    assert native.period_of(t) is not None
    native._made(t, out.device, None, None, out.shape[1])
    if bad == "shape":
        t.pulse_ints[0, 5] = 2
    if bad == "nan":
        tissue["B1"][-1] = torch.nan
    if bad == "knots":
        rotation, profile = t._repeats[out.device]
        t._repeats[out.device] = rotation, profile[:, :, :1].contiguous()
    if bad == "period":
        t._repeats["period"] = 0, 1, 13, 1
    if bad == "rotations":
        del tissue["B1"]
        rotation, profile = t._repeats[out.device]
        t._repeats[out.device] = rotation[:1], profile
    with pytest.raises(ValueError, match="EPG"):
        native.simulated(t, tissue, out, None, (), None, None, None)


def test_repeat_shortcut_guards_before_interpolation(native, monkeypatch):
    t, tissue, out = _repeat_case()
    t.pulse_ints[:, 5] = -1
    monkeypatch.setattr(native, "_rotations", lambda *args: pytest.fail("unvalidated"))
    with pytest.raises(ValueError, match="shape index"):
        native.simulated(t, tissue, out, None, (), None, None, None)


@pytest.mark.parametrize("mapped", [True, False])
def test_repeat_shortcut_matches_generated_cpu(mapped, monkeypatch):
    from mrlang import _repeats

    if _repeats.repeats_library("cpu") is None:
        pytest.skip("needs CPU repeats module")
    t, tissue, out = _repeat_case()
    if not mapped:
        del tissue["B1"]
    assert _repeats.simulated(t, tissue, out, None, (), None, None, None)
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    monkeypatch.setattr(_epg, "REPEATED", False)
    ref = torch.empty_like(out)
    _epg.simulate(t, tissue, ref)
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=2e-5)


def test_handwritten_adjoint_matches_generated_cpu():
    if _adjoint.adjoint_library("cpu") is None:
        pytest.skip("needs CPU adjoint module")
    t, tissue, out = _case()
    tissue["B1"] = torch.linspace(0.1, 0.9, out.shape[1])
    cotangent = torch.full_like(out, 1 + 1j)
    direct = _adjoint.adjoint(t, tissue, cotangent)
    generated = _adjoint._back(t, tissue, cotangent[:, None])
    torch.testing.assert_close(direct, generated, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("bad", ["array", "low", "high", "scale", "nan", "large"])
def test_repeat_native_and_tensor_preflight_agree(bad):
    from mrlang import _repeats

    lib = _repeats.repeats_library("cpu")
    if lib is None or lib.profile_check is None:
        pytest.skip("needs CPU repeats module with fused checks")
    t, tissue, out = _repeat_case()
    b1 = tissue["B1"].contiguous()
    assert _repeats.period_of(t) is not None
    if bad == "array":
        t.pulse_ints[-1, 0] |= _epg.ARRAY
    if bad == "low":
        t.pulse_ints[-1, 5] = -1
    if bad == "high":
        t.pulse_ints[-1, 5] = 2
    if bad == "scale":
        t.pulse_values[-1, 8] = 0
    if bad == "nan":
        b1[-1] = torch.nan
    if bad == "large":
        t.pulse_values[-1, 1] = 1e38
    for check in (None, lib.profile_check):
        with pytest.raises(ValueError, match="EPG"):
            _repeats._made(t, out.device, None, b1, b1.numel(), check)


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize(
    "change", ["profile", "flip", "shape", "rebind", "rotation", "copy", "replace"]
)
def test_repeat_rotations_follow_the_latest_inputs(inference, change):
    from mrlang import _repeats

    if _repeats.repeats_library("cpu") is None:
        pytest.skip("needs CPU repeats module")
    with torch.inference_mode(inference):
        t, tissue, out = _repeat_case()
        del tissue["B1"]
        # A non-contiguous source forces an independently stored profile.
        base = t.profile.repeat_interleave(2, dim=-1)
        t.profile = base[..., ::2]

        def run():
            assert _repeats.simulated(t, tissue, out, None, (), None, None, None)
            return t._repeats[out.device][0]

        before = run()
        assert run() is before
        expected = out.clone()
        if change == "profile":
            base[:, 1, 1, 0] = 0.6
        if change == "replace":
            t.profile = t.profile.clone()
            t.profile[:, 1, 1, 0] = 0.6
        if change == "flip":
            t.pulse_values[:, 1].mul_(0.5)
        if change == "shape":
            t.pulse_ints[:, 5] = 0
        if change == "rebind":
            t.pulse_values = t.pulse_values.clone()
            t.pulse_values[:, 5] = -1
        if change == "copy":
            t.profile_on(out.device, whole=True).zero_()
        if change == "rotation":
            # The cached result is a separate dependency, even if its own
            # sources are still unchanged.
            before.zero_()
        after = run()
        assert after is not before
        assert run() is after
        assert torch.equal(out, expected) == (change in ("rotation", "copy"))
        torch.testing.assert_close(
            after, _repeats._rotations(t.pulse_ints, t.pulse_values, t.profile)
        )
        # Independent generated simulation, with the repeat shortcut disabled.
        fresh = torch.empty_like(out)
        from unittest.mock import patch

        with (
            patch.object(_epg, "simulated", return_value=False),
            patch.object(_epg, "REPEATED", False),
        ):
            _epg.simulate(t, tissue, fresh)
        torch.testing.assert_close(out, fresh, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("inference", [False, True])
def test_repeat_period_invalidated_and_restored(inference):
    from mrlang import _repeats

    with torch.inference_mode(inference):
        t, tissue, out = _repeat_case()
        period = _repeats.period_of(t)
        assert period is not None
        _repeats._made(t, out.device, None, None, out.shape[-1])
        values = t.pulse_values.clone()
        t.pulse_values[:, 1] = torch.linspace(0.1, 1, t.pulse_values.size(0))
        assert _repeats.period_of(t) is None
        assert out.device not in t._repeats
        t.pulse_values.copy_(values)
        assert _repeats.period_of(t) == period


def test_mapped_and_individual_positions_do_not_reuse_whole_rotations():
    from mrlang import _repeats

    t, tissue, out = _repeat_case()
    t.profile[0, 1, 1, 0] = 0.6
    _repeats.period_of(t)
    _, none, _, _ = _repeats._made(t, out.device, None, tissue["B1"].contiguous(), 5)
    assert none is None
    _, both, _, _ = _repeats._made(t, out.device, None, None, 5)
    for position, one in enumerate(t.across_slice()):
        _, rotation, _, _ = _repeats._made(one, out.device, None, None, 5)
        torch.testing.assert_close(rotation, both[position : position + 1])


def test_removed_profile_drops_derived_tables():
    from mrlang import _repeats

    t, _, out = _repeat_case()
    t.across_slice()
    _repeats._made(t, out.device, None, None, 5)
    assert t._repeats and t._across and t._profiles
    old = t.profile
    t.profile = None
    with pytest.raises(ValueError, match="active profile"):
        t.profile_on(out.device, whole=True)
    for name in ("_across", "_profiles", "_repeats", "_inputs"):
        assert not hasattr(t, name)
    t.profile = old.clone()
    assert t.profile_on(out.device, whole=True) is t.profile


@pytest.mark.parametrize("parts", [1, 3])
def test_empty_projection_before_dispatch(no_launch, monkeypatch, parts):
    t, tissue, out = _repeat_case()
    t.parts = parts
    monkeypatch.setattr(_epg, "REPEATED", False)
    monkeypatch.setattr(_epg, "simulated", lambda *args: pytest.fail("shortcut called"))
    out.fill_(3 + 4j)
    _epg.simulate(t, tissue, out[:0], basis=torch.empty(12 // parts, 0))
    assert (out == 3 + 4j).all()


@pytest.mark.parametrize(
    "shape,parts,rows",
    [((12, 0), 1, 1), ((12,), 1, 1), ((4, 3), 3, 12), ((3, 2), 3, 6), ((12, 3), 0, 0)],
)
def test_bad_projection_before_dispatch(no_launch, monkeypatch, shape, parts, rows):
    t, tissue, out = _repeat_case()
    t.parts = parts
    monkeypatch.setattr(_epg, "REPEATED", False)
    monkeypatch.setattr(_epg, "simulated", lambda *args: pytest.fail("shortcut called"))
    with pytest.raises(ValueError, match="EPG projection"):
        _epg.simulate(t, tissue, out[:rows], basis=torch.empty(shape))


@pytest.mark.parametrize("parts,cols,voxels", [(1, 1, 3), (3, 3, 17), (3, 9, 33)])
def test_generated_projection_row_order(monkeypatch, parts, cols, voxels):
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    monkeypatch.setattr(_epg, "REPEATED", False)
    t, _, _ = _repeat_case()
    t.parts = parts
    t.profile = t.profile[:1]
    b1 = torch.linspace(0.1, 1, voxels)
    tissue = dict(T1=torch.full_like(b1, 1000), T2=torch.full_like(b1, 100), B1=b1)
    whole = torch.empty(t.samples, voxels, dtype=torch.complex64)
    _epg.simulate(t, tissue, whole)
    x = torch.arange(t.samples // parts * cols).view(-1, cols).float()
    basis = torch.complex(x.cos(), x.sin())
    expected = torch.einsum("sc,psv->cpv", basis.conj(), whole.view(parts, -1, voxels))
    padded = torch.full((parts * cols + 2, voxels + 3), -333 + 42j)
    reference = padded.clone()
    reference[1:-1, 1:-2] = expected.flatten(0, 1)
    _epg.simulate(t, tissue, padded[1:-1, 1:-2], basis=basis)
    torch.testing.assert_close(padded, reference)


@pytest.mark.parametrize("repetitions", [1, "auto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_empty_sequence_projection(no_launch, repetitions, dtype):
    import mrlang as mr

    sequence = mr.MRF([10.0, 40.0, 60.0], 12.0, TI=20.0, repetitions=repetitions)
    basis = torch.empty(0, sequence.tables.samples, dtype=dtype)
    model = sequence.operator((5,), "T1", "T2", basis=basis)
    x = model.initial(1 - 0.5j, T1=900.0, T2=80.0).requires_grad_()
    expected = torch.empty(0, 5, dtype=torch.complex64)
    y = model(x)
    torch.testing.assert_close(y, expected)
    y.real.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    derivative = model.linearize(x)
    torch.testing.assert_close(derivative(x.detach()), expected)
    torch.testing.assert_close(derivative.H(expected), torch.zeros_like(x))
    updated, again = model._approximate(x, derivative)
    torch.testing.assert_close(updated, expected)
    torch.testing.assert_close(again.H(expected), torch.zeros_like(x))


@pytest.mark.parametrize(
    "bad",
    ["rows", "columns", "chain", "amplitude", "width", "stride", "overlap", "storage"],
)
def test_profile_derivative_rejects_bad_descriptor_before_dispatch(
    no_launch, monkeypatch, bad
):
    t, tissue, out = _repeat_case()
    monkeypatch.setattr(_epg, "REPEATED", False)
    monkeypatch.setattr(_epg, "simulated", lambda *args: pytest.fail("shortcut called"))
    jac = out.new_empty((12, 2, 5))
    chain = torch.ones(2, 5)
    amplitude = out.new_ones(5)
    if bad == "rows":
        out = out[:1]
    elif bad == "columns":
        jac = jac[:, :1]
    elif bad == "chain":
        chain = chain[:, :4]
    elif bad == "amplitude":
        amplitude = amplitude[:1]
    elif bad == "storage":
        chain.untyped_storage().resize_(4)
    elif bad == "width":
        jac = jac.to(torch.complex128)
    elif bad == "stride":
        jac = out.new_empty((12, 2, 10))[..., ::2]
    else:
        jac = jac[:, :1].expand_as(jac)
    with pytest.raises(ValueError, match="EPG"):
        _epg.simulate(
            t,
            tissue,
            out,
            wrt=("T1", "T2"),
            chain=chain,
            amplitude=amplitude,
            jacobian=jac,
        )


@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize(
    "bad",
    [
        "outputs",
        "wrapper",
        "next_row",
        "signal_chain",
        "jac_chain",
        "signal_amp",
        "jac_amp",
    ],
)
def test_profile_derivative_rejects_alias_before_dispatch(
    no_launch, monkeypatch, bad, repeated
):
    t, tissue, out = _repeat_case()
    monkeypatch.setattr(_epg, "REPEATED", repeated)
    monkeypatch.setattr(_epg, "simulated", lambda *args: pytest.fail("shortcut called"))
    jac = out.new_empty((12, 2, 5))
    chain = torch.ones(2, 5)
    amplitude = out.new_ones(5)
    if bad == "outputs":
        out = jac[:, 1]
    elif bad == "wrapper":
        # Separate storage identities, overlapping byte addresses.
        out = torch.frombuffer(jac.numpy(), dtype=jac.dtype, count=60).view_as(out)
    elif bad == "next_row":
        backing = out.new_empty(12 * 15 + 1)
        jac = backing.as_strided((12, 2, 5), (15, 5, 1))
        out = backing.as_strided((12, 5), (15, 1), 11)
    elif bad == "signal_chain":
        chain = out.real[-2:]
    elif bad == "jac_chain":
        chain = jac.imag[-1]
    elif bad == "signal_amp":
        amplitude = out[-1]
    else:
        amplitude = jac[-1, -1]
    with pytest.raises(ValueError, match="overlapping EPG"):
        _epg.simulate(
            t,
            tissue,
            out,
            wrt=("T1", "T2"),
            chain=chain,
            amplitude=amplitude,
            jacobian=jac,
        )


@pytest.mark.parametrize("voxels", [1, 7, 17, 33])
@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("first", [False, True])
def test_generated_profile_jacobian_padded_and_strided(
    monkeypatch, voxels, projected, first
):
    monkeypatch.setattr(_epg, "REPEATED", False)
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    t, _, _ = _repeat_case()
    t.profile = t.profile[:1]
    t.pulse_values[1:, 0] = 0.02
    b1 = torch.linspace(0.5, 1, voxels)
    tissue = dict(T1=torch.full_like(b1, 900.0), T2=torch.full_like(b1, 80.0), B1=b1)
    shape = (t.samples, voxels)
    base = torch.empty(shape, dtype=torch.complex64)
    unit = base.new_empty((t.samples, 2, voxels))
    args = dict(wrt=("T1", "T2"))
    _epg.simulate(
        t, tissue, base, chain=torch.ones(1).expand(2, voxels), jacobian=unit, **args
    )
    assert (unit.abs().amax((0, 2)) > 0).all()
    if projected:
        t.parts = 3
        z = torch.arange(8).view(4, 2).float()
        basis = torch.complex(z.sin(), z.cos())
        args["basis"] = basis
        base = torch.einsum(
            "sc,psv->cpv", basis.conj(), base.view(3, 4, voxels)
        ).flatten(0, 1)
        unit = torch.einsum(
            "sc,pskv->cpkv", basis.conj(), unit.view(3, 4, 2, voxels)
        ).flatten(0, 1)
    # The caller often uses three disjoint columns of a shared allocation.
    pad = torch.full((len(base) + 2, 4, voxels + 3), -333 + 42j)
    window = pad[1:-1, :3, 1:-2]
    x = torch.arange(4 * voxels).float().view(2, -1)
    chain = (x + 1.0)[:, 1::2]
    amplitude = torch.complex(x[0].cos(), x[0].sin())[1::2]
    expected = pad.clone()
    signal, jac = (0, slice(1, 3)) if first else (2, slice(2))
    expected[1:-1, signal, 1:-2] = base
    expected[1:-1, jac, 1:-2] = unit * amplitude * chain
    _epg.simulate(
        t,
        tissue,
        window[:, signal],
        chain=chain,
        amplitude=amplitude,
        jacobian=window[:, jac],
        **args,
    )
    torch.testing.assert_close(pad, expected, rtol=2e-5, atol=1e-8)


@pytest.mark.parametrize("destination", ["signal", "jac"])
@pytest.mark.parametrize(
    "source", ["tissue", "profile", "basis", "pulse", "sample", "factor"]
)
def test_profile_averaging_rejects_alias_before_zero(
    no_launch, monkeypatch, destination, source
):
    t, tissue, out = _repeat_case()
    monkeypatch.setattr(_epg, "REPEATED", True)
    out.fill_(1 + 2j)
    jac = out.new_full((12, 2, 5), 3 + 4j)
    view = out if destination == "signal" else jac
    flat = view.view(-1)
    basis = None
    if source == "tissue":
        tissue["T1"] = flat.real[-5:]
    elif source == "profile":
        t.profile = torch.view_as_real(flat).flatten()[:64].view_as(t.profile)
    elif source == "basis":
        # A broadcast complex basis with an offset view into the output.
        basis = flat[-12:, None].expand(12, 12)
    elif source == "pulse":
        t.pulse_values = (
            torch.view_as_real(flat).flatten()[:108].view_as(t.pulse_values)
        )
    elif source == "sample":
        t.sample_times = torch.view_as_real(flat).flatten()[:24].view_as(t.sample_times)
    else:
        t.factors = flat[:24].view(torch.complex128)
    expected = out.clone(), jac.clone()
    args = (
        dict(wrt=("T1", "T2"), jacobian=jac, chain=torch.ones(2, 5))
        if destination == "jac"
        else {}
    )
    with pytest.raises(ValueError, match="overlapping EPG"):
        _epg.simulate(t, tissue, out, basis=basis, **args)
    torch.testing.assert_close((out, jac), expected)


@pytest.mark.parametrize(
    "bad",
    [
        "rows",
        "pitch",
        "sample",
        "period",
        "time",
        "order",
        "state",
        "map",
        "cached_output",
    ],
)
def test_repeat_buffers_refused_before_native_entry(native, bad):
    t, tissue, out = _repeat_case()
    assert native.period_of(t)
    basis = None
    if bad == "rows":
        out = out[:-1]
    elif bad == "pitch":
        out = out[:1].expand_as(out)
    elif bad == "sample":
        t.sample_ints[-1, 2] = len(out)
    elif bad == "period":
        t._repeats["period"] = 0, 1, 12, 2
    elif bad == "time":
        t.sample_times = t.sample_times[:-1]
    elif bad == "order":
        t.pulse_ints[-1, 4] = -1
    elif bad == "state":
        t.pulse_ints[-1, 3] = 2
    elif bad == "map":
        tissue["T2"] = tissue["T2"][:-1]
    else:
        basis = torch.eye(12)
        compact, projected = native.outputs(t.on(out.device, basis))
        assert not projected
        compact[2][-1, 2] = len(out)
    with pytest.raises(ValueError, match="EPG"):
        native.simulated(t, tissue, out, basis, (), None, None, None)


@pytest.mark.parametrize("back", ["native", "generated"])
@pytest.mark.parametrize(
    "bad", ["sample", "negative", "shape", "dtype", "tissue", "storage"]
)
def test_reverse_profile_buffers_checked_before_dispatch(native, no_launch, bad, back):
    t, tissue, out = _case()
    t.on(out.device, None)
    if bad == "sample":
        t.sample_ints[0, 2] = 1
    elif bad == "negative":
        t.sample_ints[0, 1] = -1
    elif bad == "shape":
        out = out.expand(2, 5)
    elif bad == "dtype":
        out = out.to(torch.complex128)
    elif bad == "tissue":
        tissue["T1"] = tissue["T1"][:1]
    if back == "generated":
        out = out[:, None]
    if bad == "storage":
        out.untyped_storage().resize_(4)
    with pytest.raises(ValueError, match="EPG"):
        if back == "native":
            _adjoint.adjoint(t, tissue, out)
        else:
            _adjoint._generated(t, tissue, out, "profile")


def test_reverse_profile_change_checked_before_dispatch(native):
    t, tissue, out = _case()
    with pytest.raises(ValueError, match="EPG cotangent"):
        _adjoint.adjoint(t, tissue, out, {"T1": torch.ones(5)}, out[:, :4])


def test_cached_factors_cannot_receive_generated_signal(monkeypatch, no_launch):
    t, tissue, out = _repeat_case()
    t.profile = t.profile[:1]
    tissue = {name: t[:1] for name, t in tissue.items()}
    monkeypatch.setattr(_epg, "REPEATED", True)
    f = t.on(out.device, None)[4]
    signal = torch.view_as_complex(f)
    with pytest.raises(ValueError, match="overlapping EPG"):
        _epg.simulate(t, tissue, signal)


@pytest.mark.parametrize(
    "names", [("T1", "T2", "B1"), ("B1", "B0"), ("inv_efficiency", "T2prime")]
)
@pytest.mark.parametrize("cols", [1, 9])
def test_profile_derivative_columns(monkeypatch, names, cols):
    """Compare projected accumulation with separate rows, across a SIMD tail."""
    monkeypatch.setattr(_epg, "REPEATED", False)
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    t, _, _ = _repeat_case()
    t.profile = t.profile[:1]
    t.pulse_values[1:, 0] = 0.02
    n = 33
    b = torch.linspace(0.5, 0.99, n)
    tissue = dict(T1=900 + b, T2=80 + b, B1=b, B0=b, inv_efficiency=b, T2prime=80 + b)
    g = torch.Generator().manual_seed(173)
    chain = torch.randn(len(names), n, generator=g)
    amplitude = torch.randn(n, dtype=torch.complex64, generator=g)
    basis = torch.randn(t.samples, cols, dtype=torch.complex64, generator=g)

    def run(projection, rows):
        pad = torch.full((len(names) + 1, rows, n + 2), -100 + 21j)
        out = pad[:, :, 1:-1].transpose(0, 1)
        # Signal and Jacobian have separate contiguous row groups.
        _epg.simulate(
            t,
            tissue,
            out[:, 0],
            basis=projection,
            wrt=names,
            chain=chain,
            amplitude=amplitude,
            jacobian=out[:, 1:],
        )
        assert (pad[:, :, [0, -1]] == -100 + 21j).all()
        return out

    raw = run(None, t.samples)
    expected = torch.einsum("sr,skv->rkv", basis.cdouble().conj(), raw.cdouble())
    torch.testing.assert_close(
        run(basis, cols).cdouble(), expected, rtol=3e-5, atol=2e-6
    )


def test_concurrent_profile_calls(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    table, maps, out = _case()
    other, shared, separate = _case()

    def blocked(*args):
        started.set()
        assert release.wait(20)
        raise ValueError("simulated launch failure")

    monkeypatch.setattr(_epg, "_simulate", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_epg.simulate, table, maps, out)
        try:
            assert started.wait(10)
            monkeypatch.setattr(_epg, "_simulate", lambda *a: True)
            assert _epg.simulate(other, maps, separate)
            for args in [
                (table, shared, separate),
                (other, shared, out.view_as(out)),
                (other, dict(shared, B1=out.real[0]), separate),
            ]:
                with pytest.raises(RuntimeError, match="concurrent CPU"):
                    _epg.simulate(*args)
            with pytest.raises(RuntimeError, match="concurrent CPU"):
                _adjoint.adjoint(other, shared, out)
        finally:
            release.set()
        with pytest.raises(ValueError, match="simulated launch failure"):
            future.result()
        assert _epg.simulate(table, maps, out)


META = torch.device("meta")


def _on_meta():
    """The case with everything a card gets on a device without numbers: only shapes,
    types and places can be looked at there."""
    t, tissue, out = _case()
    return t, {k: v.to(META) for k, v in tissue.items()}, out.to(META)


@pytest.fixture()
def reached(monkeypatch):
    """Counts the launches of kernels that take what they are given."""
    calls = []

    class Reached(Exception):
        pass

    def launch(*args, **kwargs):
        calls.append(kwargs)
        raise Reached

    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    for mod in (_epg, _adjoint):
        monkeypatch.setattr(mod, "kernel", lambda *args: object())
        monkeypatch.setattr(mod, "call", launch)

    def run(back, t, tissue, out, **more):
        try:
            if back:
                _adjoint._generated(t, tissue, out[:, None], "profile")
            else:
                _epg.simulate(t, tissue, out, **more)
        except Reached:
            pass
        return len(calls)

    return run


@pytest.mark.parametrize("back", [False, True])
def test_another_device_gets_what_fits(reached, back):
    assert reached(back, *_on_meta()) == 1


def test_another_device_gets_derivatives_and_a_basis(reached):
    t, tissue, out = _on_meta()
    more = dict(
        wrt=("T1", "T2"),
        amplitude=out[0],
        chain=torch.ones(2, 5, device=META),
        jacobian=torch.empty(1, 2, 5, dtype=out.dtype, device=META),
    )
    assert reached(False, t, tissue, out, **more) == 1
    basis = torch.ones(1, 1, dtype=torch.complex64)
    assert reached(False, t, tissue, out, basis=basis, **more) == 2
    for name, wrong in (
        ("chain", torch.ones(2, 4, device=META)),
        ("amplitude", out[0, :4]),
        ("jacobian", torch.empty(1, 1, 5, dtype=out.dtype, device=META)),
        ("chain", torch.ones(2, 5)),  # on a processor
    ):
        with pytest.raises(ValueError, match=f"EPG {name}|EPG Jacobian"):
            reached(False, t, tissue, out, **{**more, name: wrong})
    for wrong in (torch.ones(2, 1) + 0j, torch.ones(1, 2) + 0j, torch.ones(1) + 0j):
        with pytest.raises(ValueError, match="projection basis"):
            reached(False, t, tissue, out, basis=wrong)


@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize(
    "bad", ["knots", "width", "positions", "index", "rows", "map", "device"]
)
def test_another_device_refuses_what_does_not_fit(no_launch, monkeypatch, bad, back):
    monkeypatch.setattr(_epg, "simulated", lambda *args: False)
    t, tissue, out = _on_meta()
    if bad == "knots":
        t.profile = t.profile[:, :, :1]
    if bad == "width":
        t.profile = t.profile[..., :7]
    if bad == "positions":
        t.profile = t.profile[0]
    if bad == "index":  # read in host memory: a card is not waited for
        t.pulse_ints[0, 5] = 2
    if bad == "rows":
        t.pulse_values = t.pulse_values[:, :8]
    if bad == "map":
        tissue["B1"] = tissue["B1"][:4]
    if bad == "device":
        tissue["B1"] = torch.ones(5)
    with pytest.raises(ValueError, match="EPG"):
        if back:
            _adjoint._generated(t, tissue, out[:, None], "profile")
        else:
            _epg.simulate(t, tissue, out)


@pytest.mark.parametrize("bad", ["knots", "index", "map", "cotangent", "tangent"])
def test_handwritten_adjoint_of_another_device_refuses_too(native, bad):
    t, tissue, out = _on_meta()
    direction = None
    if bad == "knots":
        t.profile = t.profile[:, :, :1]
    if bad == "index":
        t.pulse_ints[0, 5] = 2
    if bad == "map":
        tissue["T1"] = tissue["T1"][:4]
    if bad == "cotangent":
        out = torch.cat([out, out])
    if bad == "tangent":
        direction = {"B1": torch.ones(4, device=META)}
    with pytest.raises(ValueError, match="EPG"):
        _adjoint._sweep(t, tissue, out, direction, None)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
@pytest.mark.parametrize("device", ["cpu"] + ["cuda"] * torch.cuda.is_available())
def test_simulation_scratch_is_not_the_default_dtype(dtype, device):
    if _adjoint.adjoint_library(device) is None:
        pytest.skip("needs native adjoint module")
    t, tissue, out = _case()
    tissue["B1"] = torch.linspace(0.1, 0.9, out.shape[1])
    tissue = {k: v.to(device) for k, v in tissue.items()}
    v = torch.full_like(out, 1 + 1j, device=device)
    expected = _adjoint.adjoint(t, tissue, v)
    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        direct = _adjoint.adjoint(t, tissue, v)
        generated = _adjoint._back(t, tissue, v[:, None])
    finally:
        torch.set_default_dtype(saved)
    for result in (direct, generated):
        assert result[0].dtype == torch.float64
        assert all(m.dtype == torch.float32 for m in result[1].values())
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)


def test_plain_epg_refuses_wrong_width_before_launch(monkeypatch):
    t = _epg.Train().pulse(1.0).sample().tables(1)
    tissue = dict(T1=torch.full((5,), 1000.0), T2=torch.full((5,), 100.0))
    out = torch.empty(1, 5, dtype=torch.complex64)

    def reject(*a, **kw):
        pytest.fail("unvalidated operands reached dispatch")

    monkeypatch.setattr(_adjoint, "adjoint_library", reject)
    monkeypatch.setattr(_epg, "kernel", reject)
    with pytest.raises(ValueError, match="signal"):
        _epg.simulate(t, tissue, out.real)
    with pytest.raises(ValueError, match="chain"):
        _epg.simulate(
            t,
            tissue,
            out,
            wrt=("T1",),
            chain=torch.ones(1, 5, dtype=torch.float16),
            jacobian=torch.empty_like(out)[:, None],
        )
    with pytest.raises(ValueError, match="cotangent"):
        _adjoint.adjoint(t, tissue, out.real)


def test_packed_fit_refuses_undersized_or_mistyped_operands(monkeypatch):
    t = _epg.Train().pulse(1.0).sample().tables(1)
    tissue = dict(T1=torch.full((5,), 1000.0), T2=torch.full((5,), 100.0))
    y = torch.zeros(1, 5, dtype=torch.complex64)
    monkeypatch.setattr(
        _epg, "kernel", lambda *a, **kw: pytest.fail("invalid fit dispatched")
    )
    for data, guess in (
        (y.cdouble(), y[0]),
        (y, y[0, :4]),
        (y[:0], y[0]),
        (y, y.real[0]),
    ):
        with pytest.raises(ValueError, match="fit data"):
            _epg.packed_products(t, tissue, data, guess)


def test_unprofiled_derivatives_under_nonstandard_defaults():
    import mrlang as mr

    seq = mr.MRF([20.0, 30.0, 35.0], TR=12.0, TI=40.0)
    T1 = torch.linspace(400.0, 800.0, 17, requires_grad=True)
    T2 = torch.linspace(40.0, 100.0, 17)

    def products():
        y = seq.derivatives("T1", T1=T1, T2=T2)
        return y, torch.autograd.grad(y.abs().square().sum(), T1)[0]

    expected = products()
    saved = torch.get_default_dtype()
    try:
        for dtype in (torch.float16, torch.float64):
            torch.set_default_dtype(dtype)
            torch.testing.assert_close(products(), expected)
    finally:
        torch.set_default_dtype(saved)


@pytest.mark.parametrize("target", ["meta"] + ["cuda"] * torch.cuda.is_available())
@pytest.mark.parametrize("inference", [False, True])
def test_device_copies_follow_checked_host_rows(target, inference):
    # Meta exercises cache identity, invalidation and descriptor checks
    # without reading target bytes or requiring a driver.
    device = torch.device(target)
    with torch.inference_mode(inference):
        t, _, _ = _case()
        before = t.on(device, None)
        profile = t.profile_on(device)
        assert before is t.on(device, None)
        t.pulse_ints[:, 5] = 0
        changed = t.on(device, None)
        assert changed is not before
        if target == "cuda":
            assert torch.equal(changed[0].cpu(), t.pulse_ints)
        assert t.profile_on(device) is not profile
        changed[0][:, 5] = 123
        assert t.on(device, None) is not changed
        profile = t.profile_on(device)
        profile.zero_()
        assert t.profile_on(device) is not profile
        t.sample_ints[:, 2] = 99
        with pytest.raises(ValueError, match="destination"):
            t.on(device, None)


@pytest.mark.parametrize("inference", [False, True])
def test_compact_destinations_require_unchanged_storage(native, inference):
    t, _, _ = _repeat_case()
    basis = torch.eye(12)
    with torch.inference_mode(inference):
        fixed = t.on(torch.device("cpu"), basis)
        compact, projected = native.outputs(fixed)
        assert not projected
        compact[2][-1, 2] = 12
        with pytest.raises(ValueError, match="EPG"):
            native.outputs(fixed)


def test_compact_factors_cannot_back_the_signal(native):
    t, tissue, _ = _repeat_case()
    basis = torch.eye(12)
    fixed = t.on(torch.device("cpu"), basis)
    compact, projected = native.outputs(fixed)
    assert not projected
    signal = torch.view_as_complex(compact[4])
    with pytest.raises(ValueError, match="overlapping EPG"):
        _epg._check_forward(t, tissue, signal, basis, (), None, None, None)
