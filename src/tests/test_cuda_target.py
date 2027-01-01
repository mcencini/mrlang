"""Deployment identity, independent of physical-device performance (#412)."""

import ctypes
import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch
from mrlang import _choices, _cuda_target, _runtime, _wisdom

CARD = torch.device("cuda", 3)


@pytest.fixture
def target(monkeypatch, tmp_path):
    props = SimpleNamespace(
        name="synthetic",
        major=9,
        minor=0,
        uuid="fixture",
        total_memory=2**34,
        multi_processor_count=59,
        warp_size=32,
        max_threads_per_block=512,
    )
    versions = {"driver_api": 12060, "driver_release": "v1"}
    monkeypatch.setattr(_cuda_target, "_loaded_versions", lambda: {"cudart": 12060})
    limits = {"l2_bytes": 17 << 20, "shared_per_sm": 65536}
    _cuda_target.facts.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.setattr(_cuda_target, "_driver", lambda i: (versions, limits.copy()))
    monkeypatch.setattr(_runtime, "identity", lambda kind: "library-a")
    monkeypatch.setattr(_wisdom, "_ON", True)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_wisdom, "path", lambda: tmp_path / "cuda.json")
    yield props, versions, limits
    _cuda_target.facts.cache_clear()


def test_driver_visible_ordinal_and_unknown_attributes(monkeypatch):
    class Driver:
        @staticmethod
        def cuDriverGetVersion(out):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = 13020
            return 0

        @staticmethod
        def cuDeviceGet(out, index):
            assert index == 3
            ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = 14
            return 0

        @staticmethod
        def cuDeviceGetAttribute(out, attribute, device):
            assert device.value == 14
            if attribute in (38, 40):
                ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = (
                    8 << 20 if attribute == 38 else 0
                )
                return 0
            return 1

    monkeypatch.setattr(ctypes, "CDLL", lambda file: Driver())
    versions, limits = _cuda_target._driver(3)
    assert versions["driver_api"] == 13020
    assert limits == {"l2_bytes": 8 << 20, "async_engines": 0}


def test_card_profile_and_winner_qualification(target, monkeypatch):
    props, versions, limits = target
    facts = _cuda_target.facts(3)
    assert facts["architecture"] == "sm_90"
    assert facts["limits"]["blocks_per_sm"] is None
    assert facts["sources"]["l2_bytes"] == "cuDeviceGetAttribute"
    assert facts["sources"]["processors"] == "torch.multi_processor_count"
    json.dumps(facts)
    card = _choices.Machine(1e11, 2e11, 123, 4e11, 3e11, 1e11, 2e-6)

    def case():
        return _choices._case("passes", (2, 4), ("A", "B"), CARD)

    machine, cold = case()
    profile = dataclasses.asdict(card)
    _wisdom.put("machines", machine, profile)
    _, warm = case()
    assert warm != cold
    _wisdom.put("winners", warm, {"pick": "A"})
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert case() == (machine, warm)
    assert _wisdom.get("winners", warm)["pick"] == "A"
    loaded = _choices.raw(CARD)
    assert loaded.holds == 17 << 20 and loaded.processors == 59
    assert loaded.memory == card.memory
    _wisdom.put("machines", machine, dict(profile, cache=1e12))
    assert case()[1] != warm
    _wisdom.put("machines", machine, profile)
    assert case()[1] == warm
    for change in (
        lambda: setattr(props, "minor", 1),
        lambda: setattr(props, "uuid", "other"),
        lambda: limits.update(l2_bytes=16 << 20),
        lambda: versions.update(driver_release="v2"),
        lambda: versions.update(driver_api=13000),
        lambda: monkeypatch.setattr(
            _cuda_target, "_loaded_versions", lambda: {"cudart": 12080}
        ),
        lambda: monkeypatch.setattr(torch.version, "cuda", "13.2"),
        lambda: monkeypatch.setattr(_runtime, "identity", lambda _: "library-b"),
        lambda: monkeypatch.setenv("MRLANG_LINES_FAST", "0"),
        lambda: monkeypatch.setenv("CUDA_FORCE_PTX_JIT", "1"),
    ):
        before = case()
        change()
        _cuda_target.facts.cache_clear()
        after = case()
        assert after[0] != before[0] and after[1] != before[1]
        assert _wisdom.get("machines", after[0]) is None
        assert _wisdom.get("winners", after[1]) is None


def test_unknown_cache_gets_no_capacity_credit(target, monkeypatch):
    _, _, limits = target
    limits.clear()
    monkeypatch.setattr(_wisdom, "_ON", False)
    profile = _choices.raw(CARD)
    assert profile.holds < 8 and profile.processors == 59
    assert _cuda_target.facts(3)["limits"]["l2_bytes"] is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="physical CUDA required",
)
def test_device_limits():
    device = torch.cuda.current_device()
    facts = _cuda_target.facts(device)
    props = torch.cuda.get_device_properties(device)
    limits = facts["limits"]
    assert limits["processors"] == props.multi_processor_count
    assert (
        limits["threads_per_block"]
        == getattr(props, "max_threads_per_block", limits["threads_per_block"])
        > 0
    )
    assert limits["warp"] == getattr(props, "warp_size", limits["warp"]) > 0
    assert limits["registers_per_block"] > 0
    assert limits["shared_optin"] >= limits["shared_per_block"] > 0
    assert limits["l2_bytes"] > 0 and facts["driver_api"] > 0
    major, minor = torch.cuda.get_device_capability(device)
    assert facts["architecture"] == f"sm_{major}{minor}"


def test_driver_uuid_for_visible_instance(monkeypatch):
    class Driver:
        @staticmethod
        def cuDriverGetVersion(out):
            return 1

        @staticmethod
        def cuDeviceGet(device, index):
            assert index == 3
            ctypes.cast(device, ctypes.POINTER(ctypes.c_int))[0] = 5
            return 0

        @staticmethod
        def cuDeviceGetUuid_v2(out, device):
            assert device.value == 5
            ctypes.memmove(out, bytes(range(16)), 16)
            return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda _: Driver())
    versions, _ = _cuda_target._driver(3)
    assert versions["driver_uuid"] == "00010203-0405-0607-0809-0a0b0c0d0e0f"


def test_unidentified_gpu_has_only_local_wisdom(target, monkeypatch):
    props, versions, _ = target
    props.uuid = None
    first = _cuda_target.identity(3)
    assert first == _cuda_target.identity(3) != _cuda_target.identity(2)
    monkeypatch.setattr(_cuda_target.os, "getpid", lambda: 0)
    assert first != _cuda_target.identity(3)
    versions["driver_uuid"] = "visible-uuid"
    _cuda_target.facts.cache_clear()
    assert _cuda_target.facts(3)["uuid"] == "visible-uuid"
    assert _cuda_target.identity(3) == _cuda_target.identity(2)


def test_precision_changes_invalidate_trial_only(target, monkeypatch):
    matmul = SimpleNamespace(fp32_precision="ieee", allow_fp16_accumulation=False)
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)

    def case():
        return _choices._case("passes", (17,), ("a", "b"), CARD)

    original, key = case()
    _wisdom.put("winners", key, {"pick": "a"})
    for change in (
        lambda: setattr(matmul, "fp32_precision", "tf32"),
        lambda: setattr(matmul, "allow_fp16_accumulation", True),
        lambda: monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8"),
        lambda: monkeypatch.setattr(
            torch, "are_deterministic_algorithms_enabled", lambda: True
        ),
    ):
        change()
        name, new = case()
        assert name == original and new != key
        assert _wisdom.get("winners", new) is None
        key = new


def test_tight_budget_does_not_poison_calibration(target, monkeypatch):
    seen = []
    name = _choices.name(CARD)
    profile = _choices.Machine(
        1e11, 2e11, 17 << 20, 4e11, 3e11, 1e11, 2e-6, processors=59
    )

    def measure(device):
        seen.append(device)
        if len(seen) == 1:
            raise torch.cuda.OutOfMemoryError("synthetic scratch")
        return profile

    monkeypatch.setattr(_choices, "measured", measure)
    monkeypatch.setattr(_choices._stream, "spare", lambda _: 1 << 30)
    with _choices.within(240 << 20):
        fallback = _choices.raw(CARD)
        assert not seen and _wisdom.get("machines", name) is None
        assert fallback.holds == 17 << 20 and fallback.processors == 59
        with pytest.raises(MemoryError, match="CUDA calibration"):
            _choices.calibrate(CARD)
    assert _choices.raw(CARD) == fallback
    assert _wisdom.get("machines", name) is None
    assert _choices.raw(CARD) == _choices.raw(CARD) == profile
    assert seen == [CARD, CARD]
    assert _wisdom.get("machines", name)["memory"] == profile.memory


def test_explicit_calibration_overrides_shipped_estimate(target, monkeypatch):
    props, _, limits = target
    props.name = "NVIDIA A40"
    limits.clear()
    local = _choices.Machine(1e11, 2e11, 1, 4e11, 3e11, 1e11, 2e-6, processors=59)
    monkeypatch.setattr(_choices, "measured", lambda _: local)
    monkeypatch.setattr(_choices._stream, "spare", lambda _: 1 << 30)
    initial = _choices.raw(CARD)
    assert initial.holds == 1 and initial != local
    before = _choices._case("passes", (16,), ("a", "b"), CARD)
    _choices.calibrate(CARD)
    assert _choices.raw(CARD) == local
    assert _choices._case("passes", (16,), ("a", "b"), CARD) != before
    monkeypatch.setattr(_wisdom, "_ON", False)
    with pytest.raises(ValueError, match="wisdom"):
        _choices.calibrate(CARD)


def test_calibration_sizes_are_independent_of_torch_defaults(target, monkeypatch):
    ones, requests = torch.ones, []

    def allocate(*args, **kwargs):
        requests.append(kwargs)
        return ones(*args, dtype=kwargs["dtype"], device="meta")

    monkeypatch.setattr(torch, "ones", allocate)
    monkeypatch.setattr(torch, "empty_like", lambda x, **kw: x)
    monkeypatch.setattr(_choices, "_best", lambda *a, **k: 0.25)
    monkeypatch.setattr(_choices, "_give_back", lambda _: None)
    m = _choices.measured(CARD)
    assert m.crossing == (1 << 24) * 4 / 0.25
    assert all(r["dtype"] in (torch.float32, torch.complex64) for r in requests)
    assert [r for r in requests if r.get("pin_memory")] == [
        dict(device="cpu", dtype=torch.float32, pin_memory=True)
    ]


def test_capacity_is_not_scaled_or_cached_with_rates(target, monkeypatch):
    from mrlang import _counts, _stencil_walk
    from test_choices import cartesian
    from test_stencil_walk import laplacian

    props, _, limits = target
    props.name = "NVIDIA A40"
    monkeypatch.setattr(_wisdom, "_ON", False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    volume = cartesian(8, 160, 192, 160)
    slices = cartesian(8, 12, 256, 256, over=2)
    steps = [(laplacian(64), False)] * 2

    def costs(sm, block, optin):
        limits.update(
            shared_per_sm=sm << 10,
            shared_per_block=block << 10,
            shared_optin=optin << 10,
            blocks_per_sm=16,
            reserved_per_block=1024,
        )
        _cuda_target.facts.cache_clear()
        m = _choices.machine(CARD)
        assert _choices._numbers(m)[12:] == (
            sm << 10,
            optin << 10,
            16,
            1024,
            block << 10,
        )
        return (
            _choices.predicted(volume, "lines", CARD),
            _choices.predicted(slices, "lines", CARD, queued=True),
            _stencil_walk.best(steps, CARD),
            _counts.counted(slices).cached(_choices._numbers(m)),
        )

    large = costs(164, 48, 163)
    small = costs(64, 48, 63)
    tiny = costs(64, 1, 1)
    assert large[0] != tiny[0]
    assert large[1] != small[1]
    assert large[2] is not None and tiny[2] is None
    assert large[3] and not small[3]
    assert costs(164, 48, 163) == large
