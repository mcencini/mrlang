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
