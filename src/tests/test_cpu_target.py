"""The CPU model and measured trial must agree on their deployment."""

import json

import torch
from mrlang import _choices, _cpu_target, _host, _runtime, _wisdom

CPU = torch.device("cpu")


def test_cpu_context_and_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(_wisdom, "_ON", True)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_wisdom, "path", lambda: tmp_path / "local.json")
    monkeypatch.setattr(_cpu_target, "affinity", lambda: (2, 4))
    monkeypatch.setattr(_cpu_target, "fft", lambda: "built-in")
    monkeypatch.setattr(_runtime, "identity", lambda kind: "binary-1")
    monkeypatch.setattr(_runtime, "cpu_level", lambda: "x86-64-v4")
    assert _cpu_target.wide()

    def case(names=("A", "B")):
        return _choices._case("normal", (4, 3), names, CPU)

    name, unfitted = case()
    profile = _host.shipped(torch.get_num_threads(), "built-in")._asdict()
    _wisdom.put("machines", name + "|built-in", profile)
    _, fitted = case()
    assert fitted != unfitted
    _wisdom.put("winners", fitted, {"pick": "A"})
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert case() == (name, fitted)
    assert _wisdom.get("winners", case()[1])["pick"] == "A"
    assert case(("A", "C"))[1] != fitted
    assert _cpu_target.calibration(profile) == _cpu_target.calibration(
        json.loads(json.dumps(profile))
    )
    _wisdom.put(
        "machines", name + "|built-in", dict(profile, region=profile["region"] + 1)
    )
    assert case()[1] != fitted
    _wisdom.put("machines", name + "|built-in", profile)
    for module, field, func in [
        (_runtime, "identity", lambda kind: "binary-2"),
        (_cpu_target, "_build", lambda: "different torch, compiler or runtime"),
        (_cpu_target, "affinity", lambda: (2,)),
        (_cpu_target, "fft", lambda: "other"),
        (_runtime, "cpu_level", lambda: "x86-64"),
        (torch, "get_num_threads", lambda: 13),
    ]:
        with monkeypatch.context() as change:
            change.setattr(module, field, func)
            changed, key = case()
            assert changed != name and key != fitted
            assert _wisdom.get("winners", key) is None
            if field == "cpu_level":
                assert not _cpu_target.wide()
    monkeypatch.setenv("OMP_WAIT_POLICY", "other")
    assert case()[0] != name


def test_unknown_topology():
    assert _cpu_target.topology(None) is None
    assert _cpu_target.topology(()) is None
