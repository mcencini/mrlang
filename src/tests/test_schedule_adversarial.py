"""Focused Linux run of the #412 probes on the production base of #606."""

import importlib
from pathlib import Path

import pytest
import torch
from mrlang import _composed


@pytest.fixture(scope="module")
def guarded(tmp_path_factory):
    import card_on_host

    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    lib = card_on_host.lines(tmp_path_factory.mktemp("guarded"), unit, guarded=True)
    return _composed._entries(lib)


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "bench"))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("emulate", [False, True])
@pytest.mark.parametrize("name", ["operators", "shots", "maps", "basis"])
def test_schedules(name, emulate, bench, request, monkeypatch, capsys):
    probe = importlib.import_module("check_schedule_" + name)
    if emulate:
        entries = request.getfixturevalue("guarded")
        monkeypatch.setattr(_composed, "_library", lambda device: entries)
    with capsys.disabled():
        print(f"\n{name} {emulate=}", flush=True)
        if name == "maps":
            result = probe.run()
        elif name == "basis":
            result = probe.check()
        else:
            result = probe.check(emulate)
        assert result == 0


def test_reused_bank(bench, capsys):
    with capsys.disabled():
        importlib.import_module("check_schedule_maps").public_bank()


def test_reused_motion(bench, capsys):
    with capsys.disabled():
        importlib.import_module("check_schedule_shots").public_motion()
