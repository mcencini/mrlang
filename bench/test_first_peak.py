import pytest
import torch
from mrlang import _choices, _wisdom

from bench.first_peak import check


@pytest.mark.parametrize("case", ["shifted", "readout"])
def test_peak(case, monkeypatch, tmp_path):
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "wisdom.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "near", list)
    try:
        stats = check(case, torch.device("cpu"), 16, 3, 2)
        assert max(stats["cold_relative"], stats["relative"]) < 1e-4
        assert len(stats["warm_ns"]) == 2
        assert all(stats["trials_borrowed"])
        if case == "shifted":
            assert stats["trials_borrowed"]
    finally:
        _wisdom.use(False)
