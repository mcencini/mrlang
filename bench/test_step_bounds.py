"""Both step estimators and their conservative fallback on a CPU."""

import pytest
import torch
from mrlang import _native, _pridu, _solvers

from bench import step_bounds


@pytest.mark.parametrize("method", ["fista", "pridu"])
@pytest.mark.parametrize("loose", [False, True])
def test_step_choice(method, loose, monkeypatch):
    if _native.library(torch.empty(1, dtype=torch.complex64)) is None:
        pytest.skip("needs CPU solvers")
    monkeypatch.setenv("MRLANG_PLACES", "1")
    original = (_solvers.above, _pridu.above)
    report = step_bounds.measure(method, (8, 16, 24), "cpu", loose, pairs=2)
    assert (_solvers.above, _pridu.above) == original
    assert report["max_relative_error"] < 0.02
    assert report["bound"]["upper"] == pytest.approx(9 if loose else 1, abs=1e-5)
    assert report["control"]["searches"][0]["products"] == 12
    active = report["bound"]["searches"]
    if loose:
        assert active[0]["products"] == 12
    elif method == "pridu":
        assert not active
    else:
        assert 2 <= active[0]["products"] <= 4
    for phase in ("first", "reuse"):
        assert report[phase + "_ms"]["control"] > 0
        assert report[phase + "_ms"]["bound"] > 0
    report["bound"] = report["control"]
    with pytest.raises(RuntimeError, match="disable"):
        step_bounds.check_paths(report)
