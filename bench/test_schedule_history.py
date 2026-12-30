"""Structural controls for #412 S1. Requires the CPU lines library."""

import shutil

import pytest

from bench.schedule_history import build, replay


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mrlang")
    from mrlang import _composed, _wisdom

    if not shutil.which("c++") or _composed._library(torch.device("cpu")) is None:
        pytest.skip("needs c++ and the CPU lines library")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_wisdom, "_ON", False)
        probe = build(tmp_path_factory.mktemp("history"))
        return {r["case"]: r for r in replay(probe)}


def test_public_normals(rows):
    assert len(rows) == 5
    for row in rows.values():
        trace = row["cpu"]
        assert trace["selected"] in {
            c["name"] for c in trace["candidates"] if c["state"] == "eligible"
        }
        assert row["relative_error"] < 1e-5


def test_repeated_weight(rows):
    volume = rows["volume"]
    same, distinct = volume["structural"], volume["distinct"]
    assert (same["squares"], same["real_weights"]) == (8, 0)
    assert (distinct["squares"], distinct["real_weights"]) == (0, 16)


def test_partial_fourier(rows):
    partial = rows["partial"]
    before, after = partial["before_fold"], partial["structural"]
    assert before["table_loads"] == 0
    assert after["rounds"] == after["table_loads"] == after["passes"] == 8
    assert after["largest_group"] == 8
    assert after["moved_bytes"] < before["moved_bytes"]


def test_whole_planes(rows):
    assert rows["volume"]["structural"]["plane_groups"] == 0
    for axis in range(3):
        plan = rows[f"readout{axis}"]["structural"]
        assert plan["plane_groups"] == 1
        assert plan["passes"] == 3 * plan["parts"]
