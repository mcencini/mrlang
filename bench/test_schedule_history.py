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


def test_named_replay_and_reference_coverage(rows):
    for case, row in rows.items():
        trace = row["cpu"]
        ref = row["structural"]
        errors = row["route_errors"]
        assert {
            c["name"] for c in trace["candidates"] if c["state"] == "eligible"
        } == set(errors)
        assert trace["selected"] in errors and max(errors.values()) < 1e-5
        assert ref["listed_with_tables"] == ref["restored_with_tables"] == 1
        assert ref["uncompiled_with_tables"] == 0
        matches = row["reference_routes"]
        assert matches
        if case == "partial":
            # The CPU report groups missing kernels under not_representable.
            # The native limit experiment distinguishes this case explicitly.
            assert ref["uncompiled_without_tables"] == 1
            assert ref["listed_without_tables"] == ref["restored_without_tables"] == 0
            assert not set(matches).intersection(errors)
            assert all(c["reason"] for c in trace["candidates"] if c["name"] in matches)
        else:
            assert ref["uncompiled_without_tables"] == 0
            assert ref["listed_without_tables"] == ref["restored_without_tables"] == 1
            assert set(matches).intersection(errors)


def test_reference_does_not_cross_factorizations():
    from bench.schedule_history import reference_routes

    trace = dict(
        candidates=[
            dict(name=n)
            for n in (
                "short: plan / strips",
                "given: plan / strips",
                "short: plan2 / coils",
                "short: plan",
                "short: plan / parts",
            )
        ]
    )
    assert reference_routes(trace, "plan", "short: ") == [
        "short: plan / strips",
        "short: plan",
        "short: plan / parts",
    ]


def test_replay_rejects_changed_metadata_and_errors(monkeypatch):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("mrlang")
    from mrlang import _composed

    from bench.schedule_history import _execute

    x = torch.ones(3)
    plan = SimpleNamespace(work=2, launches=1, moved=24, _apply_native=lambda v: -v)
    monkeypatch.setattr(_composed, "_way_of", lambda *_: plan)
    entry = dict(
        name="route", state="eligible", moved_bytes=24, work_bytes=16, launches=1
    )
    trace = dict(selected="route", candidates=[entry])
    for key in ("moved_bytes", "work_bytes", "launches"):
        with pytest.raises(RuntimeError, match=key):
            _execute(None, dict(trace, candidates=[entry | {key: 0}]), x, x)
    with pytest.raises(RuntimeError, match="relative error"):
        _execute(None, trace, x, x)
    with pytest.raises(RuntimeError, match="missing selected"):
        _execute(None, dict(trace, selected="absent"), x, -x)
