"""Structural and paid-trial choices must use only eligible, matched plans."""

import json

import pytest

from bench.schedule_cpu_distribution import (
    DATA,
    MORE,
    OWNERS,
    PREFIX,
    cases,
    pair,
    report,
    score,
    select,
)


def example():
    return dict(
        decision="formula",
        selected="graph / coils",
        candidates=[
            dict(
                name="graph / " + k,
                state="eligible",
                work_bytes=w,
                launches=12,
                moved_bytes=8000,
            )
            for k, w in zip(OWNERS, [2048, 512], strict=True)
        ],
    )


def test_different_graph_does_not_change_fallback():
    trace = example()
    trace["candidates"].insert(0, dict(trace["candidates"][1], name="other / passes"))
    assert pair(trace)["passes"]["name"] == "graph / passes"
    assert pair(dict(trace, decision="wisdom")) is None
    assert pair(dict(trace, selected="graph / passes")) is None
    trace["candidates"].append(trace["candidates"][2])
    with pytest.raises(ValueError, match="ambiguous"):
        pair(trace)


@pytest.mark.parametrize(
    "changes",
    [
        dict(name="other / passes"),
        dict(state="refused"),
        dict(launches=16),
        dict(moved_bytes=7900),
        dict(work_bytes=2049),
        dict(work_bytes=None),
        dict(work_bytes=-1),
        dict(work_bytes=True),
    ],
)
def test_unmatched_arm(changes):
    trace = example()
    trace["candidates"][1].update(changes)
    assert pair(trace) is None


def row():
    return dict(
        plans=pair(example()),
        coils=4,
        discovery_ms=3,
        solves_ms=dict(
            coils=[20.0, 10.0, 10.0, 10.0] + [9.0] * MORE,
            passes=[7.0, 7.0, 7.0, 7.0] + [8.0] * MORE,
        ),
        errors=dict.fromkeys(OWNERS, 0.0),
    )


def test_switch_cost_and_paired_veto():
    r = row()
    p, c = score(r)
    assert p["depth"] == p["paired"] == "passes"
    assert c["paired"] == 3 + 50 + 28 + 8 * MORE
    assert c["depth"] == 3 + 28 + 8 * MORE
    assert c["coils"] == 3 + 50 + 9 * MORE
    # The evaluation can change losses only.
    r["solves_ms"]["passes"][-1] = 1e6
    assert score(r)[0] == p
    for plan in r["plans"].values():
        plan["launches"] = 20
    assert score(r)[0]["depth"] == "coils"
    r["solves_ms"]["passes"][2] = 10.0
    p, c = score(r)
    assert p["paired"] == "coils"
    assert c["paired"] == c["coils"] + 31


def test_bind_and_reuse_affect_admission():
    r = row()
    prefix = {k: v[:PREFIX] for k, v in r["solves_ms"].items()}
    assert select(r["plans"], 4, prefix, 9)["paired"] == "coils"
    assert select(r["plans"], 4, prefix, 10)["paired"] == "passes"
    prefix["passes"][0] = 100.0
    assert select(r["plans"], 4, prefix, 10)["paired"] == "coils"
    with pytest.raises(ValueError):
        select(r["plans"], 4, r["solves_ms"], 10)


def test_bad_observations():
    r = row()
    with pytest.raises(ValueError):
        score(dict(r, errors=dict(coils=0, passes=float("nan"))))
    with pytest.raises(ValueError):
        score(dict(r, discovery_ms=0))
    r["solves_ms"]["passes"].pop()
    with pytest.raises(ValueError):
        score(r)


def test_replay():
    rows = [
        json.loads(line)
        for line in (DATA / "cpu-distribution.jsonl").read_text().splitlines()
    ]
    result = report(rows)
    assert len(result) == 7
    assert cases(1) == cases(0)[::-1]
    for key, stats in result.items():
        n = 192 if key == "all" else 32
        assert stats["coils"]["observations"] == stats["passes"]["shared"] == n
        assert stats["depth"]["shared"] == (
            n // 2 if key == "all" else n if key.endswith("2D") else 0
        )
        assert stats["coils"]["median_ratio"] == 1
    for invalid in [
        rows[:-1],
        [rows[1], *rows[1:]],
        [dict(rows[0], runtime="other"), *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            report(invalid)


def test_recheck():
    rows = [
        json.loads(line)
        for line in (DATA / "cpu-distribution-recheck.jsonl").read_text().splitlines()
    ]
    assert len(report(rows, recheck=True)) == 3
    assert {r["threads"] for r in rows} == {4}
    assert not {s for s, _, _ in cases(0)} & {s for s, _, _ in cases(0, True)}
    with pytest.raises(ValueError):
        report(rows)
    with pytest.raises(ValueError):
        report([dict(rows[0], seed=9400), *rows[1:]], recheck=True)
