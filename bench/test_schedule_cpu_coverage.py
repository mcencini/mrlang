"""Replay the CPU development fixture without executing kernels."""

import json
from pathlib import Path
from statistics import median

import pytest

from bench.schedule_cpu_coverage import GRIDS, bounded
from bench.schedule_trace import decision

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/design/data/cpu-coverage.jsonl"


def test_replay():
    rows = [json.loads(line) for line in ARCHIVE.read_text().splitlines()]
    assert len({(r["library"], r["runtime"], r["fft"]) for r in rows}) == 1
    assert [(r["threads"], tuple(r["shape"]), r["seed"]) for r in rows] == [
        (t, shape, 9130 + i)
        for _ in range(2)
        for t in (1, 4)
        for i, shape in enumerate(GRIDS)
    ]
    for row in rows:
        native = row["native"]
        evaluation = native["evaluation_ms"]
        assert {len(v) for v in evaluation.values()} == {11}
        assert {len(v) for v in row["trial_ms"].values()} == {3}
        assert row["reported"] == len(native["candidates"])
        assert row["errors"].keys() == evaluation.keys() == set(row["executable"])
        assert max(row["errors"].values()) < 2e-5
        checked = decision(native, evaluation)
        assert not checked["missing"]
        for key in ("median_ms", "time_gap", "ranking_loss", "trial_coverage_loss"):
            assert checked[key] == native[key]
        assert checked["selection_loss"] == native["combined_selection_loss"]
        finalists = row["observed_finalists"]
        assert native["selected"] in finalists
        assert set(finalists) <= native["trial_ms"].keys()
        times = {n: median(samples) for n, samples in evaluation.items()}
        best_final = min(times[n] for n in finalists)
        best_trial = min(times[n] for n in native["trial_ms"])
        assert row["screening_loss"] == best_final / best_trial - 1
        assert row["final_choice_loss"] == times[native["selected"]] / best_final - 1
        costs = {
            c["name"]: c["work_bytes"]
            for c in native["candidates"]
            if c["state"] == "eligible"
        }
        default = row["executable"][0]
        caps = sorted({costs[default], max(costs.values())})
        assert [
            bounded(
                native["candidates"],
                default,
                row["trial_ms"],
                evaluation,
                shortlist=native["shortlist"],
                width=row["width"],
                cap=cap,
            )
            for cap in caps
        ] == row["budgets"]


def test_ties_and_disjoint_rounds():
    rows = [
        dict(name=n, state="eligible", work_bytes=1, predicted_s=1)
        for n in ("A", "B", "C")
    ]
    trial = dict(A=[2], B=[1], C=[1])
    evaluation = dict(A=[1], B=[2], C=[3])
    opts = dict(width=2, cap=1, shortlist=["A", "C", "B"])
    result = bounded(rows, "A", trial, evaluation, **opts)["policies"]["rank"]
    assert result["retained"] == ["A", "C"]
    assert result["selected"] == "C"
    assert result["ranking_loss"] == 0 and result["selection_loss"] == 2
    for bad in [
        dict(A=[2], B=[1]),
        dict(trial, C=[1, 2]),
        dict(trial, A=[float("nan")]),
    ]:
        with pytest.raises(ValueError):
            bounded(rows, "A", bad, evaluation, **opts)
    for changes in (dict(cap=0), dict(shortlist=["A", "A"]), dict(shortlist=["X"])):
        with pytest.raises(ValueError):
            bounded(rows, "A", trial, evaluation, **(opts | changes))
    rows[0]["work_bytes"] = None
    with pytest.raises(ValueError, match="unknown"):
        bounded(rows, "A", trial, evaluation, **opts)


def test_screening_is_included_in_combined_loss():
    from bench.schedule_cpu_coverage import losses

    row = dict(
        case="cpu",
        level="plan",
        parent="passes",
        candidates=[dict(name=n, state="eligible") for n in "ABC"],
        selected="C",
        decision="trial",
        shortlist=["A", "B", "C"],
        preliminary_ms=dict(A=4, B=2, C=1),
        trial_ms=dict(A=4, B=2, C=1),
        finalists=["C", "B"],
    )
    evaluation = dict(A=[1], B=[2], C=[3])
    actual = losses(row, evaluation)
    assert actual["screening_loss"] == 1
    assert actual["selection_loss"] == 0.5
    assert actual["combined_selection_loss"] == 2
    memory = losses(dict(row, decision="memory"), evaluation)
    assert memory["selection_loss"] is memory["combined_selection_loss"] is None
