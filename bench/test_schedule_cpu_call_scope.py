"""Replay checks for the matched CPU trial comparison."""

import json

import pytest

from bench.schedule_cpu_call_scope import ARMS, DATA, replay, report, source


def archive():
    return [
        json.loads(line)
        for line in (DATA / "cpu-call-scope.jsonl").read_text().splitlines()
    ]


def test_replay():
    rows = archive()
    summaries = list(report(rows))
    assert len(summaries) == 3
    assert summaries[0]["scope_changes"] == 9
    assert summaries[1]["group_changes"] == 4
    with pytest.raises(ValueError, match="complete pairs"):
        list(report(rows[:-1]))


def test_disjoint_selection():
    row = archive()[0]
    base = source()[0]
    a, b, *_ = base["observed_finalists"]
    for group in row["trial_us"].values():
        for name, values in group.items():
            group[name] = [1 if name == a else 2] * len(values)
    for group in row["evaluation_us"].values():
        for name, values in group.items():
            group[name] = [1 if name == b else 2] * len(values)
    picks, losses = replay(row, base, 0)
    assert all(picks[arm] == a and losses[arm] == (1, 1) for arm in ARMS)


@pytest.mark.parametrize("bad", ["order", "finalist", "budget", "time", "error"])
def test_invalid_capture(bad):
    row = archive()[0]
    base = source()[0]
    name = base["observed_finalists"][0]
    if bad == "order":
        row["order"].reverse()
    elif bad == "finalist":
        del row["trial_us"][ARMS[1]][name]
    elif bad == "budget":
        row["trial_us"][ARMS[0]][name].pop()
    elif bad == "time":
        row["evaluation_us"]["5"][name][0] = float("nan")
    else:
        row["errors"][name] = 1
    with pytest.raises(ValueError):
        replay(row, base, 0)
