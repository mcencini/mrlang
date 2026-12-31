"""Finalist timing replay must keep inputs, budgets and builds distinct."""

import json
from types import SimpleNamespace

import pytest

from bench.schedule_cpu_call_scope import DATA, check_library, source
from bench.schedule_cpu_timer import decisions, replay, report


def archive(name="cpu-timer.jsonl"):
    return [json.loads(line) for line in (DATA / name).read_text().splitlines()]


def test_library_match():
    lib = SimpleNamespace(_handle=1)
    check_library(lib, lib)
    with pytest.raises(ValueError, match="same CPU lines"):
        check_library(lib, SimpleNamespace(_handle=2))


def test_equal_cost_choices():
    group = {
        "turns": {"a": [[2, 1, 5], [2, 9, 20], [2, 9, 20]], "b": [[4, 2, 10]] * 3},
        "elapsed_us": 80,
    }
    assert decisions(group, ["a", "b"]) == {"minimum": "a", "median": "b"}


@pytest.mark.parametrize("name", ["cpu-timer.jsonl", "cpu-timer-busy.jsonl"])
def test_archive(name):
    rows = archive(name)
    a, b, cross = report(rows)
    assert a["library"] != b["library"]
    assert len(cross["different_winners"]) == 2
    with pytest.raises(ValueError):
        list(report(rows[:-1]))
    with pytest.raises(ValueError):
        list(report([r for r in rows if r["library"] == a["library"]]))


def test_separate_evaluation():
    row = archive()[0]
    base = source()[0]
    selected, costs = replay(row, base, 0)
    for timings in row["evaluation_us"].values():
        for name, group in timings.items():
            timings[name] = [3.0] * len(group)
    after, changed = replay(row, base, 0)
    assert after == selected and changed != costs


@pytest.mark.parametrize(
    "bad", ["count", "turn", "nonfinite", "duration", "clock", "error", "budget"]
)
def test_invalid_measurement(bad):
    row = archive()[0]
    base = source()[0]
    name = base["observed_finalists"][0]
    timer = row["trials"]["5"]
    turns = timer["turns"][name]
    if bad == "count":
        turns[0][0] = True
    elif bad == "turn":
        turns.pop()
    elif bad == "nonfinite":
        turns[1][1] = float("nan")
    elif bad == "duration":
        turns[0][2] = turns[0][1] / 2
    elif bad == "clock":
        timer["elapsed_us"] = 1
    elif bad == "error":
        row["errors"][name] = 0.1
    else:
        del row["trials"]["1"]
    with pytest.raises(ValueError):
        replay(row, base, 0)
