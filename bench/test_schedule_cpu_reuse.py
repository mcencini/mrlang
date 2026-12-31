"""Only the four completed solves may influence admission to a CPU trial."""

import json

import pytest

from bench.schedule_cpu_reuse import ARMS, DATA, OBSERVED, admit, replay, report, source


def case():
    base = source()[0]
    return (
        dict(
            seed=base["seed"],
            repeat=0,
            prefix_ms=[1000.0, 10.0, 9.0, 11.0],
            solves_ms={
                "rule": [10.0] * OBSERVED,
                "1": [50.0] + [8.0] * (OBSERVED - 1),
                "5": [90.0] + [7.0] * (OBSERVED - 1),
            },
            choices={k: base["executable"][i] for i, k in enumerate(ARMS)},
            errors=dict.fromkeys(ARMS, 1e-7),
            groups={"1": 12, "5": 12},
        ),
        base,
    )


def test_cost_and_projection():
    row, base = case()
    actions, costs = replay(row, base, 0, 104)
    assert actions["gate_1"] == "1" and actions["gate_5"] == "rule"
    assert costs == {"rule": 2030, "1": 1872, "5": 1813}
    _, projected = replay(row, base, 0, 1004)
    assert projected["1"] == costs["1"] + 900 * 8


def test_no_lookahead():
    row, base = case()
    actions, _ = replay(row, base, 0, 104)
    row["solves_ms"]["1"] = [1e6] * OBSERVED
    row["solves_ms"]["5"] = [1e-6] * OBSERVED
    row["choices"]["1"] = base["executable"][0]
    row["prefix_ms"][0] = 1e7
    assert replay(row, base, 0, 104)[0] == actions
    for target in (1, 5):
        assert not admit(row["prefix_ms"], 14, target)
        assert admit(row["prefix_ms"], 1004, target)


@pytest.mark.parametrize(
    "solves,budget", [(3, 1), (True, 1), (10, True), (100.5, 1), (10, 2)]
)
def test_bad_workload(solves, budget):
    with pytest.raises(ValueError):
        admit([1.0] * 4, solves, budget)


@pytest.mark.parametrize(
    "bad", ["prefix", "incomplete", "time", "plan", "trial", "error"]
)
def test_malformed_row(bad):
    row, base = case()
    if bad == "prefix":
        row["prefix_ms"].pop()
    elif bad == "incomplete":
        row["solves_ms"]["5"].pop()
    elif bad == "time":
        row["solves_ms"]["1"][0] = float("nan")
    elif bad == "plan":
        row["choices"]["rule"] = base["executable"][1]
    elif bad == "trial":
        row["groups"]["1"] = 11
    else:
        row["errors"]["5"] = 1
    with pytest.raises(ValueError):
        replay(row, base, 0, 104)


@pytest.mark.parametrize(
    "name",
    ["cpu-reuse.jsonl", "cpu-reuse-concurrent.jsonl", "cpu-reuse-reversed.jsonl"],
)
def test_archive(name):
    rows = [json.loads(line) for line in (DATA / name).read_text().splitlines()]
    stats = list(report(rows))
    assert len(stats) == 6 and sum(item["projected"] for item in stats) == 2
    for item in stats:
        if item["remaining"] == 10:
            s = item["stats"]
            assert s["gate_1"]["trials"] == s["gate_5"]["trials"] == 0
            assert s["gate_1"]["total_ms"] == s["rule"]["total_ms"]
    with pytest.raises(ValueError):
        list(report(rows[:-1]))
