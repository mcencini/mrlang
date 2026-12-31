"""Audit the cost of a CPU trial separately from its blind evaluation."""

import hashlib
import json
import shutil
from copy import deepcopy

import pytest

from bench.schedule_cpu_admission import (
    DATA,
    MORE,
    PREFIX,
    WAYS,
    cases,
    choose,
    cost,
    order,
    portfolios,
    report,
    select,
    verify,
)
from bench.schedule_cpu_distribution import RECHECK, SHAPES
from bench.schedule_cpu_waits_build import ROOT, admission_controls


def test_private_controls(tmp_path):
    path = tmp_path / "runtime/cuda/lines/any.cu"
    path.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "runtime/cuda/lines/any.cu", path)
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "5a7c34483f10d3af8783dbb18dc36a45fd9c96a84c902a720148eb40053a9a73"
    ):
        with pytest.raises(ValueError, match="changed CPU lines"):
            admission_controls(tmp_path)
        return
    admission_controls(tmp_path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "b34acf994871d54a6d1e0701226fe2de0f81094c86a4795a5b47e9d5b00cd7de"
    )
    with pytest.raises(ValueError, match="changed CPU lines"):
        admission_controls(tmp_path)


def test_ties_and_cost():
    keys = ("coils", "two", "serial")
    samples = {k: [1.0] * (PREFIX + MORE) for k in WAYS}
    samples["serial"][0] = 100.0
    assert choose(samples, keys) == "coils"
    samples["serial"][1:PREFIX] = [0.5] * 3
    # More expensive even though the trial winner halves solve time.
    samples["serial"][PREFIX:] = [0.5] * MORE
    row = dict(solves_ms=samples, discovery_ms=1.0, startup_ns=10**6)
    res = cost(row, keys)
    assert res["winner"] == "serial" and res["ratio"] == 0.5
    assert res["trial_ms"] == 105.5
    assert res["charged"] == (5 + 105.5 + MORE * 0.5) / (5 + MORE)
    assert res["launch_charged"] == (6 + 105.5 + MORE * 0.5) / (6 + MORE)
    samples["serial"][PREFIX:] = [10.0] * MORE
    assert choose(samples, keys) == "serial"


def test_replayable_portfolios():
    assert cases(0) == cases(1)[::-1]
    assert not {s for s, _, _ in cases(0)}.intersection(SHAPES + RECHECK)
    for rank in (2, 3):
        for _, names in portfolios(rank):
            assert len(set(names)) == 3 and names[0] == "coils"
        assert set(order(rank)) != set(order(rank, 1.25, 0.75))


@pytest.fixture(scope="module")
def rows():
    return [
        json.loads(line)
        for line in (DATA / "cpu-admission.jsonl").read_text().splitlines()
    ]


def test_archive(rows):
    results = report(rows)["by_build"]
    assert len(results) == 4
    for res in results.values():
        assert len(res["exhaustive"]) == 10
        assert len(res["policies"]) == 12
        for r in res["exhaustive"]:
            assert r["count"] == 8 and r["best_ratio"] >= 1
            assert sum(r["selected"].values()) == 8
    for incomplete in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            report(incomplete)


@pytest.mark.parametrize(
    "key,value",
    [("work_bytes", 0), ("name", "z / two"), ("launches", -1), ("state", "refused")],
)
def test_bad_plan(rows, key, value):
    row = deepcopy(rows[0])
    row["plans"]["two"][key] = value
    with pytest.raises(ValueError):
        verify(row)


def test_duplicate_graph(rows):
    plans = rows[0]["plans"]
    candidates = [*plans.values(), plans["serial"]]
    assert (
        select(
            dict(
                decision="formula",
                selected=plans["coils"]["name"],
                candidates=candidates,
            )
        )
        is None
    )


@pytest.mark.parametrize(
    "key", ["library", "startup_ns", "build", "errors", "solves_ms"]
)
def test_mixed_costs(rows, key):
    r = deepcopy(rows[0])
    if key == "library":
        r[key] = "other"
    elif key == "startup_ns":
        r[key] += 1
    elif key == "build":
        r[key]["library_bytes"] += 1
    elif key == "errors":
        r[key]["coils"] = 1.0
    else:
        r[key]["coils"].pop()
    with pytest.raises(ValueError):
        report([r, *rows[1:]])


def test_workspace_cliffs(rows):
    from bench.schedule_cpu_admission import cliffs, screen

    for r in rows:
        plans = r["plans"]
        table = cliffs(r)
        assert [table[limit]["fallback"] for limit in sorted(table)] == [
            None,
            "serial",
            "serial",
            "two",
            "two",
            "coils",
        ]
        assert [len(table[limit]["available"]) for limit in sorted(table)] == [
            0,
            2,
            2,
            4,
            4,
            6,
        ]
        with pytest.raises(ValueError):
            screen(plans, -1)
