"""Measured reuse must count every solve and keep forecasts separate."""

import json

import pytest

from bench.schedule_cpu_reuse import (
    ARMS,
    DATA,
    LONG,
    OBSERVED,
    PREFIX,
    forecast,
    replay,
    report,
    source,
)


def records():
    cases = source()
    for library in ("a", "b"):
        for i, base in enumerate(cases):
            rule, alternative = base["executable"][:2]
            yield dict(
                library=library,
                seed=base["seed"],
                repeat=i // (len(cases) // 2),
                prefix_ms=[1.0] * PREFIX,
                solves_ms={
                    "rule": [10.0] * LONG,
                    "1": [20.0] + [9.0] * (OBSERVED - 1) + [12.0] * (LONG - OBSERVED),
                    "5": [20.0] + [11.0] * (OBSERVED - 1) + [8.0] * (LONG - OBSERVED),
                },
                choices={"rule": rule, "1": rule, "5": alternative},
                errors=dict.fromkeys(ARMS, 1e-7),
                groups={"1": 12, "5": 12},
            )


def test_late_samples_can_reverse_the_forecast():
    row = next(records())
    base = source()[0]
    projected = forecast(row, base, 0)
    actions, actual = replay(row, base, 0, PREFIX + LONG, observed=LONG)
    assert projected["1"] == PREFIX + 20 + 999 * 9
    assert actual["1"] == PREFIX + 20 + 99 * 9 + 900 * 12
    assert projected["1"] < projected["rule"] < projected["5"]
    assert actual["5"] < actual["rule"] < actual["1"]
    row["solves_ms"]["1"][-1] = 1e9
    assert forecast(row, base, 0) == projected
    assert replay(row, base, 0, PREFIX + LONG, observed=LONG)[0] == actions


def test_separate_same_plan_and_change():
    rows = list(records())
    for row in rows:
        if row["library"] == "b":
            row["choices"]["5"] = row["choices"]["rule"]
    for result in report(rows, observed=LONG):
        assert not result["projected"]
        one, five = (result["stats"][a] for a in ("1", "5"))
        if result["remaining"] != LONG:
            assert "false_wins" not in one
            continue
        n = len(source())
        assert one["false_wins"] == five["missed_wins"] == n
        assert one["missed_wins"] == five["false_wins"] == 0
        changed = n if result["library"] == "a" else 0
        assert five["wins_5pct_changed"] == changed
        assert five["wins_5pct_same"] == n - changed


@pytest.mark.parametrize("observed", [True, 101, 1000.0, OBSERVED, LONG])
def test_cannot_pass_a_partial_capture_as_measured(observed):
    row = next(records())
    row["solves_ms"]["5"].pop()
    with pytest.raises(ValueError):
        replay(row, source()[0], 0, PREFIX + LONG, observed=observed)


def test_archive():
    rows = [
        json.loads(line)
        for name in ("gcc", "clang")
        for line in (DATA / f"cpu-horizon-{name}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2 * len(source())
    summaries = list(report(rows, observed=LONG))
    assert len(summaries) == 6 and not any(r["projected"] for r in summaries)
    for result in summaries:
        if result["remaining"] == LONG:
            for stats in result["stats"].values():
                assert (
                    stats["predicted_wins"] - stats["false_wins"]
                    == stats["paid"] - stats["missed_wins"]
                )
                assert stats["wins_5pct_changed"] <= stats["paid_changed"]
                assert stats["wins_5pct_same"] <= stats["trials"] - stats["changed"]
