import json

import pytest

from bench.schedule_peak_report import report


def sample(delta):
    event = dict(
        case=dict(size=256, coils=8, way="N"),
        name="t",
        first=dict(previous="p", peak=258 << 20),
        second=dict(previous="p", peak=498 << 20),
    )
    rows = []
    for i, (after, repeat) in enumerate(delta):
        for order in ["pt", "tp", "tt"]:
            for index, name in enumerate(order):
                extra = 0 if index == 0 else (after if order == "pt" else repeat)
                rows.append(
                    dict(
                        round=i,
                        index=index,
                        order=list(order),
                        name=name,
                        off=0,
                        reading=dict(
                            peak_bytes=(258 + extra) << 20,
                            other_compute_delta=extra << 20,
                        ),
                    )
                )
    return event, json.loads(json.dumps(rows))


def test_spike_and_missing_counters():
    event, rows = sample([(240, 0), (0, 0), (0, 0)])
    summary = report(event, rows[::-1])
    assert summary["median_paired"] == 0
    spike = summary["rounds"][0]["paired"]
    assert spike["other_compute_delta"] == summary["archive_delta"] == 240 << 20
    assert spike["own_unexplained"] is None


def test_persistent_and_reverse():
    summary = report(*sample([(240, 240), (0, 240)]))
    first, second = summary["rounds"]
    assert first["after_previous"] == first["after_self"] == 240 << 20
    assert first["paired"]["peak_bytes"] == 0
    assert second["paired"]["peak_bytes"] == -(240 << 20)


def test_refuse_incomplete_or_corrupt():
    event, rows = sample([(240, 0)])
    for invalid in [[], rows[:-1], rows + rows, [dict(rows[0], off=1), *rows[1:]]]:
        with pytest.raises(ValueError):
            report(event, invalid)
