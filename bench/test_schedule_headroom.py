import pytest

from bench.schedule_headroom import audit, screen

M = 1 << 20


def plan(name, work, peak, ms):
    return dict(
        name=name,
        state="eligible",
        work_bytes=work * M,
        peak_bytes=peak * M,
        round_ms=[ms] * 9,
    )


def examine(*plans, cap=260):
    row = dict(
        name="development", case=dict(way="N"), selected="rules", candidates=list(plans)
    )
    return screen(row, cap * M)


def test_same_work_different_peaks():
    rules = plan("rules", 128, 258, 1.1)
    small = plan("small", 2, 132, 1)
    outlier = plan("second", 128, 498, 1)
    result = examine(rules, small, outlier)
    assert result["rules_conflict"] and not result["conflict"]
    assert result["screens"]["measured"] == dict(limit=130 * M, over=True, miss=False)
    assert not examine(rules, small, plan("second", 128, 258, 1))["rules_conflict"]


def test_impossible_threshold_even_without_rules():
    r = examine(plan("rules", 64, 130, 1), plan("over", 64, 131, 0.5), cap=130)
    assert r["conflict"]
    assert r["near"] == r["unsafe"] == 64 * M


def test_transfer_only_spare_bytes():
    r = examine(
        plan("rules", 64, 130, 2),
        plan("fast", 128, 194, 1),
        plan("large", 256, 322, 0.9),
        cap=194,
    )
    assert r["screens"]["card"]["miss"]
    assert r["screens"]["measured"] == dict(limit=128 * M, over=False, miss=False)


def test_reject_inconsistent_data():
    with pytest.raises(ValueError):
        examine(plan("rules", 128, 100, 1))
    with pytest.raises(ValueError):
        examine(plan("rules", 128, 300, 1))
    with pytest.raises(ValueError):
        audit(b"")
