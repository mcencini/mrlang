import pytest

from bench.schedule_probe_gate import replay, run, triggers


def way(name, score, work, peak, ms):
    return dict(
        name=name,
        predicted_s=score,
        work_bytes=work << 20,
        peak_bytes=peak << 20,
        round_ms=[ms] * 9,
        state="eligible",
    )


def test_second_plan_opens_feasible_width():
    pool = [way(f"a / {i}", i, 0, 50, 5) for i in range(1, 5)]
    pool.extend([way("b / 1", 5, 100, 150, 2), way("b / 2", 6, 50, 100, 3)])
    row = dict(candidates=pool, selected="a / 1", case=dict(way="N"), name="test")
    result = replay(row, 120 << 20)["outcomes"]
    assert result["first"] == result["top3"] == dict(probe=False, miss=True, over=False)
    assert result["plans2"] == dict(probe=True, miss=False, over=False)


def test_same_work_does_not_trigger():
    pool = [way("a", 2, 128, 258, 4), way("b", 1, 128, 498, 3)]
    result = replay(
        dict(candidates=pool, selected="a", case=dict(way="N"), name="test"), 260 << 20
    )
    assert all(not x["probe"] and x["over"] for x in result["outcomes"].values())


def test_rank_inputs_only():
    pool = [way("a", 1, 32, 40, 1), way("b", 1, 0, 12, 3)]
    assert triggers(pool, 0)["first"]
    pool.reverse()
    assert not triggers(pool, 0)["first"]
    for entry in pool:
        del entry["peak_bytes"], entry["round_ms"]
    assert triggers(pool, 0)["plans2"]
    with pytest.raises(ValueError):
        triggers(pool, -1)
    pool[0]["predicted_s"] = float("nan")
    with pytest.raises(ValueError):
        triggers(pool, 0)
    with pytest.raises(ValueError):
        run(b"")
