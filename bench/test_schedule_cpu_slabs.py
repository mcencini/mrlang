"""Legality and exhaustive replay for the private mixed CPU search."""

import json
from copy import deepcopy

import pytest

from bench.schedule_cpu_slabs import DATA, OPTIONS, price, replay, split


@pytest.fixture(scope="module")
def rows():
    return [json.loads(s) for s in (DATA / "cpu-slabs.jsonl").read_text().splitlines()]


def test_refuse_coupling():
    assert split((3, 20, 24), (20, 24)) == (2, 1)
    with pytest.raises(ValueError):
        split((3, 20, 24), (3, 20, 24))
    with pytest.raises(ValueError):
        split((1, 20, 24), (20, 24))


def test_exhaustive(rows):
    assert [r["shape"] for r in rows] == [[3, 20, 24], [4, 24, 32]]
    assert len({(r["library"], r["runtime"]) for r in rows}) == 1
    for row in rows:
        result = replay(row)
        assert not result[min(result)]
        assert result[max(result)]["eligible"] == 16
        assert price(row, "pp")[0] == 0
        assert price(row, "PP")[0] == row["coils"] * sum(
            p["image_bytes"] for p in row["parts"]
        )
        for limit, info in result.items():
            fitting = [c for c in OPTIONS if price(row, c)[1] <= limit]
            if not fitting:
                assert info is None
                continue
            assert info["eligible"] == len(fitting)
            assert len(info["shortlist"]) <= 4
            assert set(info["shortlist"]) <= set(fitting)
            assert {k.upper() for k in info["shortlist"]} == {
                k.upper() for k in fitting
            }
            assert info["selected"] in info["shortlist"]
            assert info["best"] in fitting and info["ratio"] >= 1


def test_separate_votes(rows):
    r = deepcopy(rows[0])
    before = replay(r)
    for code in r["runs"]:
        r["runs"][code]["times_ns"][4:] = [1, 2, 3]
    for cap, after in replay(r).items():
        if after:
            assert after["selected"] == before[cap]["selected"]
            assert after["ratio"] == 1


@pytest.mark.parametrize("key", ["work_bytes", "state", "name"])
def test_reject_bad_routes(rows, key):
    r = deepcopy(rows[0])
    r["parts"][0]["P"][key] = dict(work_bytes=-1, state="unknown", name="kernels")[key]
    with pytest.raises(ValueError):
        replay(r)
