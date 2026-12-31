"""Reproduce the forced controls and reject mismatched experiments."""

import hashlib
import json
import shutil
from copy import deepcopy

import pytest

from bench.schedule_cpu_batch import DATA, WAYS, report, verify
from bench.schedule_cpu_waits_build import ROOT, batch_controls


@pytest.fixture(scope="module")
def rows():
    return [
        json.loads(line) for line in (DATA / "cpu-batch.jsonl").read_text().splitlines()
    ]


@pytest.mark.parametrize("probe", [False, True])
def test_private_build(tmp_path, probe):
    path = tmp_path / "runtime/cuda/lines/any.cu"
    path.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "runtime/cuda/lines/any.cu", path)
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "5a7c34483f10d3af8783dbb18dc36a45fd9c96a84c902a720148eb40053a9a73"
    ):
        # A newer production checkout need not carry the archived runtime.
        with pytest.raises(ValueError, match="changed CPU lines"):
            batch_controls(tmp_path, probe)
        return
    batch_controls(tmp_path, probe)
    assert ("observed.blocked();" in path.read_text()) == probe
    if not probe:
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == "51fd695977e47cff2bfe9ca36a7bc477226183e3607c91c3ea8635eaa5f9aa51"
        )
    with pytest.raises(ValueError, match="changed CPU lines"):
        batch_controls(tmp_path, probe)


def test_archive(rows):
    results = report(rows)
    assert len(results) == 18
    for name, r in results.items():
        if name.endswith(" CG"):
            assert r["count"] == 16
            continue
        assert set(r) == set(WAYS)
        if "probe" in name:
            assert r["serial"]["stalls"] == 0
        else:
            assert r["coils"] == dict(count=8, ratio=1, faster=0)
    with pytest.raises(ValueError):
        report(rows[:-1])
    with pytest.raises(ValueError):
        report(rows + [rows[0]])


@pytest.mark.parametrize(
    "owner,key",
    [
        ("axiswise", "transforms"),
        ("serial", "callbacks"),
        ("parked", "checks"),
        ("coils", "fft_bytes"),
        ("serial", "scratch_requested"),
    ],
)
def test_counts(rows, owner, key):
    r = deepcopy(next(x for x in rows if x["probe"]))
    r["runs"][owner][0][key] += 1
    with pytest.raises(ValueError):
        verify(r)


@pytest.mark.parametrize(
    "key,value",
    [
        ("name", "unrelated / serial"),
        ("state", "rejected"),
        ("work_bytes", 2**40),
        ("launches", 0),
    ],
)
def test_wrong_graph(rows, key, value):
    r = deepcopy(rows[0])
    r["plans"]["serial"][key] = value
    with pytest.raises(ValueError):
        verify(r)


@pytest.mark.parametrize("key", ["library", "runtime", "batch", "cpus", "repeat"])
def test_mixed_build(rows, key):
    first = deepcopy(rows[0])
    first[key] = [1, 2] if key == "cpus" else "bad"
    with pytest.raises(ValueError):
        report([first, *rows[1:]])


@pytest.mark.parametrize("key", ["library", "plans", "solves_ms", "errors"])
def test_solve_controls(rows, key):
    sample = deepcopy(rows[-1])
    if key == "library":
        sample[key] = "other"
    elif key == "plans":
        sample[key]["serial"]["work_bytes"] += 1
    elif key == "errors":
        sample[key]["coils"] = float("nan")
    else:
        sample[key]["serial"].pop()
    with pytest.raises(ValueError):
        report([*rows[:-1], sample])
