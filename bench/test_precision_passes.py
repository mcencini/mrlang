"""Contract checks for the CPU development benchmark, independent of speed."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mrlang")

from bench import precision_passes as passes  # noqa: E402


@pytest.fixture
def cpu_lines():
    if passes._runtime.cpu_lines() is None:
        pytest.skip("needs CPU lines")


def rows(**options):
    return passes.run(
        **dict(
            dict(n=16, rounds=2, repeats=1, tolerance=0.005, budget=8 << 20), **options
        )
    )


def test_matched_precision(cpu_lines):
    results = list(rows())
    assert len({row["kind"] for row in results}) == 4
    for row in results:
        assert not row["matched_values"]
        assert row["runtime_cpu_level"] == passes._runtime.cpu_level()
        full, narrow = row["results"]
        assert full["storage"] == "torch.complex64"
        assert narrow["storage"] == "torch.bfloat16"
        assert full["held"] - narrow["held"] == 8 * 16 * 16 * 4
        assert row["ratio"] == narrow["ms"] / full["ms"] > 0
        assert row["schedule"] and len(row["lines_sha256"]) == 64
        for result in row["results"]:
            assert len(result["samples_ms"]) == 2
            assert len(result["caller_cpu_ms"]) == 2
            assert all(t >= 0 for t in result["caller_cpu_ms"])
            assert result["original"] < row["tolerance"]
            assert result["stored"] < 2e-5
            assert result["modeled"] <= row["budget"]


def test_matched_values_keep_original_gate(cpu_lines, monkeypatch):
    inputs = {}
    prepare = passes.prepare

    def capture(maps, mask, storage, name):
        inputs[storage] = torch.view_as_real(maps).clone()
        return prepare(maps, mask, storage, name)

    monkeypatch.setattr(passes, "prepare", capture)
    row = next(rows(matched_values=True))
    assert row["matched_values"]
    full, source = inputs[torch.complex64], inputs[torch.bfloat16]
    assert not torch.equal(full, source)
    assert torch.equal(full, source.bfloat16().float())
    for result in row["results"]:
        assert result["stored"] < 2e-5 < result["original"] < row["tolerance"]
    with pytest.raises(ArithmeticError, match="original"):
        next(rows(matched_values=True, tolerance=1e-5))


def test_refuse_mismatched_requirements(cpu_lines):
    with pytest.raises(MemoryError):
        next(rows(budget=1))
    with pytest.raises(ArithmeticError):
        next(rows(tolerance=1e-5))
    with pytest.raises(ValueError):
        next(rows(rounds=3))


def test_no_fallback(cpu_lines, monkeypatch):
    monkeypatch.setattr(passes._composed, "ways", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="no generated"):
        next(rows())


def test_opposite_orders_cover_same_plans(cpu_lines):
    first = list(rows())
    forward = list(rows(order="all", matched_values=True))
    backward = list(rows(order="reverse", matched_values=True))

    def names(results, kind):
        return [r["schedule"] for r in results if r["kind"] == kind]

    for default in first:
        listed = names(forward, default["kind"])
        assert default["schedule"] == listed[0]
        assert len(set(listed)) == len(listed)
        assert names(backward, default["kind"]) == listed[::-1]
    assert all(r["matched_values"] for r in forward + backward)


def test_refuse_different_precision_schedules(monkeypatch):
    def unequal(maps, mask, storage):
        return None, {"common": None, str(storage): None}

    monkeypatch.setattr(passes, "candidates", unequal)
    with pytest.raises(RuntimeError, match="unmatched CPU schedules"):
        passes.schedules(None, None, "all")
