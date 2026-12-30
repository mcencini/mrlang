"""Contract checks for the CPU solve benchmark. No wall time threshold."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mrlang")

from bench import precision_cg as bench  # noqa: E402


@pytest.fixture
def native():
    if (
        bench._runtime.cpu_lines() is None
        or bench._runtime.solver_library("cpu") is None
    ):
        pytest.skip("needs CPU lines and solvers")


def rows(**kw):
    return bench.run(**dict(dict(n=16, rounds=2, target=0.005), **kw))


def test_same_original_problem(native):
    results = list(rows())
    assert len({r["kind"] for r in results}) == 4
    for row in results:
        full, packed = row["results"]
        assert row["schedule"]
        assert full["held"] - packed["held"] == 8 * 16 * 16 * 4
        assert row["ratio"] == packed["ms"] / full["ms"] > 0
        for r in (full, packed):
            assert r["fits"] and r["modeled"] <= row["budget"]
            assert len(r["samples_ms"]) == 2
            assert r["residual"] <= row["target"] and r["image"] <= row["target"]


def test_skip_only_over_budget_solves(native, monkeypatch):
    cap = next(rows())["results"][1]["modeled"]
    seen = []
    cg = bench.mr.cg

    def counted(op, *args, **kwargs):
        seen.append(op)
        return cg(op, *args, **kwargs)

    monkeypatch.setattr(bench.mr, "cg", counted)
    row = next(rows(budget=cap))
    full, packed = row["results"]
    assert row["ratio"] is None
    assert not full["fits"] and not full["samples_ms"] and "ms" not in full
    assert packed["fits"] and packed["modeled"] == cap and len(seen) == 3
    with pytest.raises(MemoryError):
        next(rows(budget=cap - 1))
    assert len(seen) == 3


def test_stored_convergence_is_insufficient(native):
    with pytest.raises(ArithmeticError, match="bfloat16 misses original"):
        next(rows(tol=1e-6, target=1e-4))


def test_invalid_settings():
    for kwargs in (dict(rounds=3), dict(shift=float("nan")), dict(budget=0)):
        with pytest.raises(ValueError):
            next(rows(**kwargs))


def test_solver_binds_the_requested_native_plans(native, monkeypatch):
    from mrlang import _native

    prepared, bound = [], []
    original = bench.prepare
    call = _native.Program.call

    def track(*args):
        made = original(*args)
        prepared.append(made[0]._passes.at)
        return made

    def inspect(program, fn, words, slot, x, y, **kwargs):
        bound.append(words[2])
        return call(program, fn, words, slot, x, y, **kwargs)

    monkeypatch.setattr(bench, "prepare", track)
    monkeypatch.setattr(_native.Program, "call", inspect)
    next(rows())
    assert len(set(prepared)) == 2
    assert set(bound) == set(prepared)
