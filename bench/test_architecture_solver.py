"""Offline regression checks for the solver handoff measurements."""

import json
from types import SimpleNamespace

import mrlang as mr
import pytest
import torch

from bench import architecture


def test_tuning_preserves_earlier_setup_peaks(monkeypatch):
    # The largest allocation and largest pool reservation need not occur
    # in the same trial, or survive the tuner's counter resets.
    peaks = [130, 170]
    calls = []

    def reset(device=None):
        calls.append(device)
        peaks[:] = [30, 50]

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peaks[0])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: peaks[1])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    report = {}
    with architecture._tuning_peaks(report):
        torch.cuda.reset_peak_memory_stats("cuda:0")
        assert peaks == [30, 50]
        peaks[:] = [80, 200]
        torch.cuda.reset_peak_memory_stats(device="cuda:0")
    architecture._setup_peaks(report)
    assert report == dict(setup_peak_bytes=130, setup_reserved_peak_bytes=200)
    assert calls == ["cuda:0", "cuda:0"]
    assert torch.cuda.reset_peak_memory_stats is reset
    with pytest.raises(MemoryError), architecture._tuning_peaks(report):
        raise MemoryError
    assert torch.cuda.reset_peak_memory_stats is reset


@pytest.mark.parametrize("method", architecture.METHODS)
def test_mixed_voxels_preserve_solver_work_and_accuracy(monkeypatch, method):
    # Capture the fixed inputs so the oracle does not need to reproduce
    # the bench generator or its sequence of random values.
    inputs = []
    solve = mr.least_squares

    def observe(op, data, **options):
        inputs.append(data)
        return solve(op, data, **options)

    monkeypatch.setattr(mr, "least_squares", observe)
    report = {}
    shape = 7, 11
    run, check = architecture.solver(method, shape, "cpu", "mix", report)
    first, again = run(), run()
    torch.testing.assert_close(first, again)
    check(again)
    # The last CPU call is the reference solve, even for a timed plan.
    matrix = architecture.problems(shape, (1, *shape))["mix"][1]
    a = matrix.permute(2, 3, 0, 1).to(torch.complex128)
    b = inputs[-1].movedim(0, -1).to(torch.complex128)
    target = torch.linalg.solve(
        a.mH @ a + 0.01 * torch.eye(4, dtype=torch.complex128), a.mH @ b.unsqueeze(-1)
    ).squeeze(-1)
    assert (target - again.movedim(0, -1)).norm() <= 2e-3 * target.norm()
    assert report["true_normal_relative"] <= 1e-4
    assert len(report["solves"]) == 2
    for work in report["solves"]:
        assert work["converged"] and work["state_bytes"] >= 0
        assert work["forward_calls"] > 0 and work["adjoint_calls"] > 0
        if method != "auto":
            assert work["method"] == (
                report["selected"] if method == "timed" else method
            )
    if method == "timed":
        assert report["trials"] and report["tuning_ms"] > 0
        assert all("added_peak_bytes" in t for t in report["trials"])
    json.dumps(report, allow_nan=False)


def test_timed_replay_rejects_replaced_method(monkeypatch):
    plan = SimpleNamespace(
        method="lsqr",
        check=5,
        tuning_ns=2,
        baseline=SimpleNamespace(method="lsmr"),
        break_even=lambda: None,
        trials=[],
        solve=lambda data: SimpleNamespace(method="lsmr", converged=True),
    )
    monkeypatch.setattr(mr, "tune_least_squares", lambda *a, **k: plan)
    run, _ = architecture.solver("timed", (5, 6), "cpu", "mix", {})
    with pytest.raises(RuntimeError, match="locked lsqr returned lsmr"):
        run()


def test_slab_counts_keep_sum_and_maximum_distinct(monkeypatch):
    from mrlang import _least_squares, _native

    empty = _native.Solves(0, 0, 0, 0)
    stale = _native.Solves(1, 200, 200, 0)
    current = _native.Solves(3, 75, 30, 0)
    readings = iter([stale, current])
    monkeypatch.setattr(_native, "solves", lambda _: (next(readings), empty))
    monkeypatch.setattr(_least_squares._solvers, "cg", lambda *a, **k: 1)
    report = {"solves": []}
    with architecture._cg_parts(report):
        _, longest = _least_squares._cg_on_card(
            SimpleNamespace(N=None), torch.ones(3), 0.01, 1e-4, 400, 5
        )
        report["solves"].append(dict(method="cg", iterations=longest))
    assert longest == 30
    assert report["solves"][0]["cg_parts"] == current._asdict()
