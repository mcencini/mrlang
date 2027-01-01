"""Small independent reference and prospective CUDA plans for #1010."""

import sys
from pathlib import Path

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _gridded, _nufft, _runtime
from mrlang._linop import form

from bench import map_banks as banks


@pytest.mark.parametrize("layout", ["shared", "varying", "transposed"])
@pytest.mark.parametrize(("sigma", "tol"), [("1.25", "1e-3"), ("2", "1e-4")])
def test_direct_fourier_sums(layout, sigma, tol, monkeypatch):
    monkeypatch.setenv("MRLANG_JIT", "0")
    if not _runtime._file("nufft", "cpu").is_file():
        pytest.skip("needs the CPU NUFFT module")
    args = banks.arguments(
        [
            "--device",
            "cpu",
            "--shape",
            "10",
            "12",
            "14",
            "--rank",
            "3",
            "--coils",
            "2",
            "--frames",
            "4",
            "--spokes",
            "1",
            "--upsampling",
            sigma,
            "--tolerance",
            tol,
            "--repeat",
            "1",
            "--check",
            "--layout",
            layout,
        ]
    )
    rows = banks.run(args)["rows"]
    assert len(rows) == 12
    assert max(r["relative_l2"] for r in rows) < 8e-4
    assert all(r["steps"] and r["device_mib"] is None for r in rows)


def test_card_comparison_uses_existing_grid_forms(monkeypatch):
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    sys.path.insert(0, tools)
    try:
        import build_kernels
    finally:
        sys.path.remove(tools)
    cuda = torch.device("cuda")
    forms = {form(op, even=True, device=cuda)[0] for op in build_kernels.grid_catalog()}
    assert len(forms) == 42
    fine = ((18, 18, 18), [torch.ones(11)] * 3)
    monkeypatch.setattr(_nufft._Points, "grid", lambda self: fine)
    monkeypatch.setattr(
        _runtime, "gridded_kernel", lambda op: form(op, device=cuda)[0] in forms
    )
    around, off_grid = _gridded._around, _composed._off_grid
    for shape in [(10, 12, 14), (11, 13, 12)]:
        for rank, coils in [(2, 3), (4, 1)]:
            k = banks.spokes(4, 24).reshape(4, -1, 3)
            F = mr.NUFFT(
                k, (coils, rank, *shape), basis=torch.eye(rank, 4), toeplitz=False
            )
            phase = mr.Multiply(torch.ones(rank, *shape, dtype=torch.cfloat), shape)
            for storage in (None, torch.bfloat16):
                for count in (1, rank):
                    raw = torch.ones(
                        count, coils, *shape, dtype=torch.cfloat
                    ).transpose(0, 1)
                    maps = mr.Coils(raw, (rank, *shape), storage)
                    for A in (F @ maps, F @ maps @ phase):
                        there, back = A._factors(), A.H._factors()
                        for pieces in (there, back, back + there):
                            with banks._route("fused"):
                                joined = _gridded.joined(pieces[::-1], cuda)
                                banks._check_route(joined, "fused")
                                assert len(joined) == 1 and isinstance(
                                    joined[0], _gridded.Gridded
                                )
                            with banks._route("separate"):
                                split = _gridded.joined(pieces[::-1], cuda)
                                banks._check_route(split, "separate")
                                assert len(split) > 1
                                assert any(
                                    isinstance(f, _gridded.Gridded) for f in split
                                )
                                assert any(
                                    isinstance(getattr(f, "op", f), mr.Coils)
                                    for f in split
                                )
    assert _gridded._around is around and _composed._off_grid is off_grid


def test_paired_run_checks_time_and_card_peak():
    sample = dict(
        operation="A",
        storage="bf16",
        phase=True,
        map_stride=[3, 1],
        best_ms=4.0,
        device_mib=100.0,
    )
    baseline = dict(route="separate", rows=[sample] * 12, shape=[128] * 3)
    fused = dict(
        baseline, route="fused", rows=[dict(sample, best_ms=3.0) for _ in range(12)]
    )
    assert banks.regressions(baseline, fused) == []
    fused["rows"][3]["device_mib"] = 101
    fused["rows"][7]["best_ms"] = 5
    assert [r["metric"] for r in banks.regressions(baseline, fused)] == [
        "device_mib",
        "best_ms",
    ]
    with pytest.raises(ValueError):
        banks.regressions(baseline, dict(fused, shape=[192] * 3))
