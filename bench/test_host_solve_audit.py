"""Recompute the CPU decision evidence without depending on timing winners."""

import json
import math
from pathlib import Path
from statistics import median

from bench.schedule_cpu_coverage import GRIDS


def test_independent_solve_archive():
    path = (
        Path(__file__).resolve().parents[1] / "docs/design/data/host-solve-audit.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert tuple(tuple(row["shape"]) for row in rows) == GRIDS
    for row in rows:
        samples = row["timings_ms"]
        assert samples.keys() == row["workspace"].keys()
        assert "kernels" in samples and len(samples) > 1
        assert row["selected"] in row["finalists"]
        assert set(row["finalists"]) <= set(row["shortlist"]) <= samples.keys()
        assert (
            samples.keys() | {"forward", "adjoint", "auto", "pairing"}
            == row["errors"].keys()
        )
        assert all(0 <= error < 2e-5 for error in row["errors"].values())
        for times in samples.values():
            assert len(times) == 11 and all(0 < t < math.inf for t in times)
        medians = {plan: median(times) for plan, times in samples.items()}
        assert row["ranked"] == sorted(medians, key=medians.get)
        assert row["loss"] == medians[row["selected"]] / min(medians.values()) - 1
        assert 0 < row["first_peak_kib"] <= row["process_peak_kib"]
        assert row["threads"] == 1 and row["binary_bytes"] > 0
        assert all(0 < row[key] < math.inf for key in ("first_solve_ms", "planning_ms"))
