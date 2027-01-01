"""Numerical controls for the training measurements in #151."""

import pytest
import torch

from bench.architecture import TRAINING, workload


@pytest.mark.parametrize("case", TRAINING)
def test_from_zero(case):
    values = []
    histories = []
    for native in (False, True):
        report = {}
        run, _ = workload(case, (7, 9), "cpu", report=report, native=native)
        first = run()
        assert first[0].shape == (7, 9) and first[1] > 0 and first[2].abs() > 0
        torch.testing.assert_close(first, run())
        values.append(first)
        histories.append(report["iterations"])
    assert histories[0] == histories[1]
    if case.startswith("stopped"):
        assert all(0 < n < 24 for n in histories[0][0])
    torch.testing.assert_close(*values, rtol=2e-4, atol=2e-5)
