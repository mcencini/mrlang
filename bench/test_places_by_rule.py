"""The controlled GPU place comparison should also bind a real CPU solve."""

import importlib
from pathlib import Path

import pytest
import torch
from mrlang import _items, _places


def test_place_benchmark_arms(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    runner = importlib.import_module("places_by_rule")
    if _items.extension() is None:
        pytest.skip("needs native planner")
    original = _places.plan, _places._asked, _items._few_of
    _, a, image = next(runner.cases((20, 48, 40), 4, torch.device("cpu")))
    solve = runner.solves(a, a.H(a(image)), 0.5)["fista"]
    for name, route in (("whole", "whole"), ("rule", "rule"), ("kinds", "places")):
        records = []
        with runner.way(name, records, 4):
            got = solve(6)
        assert original == (_places.plan, _places._asked, _items._few_of)
        assert records and records[0] == (route, 0 if name == "whole" else 4)
        if name == "whole":
            reference = got
        else:
            torch.testing.assert_close(got, reference, rtol=2e-5, atol=2e-5)
