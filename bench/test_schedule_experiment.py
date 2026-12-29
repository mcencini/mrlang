import unittest

from bench.schedule_experiment import compare, measure
from bench.schedule_portfolio import select
from bench.schedule_resources import Fact, check_limits
from bench.schedule_search import search


class Experiment(unittest.TestCase):
    def test_paired_evaluation(self):
        calls = []
        checks = []
        ticks = iter(range(0, 100000000, 1000000))
        fences = []
        samples = measure(
            {"a": lambda: calls.append("a"), "b": lambda: calls.append("b")},
            check=lambda name, value: checks.append(name),
            synchronize=lambda: fences.append(True),
            clock=lambda: next(ticks),
            repeats=4,
        )
        self.assertCountEqual(checks, ["a", "b"])
        self.assertEqual(len(fences), 24)
        for start in range(0, 12, 2):
            self.assertCountEqual(calls[start : start + 2], ["a", "b"])
        self.assertEqual(samples, {"a": [1.0] * 4, "b": [1.0] * 4})

    def test_invalid_result_stops_timing(self):
        with self.assertRaises(AssertionError):
            measure(
                {"a": lambda: 2},
                check=lambda _, result: self.assertEqual(result, 1),
                synchronize=lambda: None,
            )

    def test_distinguish_search_and_packaging(self):
        # Synthetic candidates. The best observed one was pruned by the beam.
        def allowed(s):
            limits = {
                "workspace": Fact(s["tile"] * 8, "fixture", "declared"),
                "max_workspace": Fact(32, "fixture", "declared"),
            }
            return not check_limits("cpu", limits)["exceeded"]

        axes = {"tile": [1, 2, 3, 4, 5]}
        plans = search(axes, lambda s: s["tile"], legal=allowed, width=3)
        generated = [str(plan["tile"]) for plan in plans]
        predicted = {"cpu": {"1": 8, "2": 7, "3": 9}}
        shipped = select(predicted, fallback="1", max_variants=2)["portfolio"]
        result = compare(
            case="fixture",
            evaluation_ms={"1": [8], "2": [5, 6, 8], "3": [4], "4": [2]},
            generated=generated,
            shipped=shipped,
            shortlist=["1"],
            selected="1",
            reference_ms=[1],
        )
        self.assertEqual(result["observed_vs_reference"], 1)
        self.assertEqual(result["search_loss"], 1)
        self.assertEqual(result["portfolio_loss"], 0.5)
        self.assertAlmostEqual(result["ranking_loss"], 8 / 6 - 1)
        self.assertEqual(result["selection_loss"], 0)
        self.assertEqual(result["median_absolute_deviation_ms"]["2"], 1)
        self.assertEqual(result["selected_vs_reference"], 7)
