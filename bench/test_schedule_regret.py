"""Run python -m unittest bench.test_schedule_regret from the repository root."""

import unittest

from bench.schedule_regret import audit


class ScheduleAudit(unittest.TestCase):
    def setUp(self):
        self.run_data = {
            "case": "synthetic",
            "generated": ["a", "b", "c", "d"],
            "shipped": ["b", "c", "d"],
            "shortlist": ["c", "d"],
            "selected": "d",
            "evaluation_ms": {"a": [8, 8, 99], "b": [9, 11], "c": [12], "d": [15]},
            "reference_ms": [10],
        }

    def test_losses_compose(self):
        result = audit(self.run_data)
        ratio = 1
        for key, expected in zip(
            (
                "generation_vs_reference",
                "portfolio_loss",
                "ranking_loss",
                "selection_loss",
            ),
            (-0.2, 0.25, 0.2, 0.25),
            strict=True,
        ):
            self.assertAlmostEqual(result[key], expected)
            ratio *= 1 + result[key]
        self.assertAlmostEqual(ratio, 1 + result["selected_vs_reference"])

    def test_incomplete_search(self):
        del self.run_data["evaluation_ms"]["a"]
        result = audit(self.run_data)
        self.assertEqual(result["missing"], ["a"])
        self.assertIsNone(result["generation_vs_reference"])
        self.assertIsNone(result["portfolio_loss"])
        self.assertAlmostEqual(result["ranking_loss"], 0.2)
        del self.run_data["evaluation_ms"]["d"]
        self.assertIsNone(audit(self.run_data)["selection_loss"])

    def test_tie_without_reference(self):
        del self.run_data["reference_ms"]
        self.run_data["evaluation_ms"]["d"] = [12]
        result = audit(self.run_data)
        self.assertIsNone(result["generation_vs_reference"])
        self.assertEqual(result["selection_loss"], 0)

    def test_invalid_stages(self):
        for change in (
            {"selected": "a"},
            {"shortlist": ["a"]},
            {"shipped": []},
            {"generated": ["a", "b", "c", "d", "d"]},
            {"evaluation_ms": {"excluded": [1]}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit({**self.run_data, **change})

    def test_bad_samples(self):
        for samples in ([], [0], [-1], [True], [float("inf")], [float("nan")]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                audit({**self.run_data, "reference_ms": samples})
