"""A short trial can pick the wrong member even with perfect retention."""

import unittest

from bench.schedule_trials import replay


class Trials(unittest.TestCase):
    def setUp(self):
        names = ["2d [round1]", "2d [2*round1]", "2d [line1]", "bad"]
        self.row = dict(
            case="fixed",
            level="plan",
            parent="cpu",
            decision="formula",
            selected=names[0],
            trial_ms={},
            skip_reason="formula",
            candidates=[
                dict(name=n, state="eligible", moved_bytes=i)
                for i, n in enumerate(names)
            ],
            evaluation_ms=dict(
                zip(names, [[1, 6, 6], [2, 4, 4], [3, 2, 2], [1, 1, 1]], strict=True)
            ),
            wrong_results={"bad": "wrong output"},
        )

    def test_decomposition(self):
        report = replay(self.row, 2, 1)
        self.assertEqual(report["rank"]["pruning"], 1)
        self.assertEqual(report["rank"]["selection"], 0.5)
        self.assertEqual(report["greedy"]["pruning"], 0)
        self.assertEqual(report["greedy"]["selection"], 2)
        for metrics in report.values():
            self.assertEqual(metrics["total"], 2)
            self.assertNotIn("bad", metrics["retained"])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            replay(self.row, 2, 2)
        self.row["evaluation_ms"].pop("2d [line1]")
        with self.assertRaises(ValueError):
            replay(self.row, 2, 1)
