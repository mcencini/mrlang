"""Cross-check replay admissions against exhaustive native CPU trials."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Sweep(unittest.TestCase):
    def test_exhaustive(self):
        from bench.cg_map_sweep import SHIFTS, TARGETS, replay, summary

        path = (
            Path(__file__).resolve().parents[1] / "docs/design/data/cg-map-sweep.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            ((r["seed"], r["rate"], r["shift"]) for r in rows),
            itertools.product(range(254, 260), (0.2, 0.5), SHIFTS),
        )
        for row in rows:
            self.assertEqual(len({t["storage"] for t in row["trials"]}), 8)
            for trial in row["trials"]:
                if trial["bound"] is not None:
                    self.assertLessEqual(trial["error"], trial["bound"])
                    self.assertLessEqual(trial.get("floor", 0), trial["bound"])
            for cap, target in itertools.product((4516, 6432, 8192), TARGETS):
                accepted = {
                    t["storage"]
                    for t in row["trials"]
                    if t["bytes"] <= cap
                    and t["bound"] is not None
                    and 0 <= t["bound"] <= target
                }
                for policy in ("estimate", "smallest", "block", "fallback"):
                    result = replay(row, cap, target, policy)
                    if accepted:
                        self.assertIn(result["selected"], accepted)
                        self.assertLessEqual(result["error"], target)
                    else:
                        self.assertIsNone(result["selected"])
        self.assertEqual(len(list(summary(rows))), 36)

    def test_rejection_ignores_audit(self):
        from bench.cg_map_sweep import replay

        row = dict(
            shift=0.001,
            trials=[
                dict(storage="int16", bytes=4400, products=3, error=0.009, bound=0.01),
                dict(
                    storage="byte16x16",
                    bytes=4516,
                    products=5,
                    error=0.0001,
                    bound=0.011,
                ),
                dict(
                    storage="fp32", bytes=8192, products=2, error=0.00002, bound=0.005
                ),
            ],
        )
        result = replay(row, 8192, 0.01, "fallback")
        self.assertEqual(result["selected"], "fp32")
        self.assertEqual(result["products"], 7)
        self.assertEqual(replay(row, 4516, 0.01, "fallback")["selected"], "int16")
